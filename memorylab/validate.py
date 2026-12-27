"""Reference calculations independent of the six-dimensional Bloch generator."""
from hashlib import sha256
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from .data import N, COHORT, SHOTS, SEED, NAMES, design, observe
from .dynamics import (X,Y,Z,PAULI,TIME,OBS,TARGET,propagate,coherence,minimum_cp,
                       sphere,backflow)


def matrix_reference(params,times):
    """Conditional density matrices of three input states, forward and backward jumps."""
    w,d,v,k,g = params
    h = np.stack([(w*X+(d+s*v)*Z)/2 for s in (1,-1)])[:,None]
    initial = np.stack([(np.eye(2)+PAULI)/4]*2)
    def rhs(_,flat):
        a = flat.reshape(2,3,2,2)
        derivative = -1j*(h@a-a@h)+g/2*(Z@a@Z-a)+k*(a[::-1]-a)
        return derivative.ravel()
    sol = solve_ivp(rhs,(0.,times[-1]),initial.ravel(),t_eval=times,method="DOP853",
                    rtol=2e-11,atol=1e-13)
    if not sol.success:
        raise ArithmeticError(sol.message)
    rho = sol.y.T.reshape(len(times),2,3,2,2).sum(axis=1)
    return np.einsum("aij,tbji->tab",PAULI,rho).real


def benchmarks(root):
    out = root/"results"
    rows = []
    for v,k in [(.8,.1),(.8,.8),(.2,.9)]:
        m = propagate((0.,0.,v,k,.04))
        ref = coherence(TIME,v,k,.04)
        np.testing.assert_allclose(m[:,0,0],ref,rtol=0,atol=2e-12)
        rows.append(pd.DataFrame(dict(t=TIME,v=v,k=k,analytic=ref,
                                      propagated=m[:,0,0],error=abs(ref-m[:,0,0]))))
    pd.concat(rows).to_csv(out/"limit.csv",index=False)
    errors = []
    for i in range(len(COHORT)):
        p = design(i)[0]
        m = propagate(p)
        check = matrix_reference(p,TIME[::16])
        delta = abs(m[::16]-check).max()
        nested = abs(m-propagate(p,dt=1/128,steps=2048)[::2]).max()
        if delta>1e-8 or nested>2e-11:
            raise ArithmeticError("Propagation error")
        errors.append(dict(uid=N*i,ode=delta,refinement=nested))
    pd.DataFrame(errors).to_csv(out/"solver.csv",index=False)


def verify(root,write=False):
    out = root/"results"
    df = pd.read_csv(out/"design.csv")
    manifest = pd.read_csv(out/"manifest.csv")
    with np.load(out/"learning.npz",allow_pickle=False) as cache:
        y, counts = cache["truth"],cache["counts"]
    if len(df)!=N*len(COHORT) or len(manifest)!=len(COHORT):
        raise ValueError("Incomplete design")
    diagnostics, checks = [], []
    grid = sphere(64)
    for i,split in enumerate(COHORT):
        row = manifest.iloc[i]
        path = root/f"channels/batch_{i:02d}.npz"
        if row.file!=path.name or sha256(path.read_bytes()).hexdigest()!=row.digest:
            raise ValueError(f"File mismatch {path}")
        sl = slice(i*N,(i+1)*N)
        with np.load(path,allow_pickle=False) as z:
            m, par = z["maps"], z["params"]
            if m.shape!=(N,1025,3,3) or not np.isfinite(m).all():
                raise ValueError("Invalid channel array")
            for key,val in dict(time=TIME,obs=OBS,target=TARGET,shots=SHOTS,
                                ids=np.arange(i*N,(i+1)*N),counts=counts[sl]).items():
                np.testing.assert_array_equal(z[key],val)
            if str(z["split"])!=split or set(df.iloc[sl].split)!={split}:
                raise ValueError("Split mismatch")
        np.testing.assert_allclose(par,df.iloc[sl][NAMES],atol=1e-13)
        np.testing.assert_array_equal(m[:,TARGET],y[sl])
        np.testing.assert_allclose(m[0],propagate(par[0]),atol=1e-11)
        rng = np.random.default_rng(SEED+100+i)
        for j,s in enumerate(SHOTS):
            np.testing.assert_array_equal(observe(m[:,OBS],s,rng),counts[sl,j])
        # Evaluate all environments at forecast horizons, plus every 16th sample.
        minimum = minimum_cp(m[:,::16]).min()
        if minimum < -1e-9:
            raise ArithmeticError("Channel fails CP check")
        checks.append(dict(batch=i,min_eigenvalue=minimum))
        if write:
            for j in range(0,N,17):
                diagnostics.append(dict(uid=i*N+j,split=split,
                                        axes=backflow(m[j],np.eye(3)),
                                        expanded=backflow(m[j],grid),
                                        coarse=backflow(m[j,::8],grid)))
    if write:
        pd.DataFrame(diagnostics).to_csv(out/"revivals.csv",index=False)
        pd.DataFrame(checks).to_csv(out/"audit.csv",index=False)
    print("Verified all 20 archives, compact training cache and shot records")
