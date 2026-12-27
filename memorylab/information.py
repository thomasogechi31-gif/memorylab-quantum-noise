"""Local observability of log amplitude and log switching via exact sensitivities."""
import numpy as np
import pandas as pd
from scipy.linalg import expm, expm_frechet
from .dynamics import generator, INIT, cross


def sensitivity(params, steps=16, dt=12/64):
    """Differentiate a single exponential, then propagate its two tangents."""
    a = generator(*params)*dt
    u = expm(a)
    dv = np.zeros_like(a)
    dv[:3,3:] = dv[3:,:3] = cross(0,0,params[2])
    dk = np.zeros_like(a)
    dk[3:,3:] = -2*params[3]*np.eye(3)
    du = np.stack([expm_frechet(a,b*dt,compute_expm=False) for b in (dv,dk)])
    state = INIT
    tangent = np.zeros((2,6,3))
    maps, derivatives = [], []
    for _ in range(steps):
        tangent = du@state + u@tangent
        state = u@state
        derivatives.append(tangent[:,:3].transpose(1,2,0))
        maps.append(state[:3])
    return np.array(maps),np.array(derivatives)


def information(maps, derivatives, shots):
    """Expected binomial Fisher matrix, treating controls as known."""
    variances = 1-maps.ravel()**2
    if np.any(variances<=0):
        raise ValueError('Boundary outcomes require a separate limiting analysis')
    design = derivatives.reshape(-1,2)/np.sqrt(variances[:,None])
    return shots*(design.T@design)


def analyze(root):
    rows=[]
    df=pd.read_csv(root/'results/design.csv')
    for r in df.query("split not in ['fit','calibration']").itertuples():
        m,j=sensitivity((r.omega,r.detuning,r.amplitude,r.switching,r.gamma))
        for length in (4,8,16):
            f=information(m[:length],j[:length],2048)
            eig,axes=np.linalg.eigh(f)
            rows.append(dict(uid=r.uid,split=r.split,observations=length,
                             smallest=eig[0],largest=eig[1],condition=eig[1]/eig[0],
                             weak_axis_switching_weight=axes[1,0]**2))
    pd.DataFrame(rows).to_csv(root/'results/information.csv',index=False)
