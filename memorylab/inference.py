"""Forecast new tomography records and benchmark a likelihood-based alternative."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from .learn import features, EVAL
from .dynamics import forecast, propagate, trace_rms


def infer(known, counts, shots, root):
    """Inputs per row are (omega, detuning, gamma) and 16 by 3 by 3 counts."""
    known = np.asarray(known)
    counts = np.asarray(counts)
    if counts.shape!=(len(known),16,3,3) or known.shape!=(len(counts),3):
        raise ValueError("Batch dimensions disagree")
    if shots not in (256,2048) or not np.isfinite(counts).all() or np.any(counts%1):
        raise ValueError("Expected integer counts at a supported shot budget")
    if counts.min()<0 or counts.max()>shots:
        raise ValueError("Invalid count")
    x = features(known,2.*counts/shots-1.)
    with np.load(root/f"results/guided_{shots}.npz",allow_pickle=False) as z:
        a = (x-z["x_mean"])/z["x_std"]
        for i in range(3):
            a = a@z[f"w{i}"]+z[f"b{i}"]
            if i<2:
                a = np.tanh(a)
        return np.exp((a*z["y_std"]+z["y_mean"]).clip(-7,2))


def loss(log_pair, control, counts, shots):
    w,d,g = control
    v,k = np.exp(log_pair)
    m = propagate((w,d,v,k,g),dt=12/64,steps=16)[1:]
    p = ((1+m)/2).clip(1e-12,1-1e-12)
    return -np.mean((counts/shots)*np.log(p)+(1-counts/shots)*np.log1p(-p))


def refine(control, counts, shots, start):
    result = minimize(loss,np.log(start),args=(control,counts,shots),
                      method="L-BFGS-B",bounds=[(-6,1)]*2,
                      options={"ftol":1e-13,"gtol":1e-9,"maxiter":100})
    return np.exp(result.x),result.success,result.nfev


def comparison(root):
    out = root/"results"
    design = pd.read_csv(out/"design.csv")
    learned = pd.read_csv(out/"estimates.csv").query("shots==2048").set_index("uid")
    rng = np.random.default_rng(8931)
    records = []
    with np.load(out/"learning.npz",allow_pickle=False) as z:
        obs,truth = z["counts"][:,1],z["truth"]
    for split in EVAL:
        ids = rng.choice(design[design.split==split].uid,64,replace=False)
        known = design.loc[ids,["omega","detuning","gamma"]].values
        estimate = infer(known,obs[ids],2048,root)
        np.testing.assert_allclose(estimate,learned.loc[ids,["v_hat","k_hat"]],atol=1e-9)
        for idx,control,guess in zip(ids,known,estimate):
            for label,start in [("cold",(.65,.45)),("warm",guess)]:
                pair,success,evals = refine(control,obs[idx],2048,start)
                w,d,g = control
                def error(x):
                    return trace_rms(truth[idx],forecast((w,d,*x,g))).mean()
                records.append(dict(uid=idx,split=split,start=label,before=error(start),
                                    after=error(pair),success=success,calls=evals,
                                    amplitude_hat=pair[0],switching_hat=pair[1]))
    pd.DataFrame(records).to_csv(out/"likelihood.csv",index=False)
