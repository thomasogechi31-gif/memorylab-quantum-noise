"""Forecast channels using matched neural regressors and structured decoders."""
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from .data import NAMES, SHOTS
from .dynamics import propagate, forecast, trace_rms, minimum_cp, OBS

LEVEL = .90
EVAL = ["test","slow","drive","weak","joint"]


def features(known, m):
    """Known controls plus raw and rotation-compensated tomography features."""
    clean = np.stack([propagate((w,d,0.,0.,g),dt=12/64,steps=16)[1:]
                      for w,d,g in known])
    aligned = clean.swapaxes(-1,-2)@m
    norm = np.sum(m*m,axis=(-1,-2))
    residual = np.trace(aligned,axis1=-2,axis2=-1)
    rich = np.column_stack([known,m.reshape(len(m),-1),norm,residual,
                            np.linalg.det(m),aligned.diagonal(axis1=-2,axis2=-1).reshape(len(m),-1)])
    return rich


def fit_predict(x, y, fit, linear=False, export=None):
    """Fit all scalers on the training environments only."""
    xs = StandardScaler().fit(x[fit])
    ys = StandardScaler().fit(y[fit])
    xx = xs.transform(x)
    estimator = Ridge(alpha=25) if linear else MLPRegressor(
        hidden_layer_sizes=(96,48), activation="tanh", learning_rate_init=.002,
        random_state=937, early_stopping=True, validation_fraction=.15,
        n_iter_no_change=16, max_iter=350, batch_size=128)
    estimator.fit(xx[fit],ys.transform(y[fit]))
    if export is not None:
        np.savez_compressed(export,x_mean=xs.mean_,x_std=xs.scale_,y_mean=ys.mean_,y_std=ys.scale_,
                            **{f"w{i}":a for i,a in enumerate(estimator.coefs_)},
                            **{f"b{i}":a for i,a in enumerate(estimator.intercepts_)})
    return ys.inverse_transform(estimator.predict(xx))


def physical(known, log_noise):
    """Positivity of rates is structural. Guard extreme out-of-domain logits."""
    v,k = np.exp(log_noise.clip(-7,2)).T
    w,d,g = known.T
    par = np.column_stack([w,d,v,k,g])
    return np.stack([forecast(row) for row in par])


def radius(scores, coverage=LEVEL):
    n = len(scores)
    rank = int(np.ceil((n+1)*coverage))
    if rank>n:
        return np.inf
    return np.sort(scores)[rank-1]


def measure(truth, pred, cal):
    error = trace_rms(truth,pred)
    score = error.max(axis=1)
    q = radius(score[cal])
    eig = minimum_cp(pred).min(axis=1)
    return dict(mean_error=error.mean(axis=1),last_error=error[:,-1],score=score,
                radius=q,covered=(score<=q).astype(int),min_choi=eig,
                invalid=(eig < -1e-9).astype(int))


def summarize(frame):
    out = frame[frame.split.isin(EVAL)]
    return out.groupby(["shots","split","method"],as_index=False).agg(
        n=("uid","size"),mean=("mean_error","mean"),median=("mean_error","median"),
        p90=("mean_error",lambda x:x.quantile(.9)),last=("last_error","mean"),
        invalid=("invalid","mean"),radius=("radius","first"),coverage=("covered","mean"))


def paired(frame):
    """Bootstrap the same test environment IDs for both methods."""
    rng = np.random.default_rng(772)
    rows = []
    for (shot,group),g in frame[frame.split.isin(EVAL)].groupby(["shots","split"]):
        table = g.pivot(index="uid",columns="method",values="mean_error")
        for other in ["direct","ridge","nominal","raw"]:
            gain = (table[other]-table.guided).values
            means = rng.choice(gain,(2000,len(gain))).mean(1)
            low,high = np.quantile(means,[.025,.975])
            rows.append(dict(shots=shot,split=group,compared=other,
                             gain=gain.mean(),low=low,high=high))
    return pd.DataFrame(rows)


def train(root):
    out = root/"results"
    df = pd.read_csv(out/"design.csv")
    params = df[NAMES].values
    known = params[:,[0,1,4]]
    noise = np.log(params[:,[2,3]])
    fit = (df.split=="fit").values
    cal = (df.split=="calibration").values
    hold = ~fit
    with np.load(out/"learning.npz",allow_pickle=False) as z:
        all_counts, truth = z["counts"],z["truth"]
    frames, inferred, curves = [], [], []
    for j,shots in enumerate(SHOTS):
        m = 2.*all_counts[:,j]/shots-1
        x = features(known,m)
        raw = x[:,:3+16*9]
        def record(method, prediction):
            f = df[["uid","split"]].copy()
            for col,val in measure(truth,prediction,cal).items():
                f[col] = val
            frames.append(f[hold].assign(shots=shots,method=method))
            for split in EVAL:
                mask = (df.split==split).values
                err = trace_rms(truth[mask],prediction[mask])
                curves.append(pd.DataFrame(dict(time=np.arange(4,17),error=err.mean(0),
                                                shots=shots,method=method,split=split)))
        direct = fit_predict(x,truth.reshape(len(df),-1),fit).reshape(truth.shape)
        record("direct",direct)
        for method in ("nominal","ridge","raw","guided"):
            if method=="nominal":
                est = np.broadcast_to(noise[fit].mean(0),noise.shape)
            else:
                est = fit_predict(raw if method=="raw" else x,noise,fit,method=="ridge",
                                  out/f"guided_{shots}.npz" if method=="guided" else None)
            record(method,physical(known,est))
            if method=="guided":
                details = df.copy()
                details[["v_hat","k_hat"]] = np.exp(est.clip(-7,2))
                inferred.append(details[hold].assign(shots=shots))
        print("Completed",shots,flush=True)
    results = pd.concat(frames,ignore_index=True)
    for name,table in dict(metrics=summarize(results),errors=results,
                           estimates=pd.concat(inferred),paired=paired(results),
                           horizons=pd.concat(curves)).items():
        table.to_csv(out/f"{name}.csv",index=False)
