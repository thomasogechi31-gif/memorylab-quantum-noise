"""Stratified synthetic environments. No time point is split across cohorts."""
from pathlib import Path
from hashlib import sha256
import numpy as np
import pandas as pd
from scipy.stats import qmc
from .dynamics import TIME, OBS, TARGET, propagate

SEED = 73471
SHOTS = (256,2048)
N = 272
NAMES = ["omega","detuning","amplitude","switching","gamma"]
COHORT = ["fit"]*8+["calibration"]*2+["test"]*2+["slow"]*2+["drive"]*2+["weak"]*2+["joint"]*2


def design(index):
    unit = qmc.LatinHypercube(d=5,seed=SEED+index).random(N)
    w = (.35,1.55) if COHORT[index] not in ("drive","joint") else (1.85,2.35)
    k = (.18,1.20) if COHORT[index] not in ("slow","joint") else (.025,.115)
    amp = (.08,.22) if COHORT[index]=="weak" else (.28,1.4)
    return np.column_stack([w[0]+np.ptp(w)*unit[:,0],1.4*unit[:,1]-.7,
                            amp[0]+np.ptp(amp)*unit[:,2],k[0]*(k[1]/k[0])**unit[:,3],
                            .005+.075*unit[:,4]])


def observe(m, shots, rng):
    prob = (1+m)*.5
    if not np.isfinite(prob).all() or prob.min()<-1e-9 or prob.max()>1+1e-9:
        raise ValueError("Invalid probability")
    return rng.binomial(shots,prob.clip(0,1)).astype("uint16")


def generate(root):
    out = root/"channels"
    out.mkdir(parents=True,exist_ok=True)
    (root/"results").mkdir(exist_ok=True)
    manifest, labels = [], []
    for index,split in enumerate(COHORT):
        par = design(index)
        exact = np.stack([propagate(p) for p in par])
        rng = np.random.default_rng(SEED+100+index)
        counts = np.stack([observe(exact[:,OBS],s,rng) for s in SHOTS],1)
        ids = index*N+np.arange(N)
        path = out/f"batch_{index:02d}.npz"
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, time=TIME, maps=exact, params=par, ids=ids,
                            shots=SHOTS, counts=counts, obs=OBS, target=TARGET, split=split)
        tmp.replace(path)
        labels.append(pd.DataFrame(par,columns=NAMES).assign(uid=ids,split=split))
        manifest.append(dict(file=path.name,split=split,size=path.stat().st_size,
                             digest=sha256(path.read_bytes()).hexdigest()))
        print(path.name,path.stat().st_size,flush=True)
        # Compact training cache is assembled below from the full grid.
    pd.DataFrame(manifest).to_csv(root/"results/manifest.csv",index=False)
    pd.concat(labels).to_csv(root/"results/design.csv",index=False)
    cache(root)


def cache(root):
    pieces = []
    for i in range(len(COHORT)):
        with np.load(root/f"channels/batch_{i:02d}.npz",allow_pickle=False) as z:
            pieces.append((z["counts"],z["maps"][:,TARGET]))
    counts,truth = map(np.concatenate,zip(*pieces))
    np.savez_compressed(root/"results/learning.npz",counts=counts,truth=truth)
