"""Commands for regeneration, validation and inference."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from .data import generate, SHOTS
from .validate import verify, benchmarks
from .learn import train
from .inference import comparison, infer
from .dynamics import forecast, minimum_cp, trace_rms


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["run","verify","train","report","predict"])
    p.add_argument("--root",type=Path,default=Path("."))
    p.add_argument("--uid",type=int,default=2800)
    p.add_argument("--shots",type=int,choices=SHOTS,default=2048)
    a = p.parse_args()
    root = a.root
    if a.action=="predict":
        df = pd.read_csv(root/"results/design.csv")
        if a.uid<0 or a.uid>=len(df):
            p.error("Unknown environment ID")
        known = df.loc[[a.uid],["omega","detuning","gamma"]].values
        with np.load(root/"results/learning.npz",allow_pickle=False) as z:
            counts = z["counts"][[a.uid],SHOTS.index(a.shots)]
            truth = z["truth"][a.uid]
        w,d,g = known[0]
        v,k = infer(known,counts,a.shots,root)[0]
        pred = forecast((w,d,v,k,g))
        print("Cohort",df.split.iloc[a.uid],"estimated amplitude and switching",v,k)
        print("Smallest normalized Choi eigenvalue",minimum_cp(pred).min())
        print("Mean error over 13 horizons",trace_rms(truth,pred).mean())
        return
    if a.action=="run":
        if root.exists() and any(root.iterdir()):
            p.error("Choose an empty directory for --root")
        generate(root)
        benchmarks(root)
        verify(root,write=True)
    if a.action=="verify":
        verify(root)
    if a.action in ("run","train"):
        train(root)
        comparison(root)
        from .information import analyze
        analyze(root)
    if a.action in ("run","report"):
        from .plots import render
        render(root)


if __name__=="__main__":
    main()
