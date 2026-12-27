# Reading the simulation archive

Use the zero-based uid as the join key. Divide by 272 to find the batch, taking the remainder for the row. Arrays store output axis first and preparation axis second in X, Y, Z order.

```python
import numpy as np
from memorylab.dynamics import minimum_cp, backflow, sphere

batch, row = divmod(2800, 272)
with np.load(f"channels/batch_{batch:02d}.npz", allow_pickle=False) as z:
    channel = z["maps"][row]
    times = z["time"]
    print(z["split"], z["params"][row])
    print(minimum_cp(channel).min(), backflow(channel, sphere(64)))
    print(times[z["obs"]], times[z["target"]])
```

Each shard holds maps of shape (272, 1025, 3, 3), counts of shape (272, 2, 16, 3, 3), parameters in order ω, δ, v, k, γ, and the keys time, obs, target, shots, ids and split. The time step is 1/64. The obs and target arrays contain integer indices. Counts are numbers of positive outcomes. The shot axis follows [256, 2048].

## Result tables

- design.csv records physical settings. Columns amplitude and switching are hidden labels.
- manifest.csv lists the full shard filenames, sizes and SHA-256 digests.
- learning.npz contains counts and truth. Truth has shape (5440, 13, 3, 3). Use only for supervision or evaluation.
- guided_256.npz and guided_2048.npz hold affine transforms, weights and biases for plain NumPy inference.
- errors.csv and estimates.csv record held-out diagnostics and guided rates respectively. Filter the calibration rows before scoring.
- metrics.csv aggregates by budget, regime and method. The last column named last in the metric schema represents the mean final-time error. invalid and coverage are fractions.
- horizons.csv resolves the forecast by time. paired.csv gives comparator minus guided mean error, with descriptive resampling limits.
- likelihood.csv records paired optimizations. calls counts objective evaluations, including numerical gradient work.
- information.csv gives local information by prefix length at the higher shot budget. A large condition number signals unequal sensitivities.
- audit.csv, solver.csv and limit.csv record channel positivity, ODE and step-size discrepancies, and analytic coherence checks.
- revivals.csv stores three finite-grid distinguishability witnesses for 320 selected environments.

## Reuse the estimator from Python

```python
from pathlib import Path
import numpy as np
import pandas as pd
from memorylab.inference import infer, refine

ids = [2800, 3400]
controls = pd.read_csv("results/design.csv").loc[ids, ["omega","detuning","gamma"]].values
with np.load("results/learning.npz", allow_pickle=False) as z:
    counts = z["counts"][ids, 1]
estimates = infer(controls, counts, 2048, Path("."))
for control, record, start in zip(controls, counts, estimates):
    print(start, refine(control, record, 2048, start))
```
