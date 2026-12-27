# MemoryLab · Forecasting a qubit under switching noise

**How much of a qubit’s future can we infer from three time units of noisy tomography?**

This Python study learns two hidden parameters of a fluctuating environment and uses them to predict a driven qubit's evolution through time 16. The main comparison separates three questions. Does a physically constrained decoder improve forecasting? Will a forecast remain accurate when switching slows down? Could a direct fit to measurement counts do better?

[Six-page research report](MemoryLab_Report.pdf) · [Derivations](docs/theory.md) · [Experimental protocol](docs/protocol.md) · [Data guide](docs/data.md) · [Follow-up experiments](docs/extensions.md)

![Mean error at each forecast horizon](figures/forecast.png)

## Results at a glance

Average map discrepancy over 544 held-out environments and 13 horizons per environment. Lower is better. Shot counts apply to each preparation, measurement axis and observation time.

| Estimator | 256 shots | 2,048 shots |
|---|---:|---:|
| Constant noise parameters | 0.09321 | 0.09321 |
| Direct neural prediction | 0.03515 | 0.02544 |
| Neural rate inference with raw data | 0.02780 | 0.01672 |
| Ridge rate inference with physical features | **0.02001** | 0.01650 |
| Neural rate inference with physical features | 0.02338 | **0.01431** |

The ridge baseline wins at low shot count. At 2,048 shots the guided neural predictor reduces mean error by 44% relative to direct prediction. On a separate 64-record subset of this standard cohort, likelihood refinement reduces guided error from 0.01399 to 0.00385. A fixed initialization reaches almost identical accuracy. The learned start can reduce solver calls.

The guided method's standard-calibration radius covers only **1 of 544** environments under combined strong drive and slow switching. A decoder can produce a physically valid answer while inferring the wrong environment.

![Generalization by regime](figures/shift.png)

## Run on macOS or Linux

Use Python 3.12. From the extracted MemoryLab directory run the following.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python -m unittest discover -s tests -v
python -m memorylab predict --uid 2800 --shots 2048
```

The supplied checkpoint predicts amplitude 0.46088 and switching rate 0.35071 for this example. An environment ID indexes a simulated record. The prediction command uses hidden truth only to score the output.

| Command | Inputs and effects |
|---|---|
| `python -m memorylab report` | Rebuild all six figures and the PDF from the result tables |
| `python -m memorylab train` | Refit models and overwrite training outputs, likelihood study and information diagnostics using the compact cache |
| `python -m memorylab verify` | Check full channel shards against the manifest, measurements and numerical constraints |
| `python -m memorylab run --root local/replica` | Generate a fresh dataset and repeat the entire analysis in an empty directory |

Both editions include code, tests, tables, numerical weights and the compact observations. Full includes all 5,576,000 time-resolved maps across 20 compressed files. Compact can regenerate these via the last command. Allow at least 1 GB free space for a new run in addition to the installation. Model training can vary slightly across BLAS implementations. Check numerical results before comparing archive bytes.

## Code map

- `memorylab/dynamics.py` constructs and solves the coupled Bloch equations.
- `memorylab/data.py` samples environments and simulates finite-count tomography.
- `memorylab/validate.py` cross-checks the dynamics against conditional density matrices.
- `memorylab/learn.py` implements the competing regressors, calibration and paired comparisons.
- `memorylab/inference.py` evaluates plain-array checkpoints and refines noise estimates.
- `memorylab/information.py` differentiates matrix exponentials to measure local identifiability.
- `memorylab/plots.py` produces the report and figures. Narrative interpretation refers to the reference design.

## Provenance

This is an AI-generated computational study built with OpenAI assistance. All data are synthetic. The repository makes no claim of experimental validation, peer review, institutional endorsement or thesis authorship. Report personal extensions separately with their code, assumptions and results.
