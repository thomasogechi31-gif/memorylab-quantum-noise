# Experimental protocol

## Forward design

Each of 20 independently seeded Latin hypercubes contains 272 parameter vectors. Design seed equals 73471 plus batch index. Count generation uses a separate stream offset by 100. Use the same physical environment for both count budgets, with fresh observations. Split by environment before learning. All times, preparations and budget variants of each ID stay together.

| Batches | Label | Environments | Changed range |
|---|---|---:|---|
| 00–07 | fit | 2,176 | none |
| 08–09 | calibration | 544 | none |
| 10–11 | test | 544 | none |
| 12–13 | slow | 544 | k in [0.025, 0.115] |
| 14–15 | drive | 544 | ω in [1.85, 2.35] |
| 16–17 | weak | 544 | v in [0.08, 0.22] |
| 18–19 | joint | 544 | slow and drive simultaneously |

Standard ranges are ω in [0.35, 1.55], δ in [−0.7, 0.7], γ in [0.005, 0.08], v in [0.28, 1.4] and k in [0.18, 1.20]. The k coordinate is uniform in log space. All others are linear. Only ω, δ and γ are provided as known controls.

## Measurement model

Prepare positive X, Y and Z eigenstates separately. For each, measure X, Y and Z using fresh independent preparations. At times j × 12/64 for j = 1,…,16, draw a binomial count of positive outcomes with success probability (1 + Mᵢⱼ)/2. A full record costs 144 times the per-setting budget, equivalent to 36,864 or 294,912 preparations. There is no simulated measurement backaction shared across times, state-preparation bias, drift or detector misclassification. Targets are exact maps at integer times 4 through 16.

## Learning and evaluation

1. Raw inputs contain three controls and 144 empirical expectations 2c/N − 1. Rich inputs add 96 features using a reference map A propagated with v = 0. Each time contributes the squared Frobenius norm and determinant of the observation plus the trace and three diagonal entries of AᵀM. The trace is redundant by design. The alignment uses an overlap, since dephasing makes A nonorthogonal.
2. Fit feature and target scalers on the fit cohort. Each shot budget has its own models. Hidden widths are 96 and 48 with tanh, Adam, initial learning rate 0.002, batch size 128 and seed 937. Stop using 15% internal validation with patience 16 and at most 350 epochs. The scalers include the internal validation subset. No external calibration or evaluation environments enter those scalers.
3. The direct model predicts 117 entries using rich features. The raw and guided models estimate log v and log k using raw and rich inputs respectively. Ridge uses rich inputs and penalty 25. The nominal estimate uses mean training logs. Clip decoded logs to [−7, 2] and exponentiate. Forecast by propagating the reconstructed generator. The structured methods benefit from known equations and simulated parameter labels. The direct comparison changes both supervision and decoder.
4. For each model and budget calibrate the maximum discrepancy over all future times. Choose the 491st smallest of 544 calibration scores, rounding 0.90 × 545 upward. Coverage counts records whose maximum stays inside the radius. Stratified sampling and shifts limit probabilistic interpretation.
5. Resample 544 matched environment differences 2,000 times with replacement per method comparison. Report empirical percentile endpoints. This descriptive analysis omits training variation, dependence introduced by stratification and multiple-comparison adjustments.
6. Select 64 records per evaluation cohort using seed 8931. At 2,048 shots minimize average binomial negative log likelihood divided by shots, dropping parameter-independent constants. Clip probabilities at 10⁻¹² from either boundary. Fit with L-BFGS-B on log coordinates bounded by [−6, 1], using a fixed (0.65, 0.45) or learned start. Record every endpoint and success flag. The optimizer sees only observations through t = 3. Function calls exclude neural training and do not measure elapsed time.

## Numerical checks

Compare the first environment of each batch against direct integration of complex conditional matrices, then compare to half-step propagation. Check the analytic undriven solution in oscillatory, critical and overdamped regimes. Test the normalized Choi matrix every sixteenth dense time step and at all forecast horizons. Test Fréchet tangents against central differences. A fresh run also recomputes the count streams and verifies the compact cache.
