# Follow-up experiments

These are proposed research tasks. Keep the reference run intact and record changes in separate commits.

## Does waiting help at fixed cost?

Use a fixed 294,912 preparations per environment. Compare 4, 8 and 16 observation times at 8,192, 4,096 and 2,048 shots per setting respectively. First spread every design over the same three time units. Then keep only the earliest times. Compare log determinants and smallest information eigenvalues. Validate the ranking using likelihood fits on matched environments. Retrain neural models for new input grids.

## What if the detector is biased?

Introduce unequal probabilities a and b of recording a false positive and false negative. Change measured probabilities to a + (1 − a − b)p. Start with a = 0.01 and b = 0.04. Fit the original likelihood and a corrected likelihood with known readout errors. Keep exact maps unchanged. Measure the paired change in forecast error and the fraction exceeding the original radius. Repeat with estimated rates from a separate finite calibration set.

## Is the noise model adequate?

Substitute a sum of two independent fluctuators. Evolve four conditional blocks labelled by both signs. Each block exchanges population with its two one-flip neighbors. Recover the one-fluctuator limit by setting the second amplitude to zero, then test whether residual structure detects the missing timescale. Select the detection threshold using only calibration data. Report false alarms and missed detections by secondary amplitude.

## Can the learned initialization save work?

Repeat training under five independent seeds. Benchmark identical subsets with fixed-start, guided-start and multi-start likelihood fits. Record CPU time, objective calls, failure flags, and the log-likelihood gap. Include checkpoint loading and feature construction in end-to-end timing. Estimate how many repeated forecasts are required to offset training cost.
