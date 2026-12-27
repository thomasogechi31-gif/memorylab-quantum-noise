# From conditional states to forecasts

## 1. Dynamics and conventions

Time is dimensionless and ℏ = 1. A stationary, symmetric two-state Markov process flips sign at rate k in either direction. Conditional on a sign, the Hamiltonian is

$$H_\pm = [\omega X+(\delta\pm v)Z]/2.$$

The unnormalized state blocks obey

$$\dot\rho_\pm=-i[H_\pm,\rho_\pm]+\frac{\gamma}{2}(Z\rho_\pm Z-\rho_\pm)+k(\rho_\mp-\rho_\pm).$$

Start with half the input density matrix in each block. The sum has trace one and the sign process has zero initial mean. This choice excludes correlations between the initial qubit and its environment. The dephasing term damps transverse components at γ. The factor two multiplying k below follows from subtracting the two jump equations.

For the unnormalized conditional Bloch vectors define r as their sum and s as their difference. Write C(a)b = a × b, D = C((ω,0,δ)) − diag(γ,γ,0) and V = C((0,0,v)). Then

$$G=\begin{pmatrix}D&V\\V&D-2kI\end{pmatrix},\qquad M(t)=(I\quad 0)e^{Gt}\binom{I}{0}.$$

Three simultaneous initial columns reconstruct the unital map. Each column corresponds to the positive eigenstate of a Pauli operator. Identity is fixed, so no translation vector is required. The combined state propagates as a semigroup. The reduced qubit map generally loses this property because s retains information. Restarting at t = 3 with s reset to zero would discard that information. Forecasting instead starts at t = 0 using inferred rates.

We compute one matrix exponential at step h, then fill the next block by multiplying existing histories by powers of that propagator. This uses the full generator, avoiding a splitting approximation between noncommuting drift and noise.

## 2. Solvable limit

Set drive and detuning to zero and remove the factor exp(−γt) from the transverse dynamics. The remaining coherence f satisfies

$$f''+2kf'+v^2f=0,\quad f(0)=1,\quad f'(0)=0.$$

For d² = k² − v² the measured signed coherence is

$$e^{-(\gamma+k)t}\left[\cosh(dt)+k\frac{\sinh(dt)}{d}\right].$$

At k = v the bracket becomes 1 + kt. For v > k the hyperbolic functions reduce to trigonometric functions. At v = 0 the switching rate is completely unobservable. This is a structural degeneracy even with perfect counts.

## 3. Physicality and the forecast metric

With normalized maximally entangled input, the Choi matrix in output-first order is

$$J(M)=\tfrac14[I_4+\sum_{ij}M_{ij}\sigma_i\otimes\sigma_j^T].$$

The transpose matters for Y. Trace preservation and unitality are built into the parametrization. Complete positivity requires nonnegative eigenvalues. A prediction fails when any tested horizon has an eigenvalue below −10⁻⁹. Single-time positivity checks cannot certify a multi-time process with interventions.

For a pure input n the trace distance between two physical outputs is half the length of their Bloch-vector difference. Isotropy gives E[n nᵀ] = I/3. The root mean squared distance is therefore

$$e_t=\|M_t-\widehat M_t\|_F/\sqrt{12}.$$

We average e over horizons, then over environments. When the direct network gives an unphysical matrix this remains a matrix discrepancy. A trace-distance interpretation then need not hold.

## 4. Detecting memory

Opposite pure inputs along n yield distinguishability D(t) = ‖M(t)n‖. Positive increments witness revivals. Sum positive increments first, then maximize over one fixed direction. Maximizing separately at each time would splice several different experiments together. The search uses three Cartesian axes and 64 points on a hemisphere since n and −n give identical distances. Coarse trajectories retain every eighth point. Refining a nested time grid can only increase or preserve positive variation for a fixed direction. The finite search gives a lower bound, with no converse conclusion from a zero value.

## 5. Parameter sensitivity

Let θ = (log v, log k), U = exp(hG), S₀ = [I,0]ᵀ in block notation and T₀ = 0. For each parameter differentiate the full step using the Fréchet derivative L of the exponential.

$$T_{j+1}=UT_j+L_{\exp}(hG,h\partial_\theta G)S_j,\qquad S_{j+1}=US_j.$$

Extract the top three rows. For a measured entry m and N repetitions with p = (1+m)/2, the expected information is

$$F=N\sum_{m}\frac{(\nabla m)(\nabla m)^T}{1-m^2}.$$

The factor 1/4 from differentiating p cancels its counterpart in p(1−p). Boundary probabilities require a separate limit. The smallest eigenvalue measures the least distinguishable local log-parameter direction. The weight on the switching coordinate is squared to remove the arbitrary sign of its eigenvector. These diagnostics assume known controls and use the simulated truth for evaluation only. They neither guarantee global identifiability nor bound the actual error of a biased neural estimator.
