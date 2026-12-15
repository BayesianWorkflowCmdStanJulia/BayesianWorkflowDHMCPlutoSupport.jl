# Basis functions and spectral densities of the Hilbert space approximate Gaussian process
# (Riutort-Mayol et al.), as the Stan functions of the birthday case study (Chapter 27).
# (`diagSPD_periodic` needs a log Bessel function with derivatives and stays in the notebooks.)

"""
    PHI(M, L, x) -> Matrix

The first `M` basis functions of the approximate GP with the squared
exponential (or any stationary) kernel on `[-L, L]`, evaluated at `x`
(Stan's `PHI(N, M, L, x)`).
"""
PHI(M, L, x) = [sin(π / (2L) * (xi + L) * j) / sqrt(L) for xi in x, j in 1:M]

"""
    PHI_periodic(J, w0, x) -> Matrix

The `2J` cosine and sine basis functions of the periodic approximate GP with
frequency `w0`, evaluated at `x` (Stan's `PHI_periodic`).
"""
PHI_periodic(J, w0, x) = [[cos(w0 * xi * j) for xi in x, j in 1:J] [sin(w0 * xi * j) for xi in x, j in 1:J]]

"""
    diagSPD_EQ(alpha, rho, L, M) -> Vector

The square roots of the spectral density of the squared exponential kernel
(magnitude `alpha`, length scale `rho`) at the first `M` frequencies of
[`PHI`](@ref) (Stan's `diagSPD_EQ`).
"""
diagSPD_EQ(alpha, rho, L, M) = alpha .* sqrt(sqrt(2π) * rho) .* exp.(-0.25 .* (rho * π / 2 / L)^2 .* (1:M) .^ 2)
