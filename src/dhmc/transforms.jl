# Transforms and quadrature rules for translated Stan programs.

"""
    sum_to_zero(x) -> Vector

Stan's `sum_to_zero_vector[K]`: the `K - 1` free values `x` mapped to `K` values
`a = H x` that sum to zero, with `H` the `K × (K - 1)` Helmert basis (orthonormal
columns that sum to zero; any such basis gives the same distribution of `a` as
Stan's isometric transform). `H` is not formed: O(K) operations. The transform
has a constant Jacobian, and `sum(abs2, a) == sum(abs2, x)`.
See [`sum_to_zero_adjoint`](@ref) for the gradient.
"""
function sum_to_zero(x::AbstractVector)
    K = length(x) + 1
    a = zeros(eltype(x), K)
    s = zero(eltype(x))
    for j in K-1:-1:1
        c = x[j] / sqrt(j * (j + 1))
        s += c
        a[j] += s
        a[j+1] -= j * c
    end
    a
end

"""
    sum_to_zero_adjoint(g) -> Vector

`H' g` for the Helmert basis `H` of [`sum_to_zero`](@ref): the gradient with
respect to `x` of a function of `a = sum_to_zero(x)` with gradient `g`.
"""
function sum_to_zero_adjoint(g::AbstractVector)
    K = length(g)
    x = zeros(eltype(g), K - 1)
    s = zero(eltype(g))
    for j in 1:K-1
        s += g[j]
        x[j] = (s - j * g[j+1]) / sqrt(j * (j + 1))
    end
    x
end

"""
    gauss_hermite(n) -> (nodes, weights)

The `n`-point Gauss-Hermite rule for `∫ f(x) exp(-x²) dx` (Golub-Welsch).
"""
function gauss_hermite(n::Integer)
    E = eigen(SymTridiagonal(zeros(n), [sqrt(k / 2) for k in 1:n-1]))
    E.values, sqrt(π) .* E.vectors[1, :] .^ 2
end

"""
    gauss_legendre(n) -> (nodes, weights)

The `n`-point Gauss-Legendre rule for `∫₋₁¹ f(x) dx` (Golub-Welsch).
"""
function gauss_legendre(n::Integer)
    E = eigen(SymTridiagonal(zeros(n), [k / sqrt(4k^2 - 1) for k in 1:n-1]))
    E.values, 2 .* E.vectors[1, :] .^ 2
end
