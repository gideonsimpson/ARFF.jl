"""
    assemble_matrix!(S::Matrix{TB}, ϕ::ActivationFunction{TB}, 
    x_data::Vector{Vector{TF}}, ω_vals::Vector{Vector{TF}}) where {TB<:Number,TF<:AbstractFloat}

Assemble the design matrix using the current ω values and x measurement positions with defined features function.
"""
function assemble_matrix!(S::Matrix{TY}, ϕ::ActivationFunction{TY}, 
    x_data::AbstractVector{TX}, ω_vals::AbstractVector{TX}) where {TY<:Number,TF<:AbstractFloat,TX<:AbstractVector{TF}}
    N = length(x_data)
    K = length(ω_vals)

    Threads.@threads for k in 1:K
        for n in 1:N
            S[n, k] = ϕ(ω_vals[k], x_data[n])
        end
    end
    S
end


"""
    solve_normal!(β, S, y_data; λ = 1e-8)

Solve the regularized linear system using the normal equations.
### Fields
* `β` - The vector of coefficients that will be obtained
* `S` - The design matrix
* `y_data` - y coordinates
* `λ = 1e-8` - Regularization parameter
"""
function solve_normal!(β::AbstractVecOrMat{TY}, S::AbstractMatrix{TY}, y_data::AbstractVecOrMat{TY}; λ=1e-8) where {TY<:Number}
    N = size(S, 1)
    
    β .= (S' * S + λ * N * I) \ (S' * y_data)

    β
end

"""
    _robust_svd(S::AbstractMatrix)

Compute the singular value decomposition (SVD) of `S` using the default SVD
algorithm.

If the default algorithm fails with a positive LAPACK error code and all entries
of `S` are finite, retry the decomposition using `LinearAlgebra.QRIteration()`.

This fallback is intended to handle occasional convergence failures of the
divide-and-conquer SVD algorithm, particularly for numerically rank-deficient or
highly ill-conditioned design matrices.

A warning is emitted when the fallback is invoked. All other exceptions,
including failures of the fallback algorithm, are propagated to the caller.

The input matrix `S` is not modified.

Returns an `SVD` factorization.
"""
function _robust_svd(S::AbstractMatrix)
    try
        return svd(S)
    catch err
        if err isa LinearAlgebra.LAPACKException && err.info > 0

            all(isfinite, S) || rethrow()

            @warn "Default SVD failed; retrying with QR iteration" size(S) exception=err

            return svd(S; alg=LinearAlgebra.QRIteration())
        else
            rethrow()
        end
    end
end

"""
    solve_normal_svd!(β, S, y_data; λ=1e-8)

Solve the regularized least-squares problem

    (1/N) * ‖Sβ - y_data‖² + λ * ‖β‖²,

where `N = size(S, 1)`, using the singular value decomposition of the design
matrix `S`.

The SVD formulation avoids explicitly forming the normal matrix `S' * S`. If the
default SVD algorithm fails to converge, the decomposition is retried using QR
iteration via the internal helper function `_robust_svd`.

# Arguments
- `β`: Vector or matrix in which the regression coefficients are stored.
- `S`: Design matrix.
- `y_data`: Vector or matrix of observed response values.

# Keyword arguments
- `λ=1e-8`: Regularization parameter.

# Returns
The updated coefficient array `β`.
"""
function solve_normal_svd!(β::AbstractVecOrMat{TY}, S::AbstractMatrix{TY}, y_data::AbstractVecOrMat{TY}; λ=1e-8) where {TY<:Number}

    F = _robust_svd(S)
    N = size(S, 1)

    β .= F.V * diagm(@. F.S / (F.S^2 + λ * N)) * F.U' * y_data;

    β
end