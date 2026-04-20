export householder_reflection, householder_reflection!
export cx_gradient_householder_reflection!
export project_out!

# Householder reflection of u about v
# Better to use 
function householder_reflection(v,u)
    v /= norm(v)
    return u - 2*(v'*u)*v
end

# Householder reflection of u about v.
# v is normalized in place but otherwise preserved.
function householder_reflection!(v,u)
    v ./= norm(v)
    α = 2*(v'*u)
    @inbounds @simd for i in eachindex(u, v)
        u[i] -= α * v[i]
    end
    return u
end


function cx_gradient_householder_reflection!(v :: Array{ComplexF64}, u :: Array{ComplexF64}, vRI, uRI)
    @cassert length(u) == length(v)

    # Householder reflection of u about v, treating C^n as R^{2n}:
    #     u_refl = u - 2 * Re(v'*u) / Re(v'*v) * v
    # We don't need the vRI/uRI scratch buffers in this direct formulation,
    # but they're kept in the signature for back-compat.
    nv2 = zero(Float64)
    vu  = zero(Float64)
    @inbounds @simd for i in eachindex(u, v)
        vi = v[i]
        ui = u[i]
        nv2 += abs2(vi)
        vu  += real(vi) * real(ui) + imag(vi) * imag(ui)
    end
    α = 2 * vu / nv2
    @inbounds @simd for i in eachindex(u, v)
        u[i] -= α * v[i]
    end
    return u
end

function project_out!(u, v)
    # Single-pass dot + norm avoids two separate reductions over u.
    T_u = eltype(u)
    T_uv = promote_type(T_u, eltype(v))
    nu2 = zero(real(T_u))
    uv  = zero(T_uv)
    @inbounds @simd for i in eachindex(u, v)
        ui = u[i]
        nu2 += abs2(ui)
        uv  += conj(ui) * v[i]
    end
    ovlp = uv / nu2
    @inbounds @simd for i in eachindex(u, v)
        v[i] -= u[i] * ovlp
    end
    return v
end

