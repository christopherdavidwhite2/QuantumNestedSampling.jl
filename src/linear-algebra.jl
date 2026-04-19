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


function cx_gradient_householder_reflection!(v :: Array{ComplexF64}, u :: Array{ComplexF64}, vRI :: Array{Float64}, uRI :: Array{Float64})
    dim = length(v)
    @cassert length(vRI) == 2*dim
    @cassert length(uRI) == 2*dim
    @cassert length(u) == dim 

    @. vRI[1:dim] = real(v)
    @. vRI[dim+1:end] = imag(v)
    @. uRI[1:dim] = real(u)
    @. uRI[dim+1:end] = imag(u)
    urefl_RI = householder_reflection!(vRI,uRI)
    for j = 1:dim 
        u[j] = urefl_RI[j] + im*urefl_RI[j + dim]
    end
    #@. u = urefl_RI[1:dim] + im*urefl_RI[dim+1:end]
    return u
end

function project_out!(u,v)
    ovlp = u'*v/norm(u)^2
    @. v = v - u*ovlp
end

