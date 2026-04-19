using QuantumNestedSampling
import QuantumNestedSampling.ising_1d
import QuantumNestedSampling.asserting
asserting() = false
using ProfileView
using SparseArrays
using LinearAlgebra
using BenchmarkTools


# What UInt type should I use in my sparse matrices?
function uint_type_for_bits(L :: Real)
    if L < 8
        T = UInt8
    elseif L < 16
        T = UInt16
    elseif L < 32
        T = UInt32
    elseif L < 64
        T = UInt64
    elseif L < 128
        T = UInt128
    else
        error("No int type big enough for L = $L")
    end
    return T
end

uint_type_for_max(max :: Integer) = uint_type_for_bits(log(max)/log(2))

ising_1d_open(;V, J = 1, hz = 0, hx=1) = ising_1d(2^V; hz, hx, pbc=false)

function ising_1d(dim; hz = 0.9045, hx = 1.4, pbc=true)
    L = nqubit_from_dim(dim)
    @assert L >= 2

    N_entry = 2^L * (L+1)
    T = uint_type_for_max(N_entry)
    I = zeros(T, N_entry)
    J = zeros(T, N_entry)
    V = zeros(Float64, N_entry)

    ctr = 1
    for b = 0:2^L-1
        b_bits = digits(b, base=2, pad=L) .|> Bool
        σb     = 2 * b_bits .- 1

        # zz

        diag_val = 0
        for j = 1:L-1
            diag_val += σb[j]*σb[j+1]
        end

        if pbc diag_val += σb[1]*σb[L] end

        diag_val -= hz * sum(σb)

        J[ctr] = b+1
        I[ctr] = b+1
        V[ctr] = diag_val
        ctr += 1

        for j = 1:L
            a_bits = deepcopy(b_bits)
            a_bits[j] = !a_bits[j]

            a = evalpoly(2, a_bits)

            J[ctr] = a+1
            I[ctr] = b+1
            V[ctr] = hx
            ctr += 1
        end
    end

    return sparse(I,J,V)
end


function mean_std_box(x,y,δ)
    xmin = minimum(x)
    xmax = maximum(x)

    box_left = (minimum(x)) : δ : maximum(x)
    box_right = (minimum(x) + δ) : δ : maximum(x) |> collect

    push!(box_right, maximum(x))
    
    @assert box_left[end] != box_right[end] # this could accidentally happen if the range of x is just the right multiple of δ
    @assert length(box_left) == length(box_right)

    m,s,scl = unzip( [(ty = y[l .< x .< r]; ( mean(ty), std(ty), std(ty) /sqrt(length(ty)) ) ) for (l,r) in zip(box_left, box_right)] )
    good = (!).(isnan.(m)) .& (!).(isnan.(s))
    x = (box_left + box_right ) / 2
    return x[good], m[good], s[good], scl[good]
end 


para_ising_parameters = (:J => 1, :h => 5)


V = 8
N = 2^V
h = 1

#H = ising_1d(N, hz = 0, hx = 1)
H = ising_1d_open(;V, hx = 1)
d,v = H |> Array |> eigen
Hd = Diagonal(d)

slalom_pathlength = 8

#d .-= d[1]


nlive = 2
num_slaloms = 4
@show nlive
Emin = -0.2 #*V
Estar, θstar, θ = nested_sampling(Diagonal(d), Emin; nlive, slalom_pathlength, quiet=true)
@btime Estar, θstar, θ = nested_sampling(Diagonal(d), Emin; nlive, slalom_pathlength, quiet=true)
@profview Estar, θstar, θ = nested_sampling(Diagonal(d), Emin; nlive, slalom_pathlength, quiet=true)
