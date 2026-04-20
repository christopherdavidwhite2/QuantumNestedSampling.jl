using QuantumNestedSampling
using LinearAlgebra
using StaticArrays

import QuantumNestedSampling: ising_1d, asserting, _jog, _slalom, SubspaceConstraint, _jog_analytic_energy, energy

asserting() = false

V = 8
N = 2^V
H = ising_1d(N; hz=0, hx=1, pbc=false)
d, _ = H |> Array |> eigen
Hd = Diagonal(d)

# Track stats
const inner_count = Ref(0)
const k_total    = Ref(0)
const k_max_seen = Ref(0)

orig_jog_analytic = QuantumNestedSampling._jog_analytic_energy

function counting_jog(Heff, cutoff, dt, maxsteps)
    r = orig_jog_analytic(Heff, cutoff, dt, maxsteps)
    inner_count[] += 1
    k_total[] += r[3]
    k_max_seen[] = max(k_max_seen[], r[3])
    return r
end

# Monkey patch — won't work, _jog dispatches on the inner. Let's do it differently:
# directly run nested_sampling and count slalom calls.

# Easier: just instrument with counters via overload of _jog.
# Eval into the module:
@eval QuantumNestedSampling begin
    const _stats_inner = Ref(0)
    const _stats_k_sum = Ref(0)
    const _stats_k_max = Ref(0)
    function _stats_reset!()
        _stats_inner[] = 0
        _stats_k_sum[] = 0
        _stats_k_max[] = 0
    end
end

# wrap _jog_analytic_energy with stats
@eval QuantumNestedSampling function _jog_analytic_energy(Heff::SMatrix{2,2,ComplexF64,4}, cutoff::Float64, dt::Float64, maxsteps::Int)
    h11 = real(Heff[1,1])
    h22 = real(Heff[2,2])
    h12 = Heff[1,2]
    cE  = (h11 + h22) / 2
    aE  = (h11 - h22) / 2
    bE  = real(h12)
    R   = sqrt(aE*aE + bE*bE)

    abs_dt = abs(dt)
    K_dist = Int(floor((π - abs_dt) / abs_dt)) + 1
    K_max  = maxsteps < K_dist ? maxsteps : K_dist

    k_violate::Int = if R == 0.0
        cE >= cutoff ? 1 : K_max + 1
    else
        thresh = (cutoff - cE) / R
        if thresh >= 1.0
            K_max + 1
        elseif thresh <= -1.0
            1
        else
            α = acos(thresh)
            φ = atan(bE, aE)
            τ_1 = -φ + 2 * dt
            if cos(τ_1) >= thresh
                1
            else
                τ_n = mod(τ_1 + π, 2π) - π
                Δ = if dt > 0
                    τ_n < -α ? -α - τ_n : 2π - α - τ_n
                else
                    τ_n > α ? τ_n - α : τ_n + 2π - α
                end
                kk = 1 + Int(ceil(Δ / (2 * abs_dt)))
                kk < 2 ? 2 : kk
            end
        end
    end

    if k_violate > K_max
        k = K_max
        constraint_satisfied = (true,)
    else
        k = k_violate
        constraint_satisfied = (false,)
    end

    _stats_inner[] += 1
    _stats_k_sum[] += k
    _stats_k_max[] = max(_stats_k_max[], k)

    t = k * dt
    sn_exact, cs_exact = sincos(t)
    unew = SVector(cs_exact, sn_exact)
    v_parallel_transport = SVector{2}(-sn_exact, cs_exact)
    return unew, v_parallel_transport, k, constraint_satisfied
end

QuantumNestedSampling._stats_reset!()
nlive = 2; slalom_pathlength = 8; Emin = -0.2

nested_sampling(Hd, Emin; nlive, slalom_pathlength, quiet=true)

println("inner calls (jog): ", QuantumNestedSampling._stats_inner[])
println("avg k per call:    ", QuantumNestedSampling._stats_k_sum[]/QuantumNestedSampling._stats_inner[])
println("max k:             ", QuantumNestedSampling._stats_k_max[])
println("total k (steps):   ", QuantumNestedSampling._stats_k_sum[])
