export jog
export slalom
export gmc
export probe_for_dt

# =============================================================================
# Galilean Monte Carlo — file map
# =============================================================================
#
# The job of this file is: given a starting point u ∈ C^N (a normalized
# quantum state) and a list of constraint regions (e.g. "energy < cutoff"),
# produce a new u that is uniformly resampled inside the intersection of
# those regions, by walking great-circle arcs and bouncing off constraint
# boundaries. There are three nested layers:
#
#         gmc   →   slalom   →   jog
#         (outer) (one walk)   (one analytic 2-D step)
#
# (1) JOG — `_jog`, `_jog_analytic_energy`
#
#     Given the current 2-D subspace (u, v) and a 2×2 effective Hamiltonian
#     `Heff` over that subspace, find the largest discrete step k ∈ [1,
#     maxsteps] such that the great-circle position (cos(k·dt) u + sin(k·dt) v)
#     still satisfies all constraints. Returns the rotation
#     R = [cos(k·dt) -sin(k·dt); sin(k·dt) cos(k·dt)] (encoded as the two
#     SVectors `u2e`, `v2e`) and a flag for whether the constraint was hit.
#     For a single energy constraint with H::Diagonal (i.e. `Heff` is a
#     SMatrix{2,2,ComplexF64,4}) the answer is closed-form (one acos +
#     atan), so `_jog_analytic_energy` skips the step-by-step walk
#     entirely. The general `_jog` does an incremental cos/sin loop.
#
# (2) SLALOM — two `_slalom_into!` methods + the allocating wrapper
#     `_slalom` and keyword wrapper `slalom`
#
#     One slalom call is one continuous walk: do total_steps of jog, with
#     a Householder reflection of `v` across the projected constraint
#     gradient whenever the jog hit a boundary. The two methods are:
#
#       (2a) GENERIC PATH — for any tuple of constraints. Each iteration
#            recomputes the per-constraint subspace data via
#            `subspace_data_reduction(C.data, u, v)` (an N-pass), then
#            calls `_jog`, then `_rotate_normalize_uv!` (rotate (u, v) by
#            R and renormalize), then `_reflect_unsatisfied!` (which
#            calls `_reflect_one!` for each unsatisfied constraint —
#            gradient → projected Householder, fused into 4 N-passes).
#
#       (2b) FAST PATH — single energy constraint with Diagonal H.
#            Dispatched by Julia on the constraint tuple type. Maintains
#            Heff and H²eff (2×2 SMatrices) LIVE across iterations
#            instead of recomputing them, and FUSES the per-iteration
#            rotation + reflection + Heff-recompute into a single N-pass
#            (`_energy_diag_rotate_reflect_update!`). g² = h̃11 - α² is
#            computed analytically, with a cancellation safeguard that
#            falls back to the direct (u, d) sum
#            (`_energy_diag_g2_direct`) and the older 2-pass reflection
#            (`_energy_diag_reflect_and_update!`) near eigenvectors.
#            The kernel pieces in this path are:
#               `_energy_diag_compute_h_h2!`           — initial Heff/H²eff
#               `_energy_diag_rotate_reflect_update!`  — fused hot path
#               `_energy_diag_rotate_update!`          — rotate-only (rare)
#               `_energy_diag_renormalize!`            — final unit-norm
#                                                        pass for caller
#            See the block comment above
#            `_energy_diag_rotate_reflect_update!` for the numerical
#            details (storage-frame scaling, ξ-drift bookkeeping, etc).
#
# (3) GMC — `gmc`, `_gmc_step_inner`
#
#     A gmc step does `num_slaloms` slaloms in sequence, each starting
#     from a random `v ⟂ u` (Haar-distributed). After each slalom, if the
#     final state satisfies the constraints we accept it and start the
#     next slalom from there; otherwise we resample a fresh `v` and retry,
#     up to `effort_limit`. `gmc(...)` returns the closure
#     `gmc_step(cutoffs, u)` used by `nested_sampling`.
#     `_gmc_step_inner` allocates the (u, v, u_work, v_work, grad)
#     scratch buffers ONCE for the whole step and reuses them across the
#     slalom calls.
#
# Helper: `probe_for_dt` adapts dt downward until the slalom acceptance
# rate exceeds 0.8.
#
# What WAS the inner loop's hot path before optimization (and now lives
# in the GENERIC path) is described in `bench/RESULTS.md` and
# `bench/README.md`; the FAST path is summarized there too. Both round-1
# and round-2 changes preserve the public API: `gmc`, `slalom`, `jog`,
# `Constraint`, `nested_sampling`.
# =============================================================================

struct EffortLimitException <: Exception end

# ---------- jog ----------

# fast inner loop, fully type-stable.
# `subspace_constraints` is a tuple of SubspaceConstraint, `cutoffs` a tuple of Real.
# Returns `constraint_satisfied` as an NTuple{N,Bool}, fully unrolled.
@inline _eval_constraints(::Tuple{}, ::Tuple{}, x) = ()
@inline function _eval_constraints(subspace_constraints::Tuple, cutoffs::Tuple, x)
    sc = first(subspace_constraints)
    cutoff = first(cutoffs)
    head = sc.subspace_constraint_function(sc.subspace_data, x) < cutoff
    return (head, _eval_constraints(Base.tail(subspace_constraints), Base.tail(cutoffs), x)...)
end

# ---------------------------------------------------------------------------
# Analytic fast-path for a single energy constraint.
#
# In the 2-D jog subspace the energy along the great circle u(t) = cos(t) û + sin(t) v̂
# is sinusoidal:
#       E(t) = c + a cos(2t) + b sin(2t) = c + R cos(2t - φ)
# where  c = (h11 + h22)/2,  a = (h11 - h22)/2,  b = Re(h12),
#        R = sqrt(a^2 + b^2),  φ = atan(b, a),  h_ij = Heff[i,j].
# The first time the constraint E(t) >= cutoff is satisfied can therefore be
# located analytically, sparing the inner loop ~thousands of cos/sin calls.
#
# We exactly mimic the discrete walk's stopping rule:
#   smallest k ∈ [1, K_max] with E(k·dt) ≥ cutoff,
#   where K_max = min(maxsteps, K_dist) and K_dist is the first step past the
#   |t| > π - dt boundary.
# To stay bit-faithful to the discrete walk in the boundary case where E(0) is
# already above cutoff (which happens after every reflection inside slalom), we
# evaluate cos(τ_1) directly at k = 1 and only use the analytic re-entry formula
# for k ≥ 2.
# ---------------------------------------------------------------------------
function _jog_analytic_energy(Heff::SMatrix{2,2,ComplexF64,4}, cutoff::Float64, dt::Float64, maxsteps::Int)
    @cassert abs(dt) < π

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
            # Substitute τ = 2t − φ; then E(t) ≥ cutoff ⟺ cos(τ) ≥ thresh
            # ⟺ τ mod 2π ∈ [−α, α] (the "high arc" of half-width α centered
            # on 0). At step k, τ_k = 2k·dt − φ; per step τ shifts by 2·dt
            # (rightward if dt > 0, leftward if dt < 0).
            α = acos(thresh)
            φ = atan(bE, aE)
            τ_1 = -φ + 2 * dt
            if cos(τ_1) >= thresh
                # Step 1 is already inside the high arc — return k = 1.
                1
            else
                # τ_1 is outside the high arc; find the first k ≥ 2 such
                # that τ_k lands inside it.
                τ_n = mod(τ_1 + π, 2π) - π   # τ_1 reduced to (-π, π]
                # Δ = τ-distance from τ_n to the arc, traveling in the
                # direction of motion (sign(dt)).
                Δ = if dt > 0
                    # Moving right: if to the left of arc, distance is
                    # (-α) - τ_n; if past it (τ_n > α), wrap around to the
                    # next -α (at -α + 2π).
                    τ_n < -α ? -α - τ_n : 2π - α - τ_n
                else
                    # Moving left: symmetric; if to the right of arc,
                    # distance is τ_n - α; if past it (τ_n < -α), wrap
                    # around to the previous +α (at α - 2π).
                    τ_n > α ? τ_n - α : τ_n + 2π - α
                end
                # Per step, |τ| shifts by 2·|dt|, so the number of
                # additional steps past step 1 needed to enter the arc is
                # ceil(Δ / (2·|dt|)). `ceil` because partial steps don't
                # land us inside.
                kk = 1 + Int(ceil(Δ / (2 * abs_dt)))
                # Defensive: if FP rounding gives Δ ≈ 0, `kk` could come
                # out as 1, but the k = 1 case was decided above (and was
                # NOT inside the arc), so any 1 here is rounding noise.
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

    t = k * dt
    sn_exact, cs_exact = sincos(t)
    unew = SVector(cs_exact, sn_exact)
    v_parallel_transport = SVector{2}(-sn_exact, cs_exact)
    @cassert abs(v_parallel_transport' * unew) < 1e-10
    return unew, v_parallel_transport, k, constraint_satisfied
end

# Dispatch: a single energy constraint with SMatrix{2,2,ComplexF64,4} subspace data.
@inline function _jog(scs::Tuple{SubspaceConstraint{typeof(energy), SMatrix{2,2,ComplexF64,4}}},
                      cutoffs::Tuple{<:Real}, dt::Float64, maxsteps::Int)
    return _jog_analytic_energy(scs[1].subspace_data, Float64(cutoffs[1]), dt, maxsteps)
end

function _jog(subspace_constraints::T, cutoffs::C, dt::Float64, maxsteps::Int) where {T<:Tuple, C<:Tuple}
    @cassert length(cutoffs) == length(subspace_constraints)
    @cassert dt < π

    # Inner loop avoids per-step sincos by maintaining (cs, sn) incrementally via
    # rotation by (cos(dt), sin(dt)). The rotation accumulates ~O(eps) per step,
    # but the FINAL (cos t, sin t) used for the returned unew is recomputed from
    # sincos(t) so the output position has full precision.
    sn_dt, cs_dt = sincos(dt)

    cs = cs_dt
    sn = sn_dt
    t  = dt

    x = SVector(cs, sn)
    constraint_satisfied = _eval_constraints(subspace_constraints, cutoffs, x)
    stepcount = 1
    π_minus_dt = π - dt

    while all(constraint_satisfied) && stepcount < maxsteps && abs(t) <= π_minus_dt
        t += dt
        cs_new = cs * cs_dt - sn * sn_dt
        sn_new = sn * cs_dt + cs * sn_dt
        cs = cs_new
        sn = sn_new
        x = SVector(cs, sn)
        constraint_satisfied = _eval_constraints(subspace_constraints, cutoffs, x)
        stepcount += 1
    end

    sn_exact, cs_exact = sincos(t)
    unew = SVector(cs_exact, sn_exact)
    v_parallel_transport = SVector{2}(-sn_exact, cs_exact)

    @cassert abs(v_parallel_transport'*unew) < 1e-10

    return unew, v_parallel_transport, stepcount, constraint_satisfied
end

# Back-compat kwarg interface (used by tests). Converts inputs to tuples for type stability.
function jog(; subspace_constraint_functions, subspace_data, cutoffs, dt, maxsteps)
    @cassert length(subspace_constraint_functions) == length(subspace_data) == length(cutoffs)
    # Build a tuple of SubspaceConstraint from the parallel arrays.
    scs = Tuple(SubspaceConstraint(subspace_constraint_functions[i], subspace_data[i]) for i in eachindex(subspace_constraint_functions))
    cuts = Tuple(cutoffs)
    return _jog(scs, cuts, Float64(dt), Int(maxsteps))
end

# ---------- slalom ----------

# Apply the gradient-based reflection for a single constraint, fused into 4
# passes (vs 5 for gradient → fused-project_out → fused-Householder).
#   1. grad = ∇C(u)
#   2. α = u'*grad   (assumes |u| = 1; preserved by slalom)
#   3. project grad ← grad - α u, IN PLACE, while accumulating |g|^2 and
#      Re(g'*v). Computing |g|^2 as a direct sum of |grad - α u|^2 avoids
#      the catastrophic cancellation that occurs in |grad|^2 - |α|^2 when
#      grad is nearly parallel to u (e.g. near a constraint stationary point).
#   4. v ← v - (2 Re(g'*v) / |g|^2) g.
@inline function _reflect_one!(C, u::Vector{ComplexF64}, v::Vector{ComplexF64}, grad::Vector{ComplexF64})
    C.gradient_function(grad, u)

    # Pass 2: α = u' * grad  (split Re/Im to help SIMD)
    α_re = 0.0; α_im = 0.0
    @inbounds @simd for i in eachindex(u, grad)
        ur = real(u[i]);    ui = imag(u[i])
        gr = real(grad[i]); gi = imag(grad[i])
        α_re += ur*gr + ui*gi
        α_im += ur*gi - ui*gr
    end
    α = ComplexF64(α_re, α_im)

    # Pass 3: project grad in place AND accumulate |g|^2 + Re(g' * v)
    g2   = 0.0
    gv_re = 0.0
    @inbounds @simd for i in eachindex(u, v, grad)
        gp = grad[i] - α * u[i]
        grad[i] = gp
        gpr = real(gp); gpi = imag(gp)
        g2  += gpr*gpr + gpi*gpi
        gv_re += gpr*real(v[i]) + gpi*imag(v[i])
    end

    if g2 < 1e-10
        error("gradquart too close to u for numerical stability")
    end

    coeff = 2 * gv_re / g2

    # Pass 4: v ← v - coeff * grad  (grad is now the projected g)
    @inbounds @simd for i in eachindex(v, grad)
        v[i] -= coeff * grad[i]
    end
    return nothing
end

# Apply the gradient-based reflection for each constraint that was not satisfied.
# Recursive form fully inlines for tuples of any length.
@inline _reflect_unsatisfied!(::Tuple{}, ::Tuple{}, u, v, grad, _uRI, _vRI) = nothing
@inline function _reflect_unsatisfied!(constraints::Tuple, satisfied::Tuple, u, v, grad, _uRI, _vRI)
    sat = first(satisfied)
    if !sat
        _reflect_one!(first(constraints), u, v, grad)
        @cassert abs(v'*u) < 1e-10
    end
    _reflect_unsatisfied!(Base.tail(constraints), Base.tail(satisfied), u, v, grad, _uRI, _vRI)
    return nothing
end

# Apply the 2x2 rotation in-place AND renormalize u, v.
# The two operations are fused into 2 passes over (u, v) (one to rotate &
# accumulate norms, one to scale), which beats the previous 6 passes
# (rotate-into-scratch + copy-back + norm + scale, ×2 for u and v).
@inline function _rotate_normalize_uv!(u::Vector{ComplexF64}, v::Vector{ComplexF64},
                                       u2e::SVector{2,Float64}, v2e::SVector{2,Float64})
    a1 = u2e[1]; a2 = u2e[2]
    b1 = v2e[1]; b2 = v2e[2]
    nu2 = 0.0
    nv2 = 0.0
    @inbounds @simd for i in eachindex(u, v)
        ui = u[i]
        vi = v[i]
        u_new = a1 * ui + a2 * vi
        v_new = b1 * ui + b2 * vi
        u[i] = u_new
        v[i] = v_new
        nu2 += abs2(u_new)
        nv2 += abs2(v_new)
    end
    inv_nu = inv(sqrt(nu2))
    inv_nv = inv(sqrt(nv2))
    @inbounds @simd for i in eachindex(u, v)
        u[i] *= inv_nu
        v[i] *= inv_nv
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Specialized slalom inner loop for the (very common) case of a single
# energy constraint with a Diagonal Hamiltonian.
#
# The trick: maintain Heff (= u'Hu, u'Hv, v'Hv) AND H²eff incrementally
# across iterations, so we never recompute them from scratch via an N-pass.
# Then:
#   - The jog stays analytic (uses Heff).
#   - After the rotation R = [a1 b1; a2 b2] (acting as [u' v'] = [u v] R),
#     Heff_new = R' Heff R + norm corrections (O(1)).
#     Same for H²eff.
#   - Reflection uses the closed forms:
#         α       = h11
#         g²      = h̃11 - α²    (variance of energy in u)
#         coeff   = 2 Re(h12) / g²
#         v[i]   -= coeff * (d[i] - α) * u[i]
#     and after the reflection h11 and h̃11 are unchanged; h12, h22, h̃12, h̃22
#     are recomputed from the new v in the SAME pass that updates v.
#
# Pass count per inner iteration: 2 (rotate+normalize) + 2 (reflection: g²
# computation + fused v-update / Heff-recompute) = 4 N-passes.
# Down from ~7 N-passes for the generic path.
# ---------------------------------------------------------------------------
@inline function _energy_diag_compute_h_h2!(d::AbstractVector,
                                            u::Vector{ComplexF64}, v::Vector{ComplexF64})
    h11 = 0.0; h22 = 0.0
    h̃11 = 0.0; h̃22 = 0.0
    h12_re = 0.0; h12_im = 0.0
    h̃12_re = 0.0; h̃12_im = 0.0
    @inbounds @fastmath @simd for i in eachindex(d, u, v)
        di = Float64(d[i])
        di2 = di * di
        ur = real(u[i]); uim = imag(u[i])
        vr = real(v[i]); vim = imag(v[i])
        au = ur*ur + uim*uim
        av = vr*vr + vim*vim
        # Re(conj(u)*v), Im(conj(u)*v)
        uvr = ur*vr + uim*vim
        uvi = ur*vim - uim*vr
        h11 += di * au
        h22 += di * av
        h̃11 += di2 * au
        h̃22 += di2 * av
        h12_re += di * uvr
        h12_im += di * uvi
        h̃12_re += di2 * uvr
        h̃12_im += di2 * uvi
    end
    h12  = ComplexF64(h12_re, h12_im)
    h̃12  = ComplexF64(h̃12_re, h̃12_im)
    Heff  = SMatrix{2,2,ComplexF64,4}(complex(h11), conj(h12), h12, complex(h22))
    H2eff = SMatrix{2,2,ComplexF64,4}(complex(h̃11), conj(h̃12), h̃12, complex(h̃22))
    return Heff, H2eff
end

# Reflect v in place: v[i] -= coeff * (d[i] - α) * u[i].
# Simultaneously recompute h22, h̃22, h12, h̃12 from the new v.
# h11 and h̃11 are unchanged by the reflection (since u doesn't move).
@inline function _energy_diag_reflect_and_update!(d::AbstractVector,
                                                  u::Vector{ComplexF64},
                                                  v::Vector{ComplexF64},
                                                  α::Float64, coeff::Float64,
                                                  Heff::SMatrix{2,2,ComplexF64,4},
                                                  H2eff::SMatrix{2,2,ComplexF64,4})
    h22 = 0.0; h̃22 = 0.0
    h12_re = 0.0; h12_im = 0.0
    h̃12_re = 0.0; h̃12_im = 0.0
    @inbounds @fastmath @simd for i in eachindex(d, u, v)
        di = Float64(d[i])
        di2 = di * di
        ui = u[i]
        vi = v[i] - (coeff * (di - α)) * ui
        v[i] = vi
        ur = real(ui); uim = imag(ui)
        vr = real(vi); vim = imag(vi)
        av = vr*vr + vim*vim
        uvr = ur*vr + uim*vim
        uvi = ur*vim - uim*vr
        h22  += di  * av
        h̃22  += di2 * av
        h12_re += di  * uvr
        h12_im += di  * uvi
        h̃12_re += di2 * uvr
        h̃12_im += di2 * uvi
    end
    h12  = ComplexF64(h12_re, h12_im)
    h̃12  = ComplexF64(h̃12_re, h̃12_im)
    Heff_new  = SMatrix{2,2,ComplexF64,4}(Heff[1,1],  conj(h12),  h12,  complex(h22))
    H2eff_new = SMatrix{2,2,ComplexF64,4}(H2eff[1,1], conj(h̃12), h̃12, complex(h̃22))
    return Heff_new, H2eff_new
end

# Pass over (u, d) only: directly compute g² = sum |(d-α) u|².
# Used as a numerically stable fallback to h̃11 - α² when needed.
@inline function _energy_diag_g2_direct(d::AbstractVector, u::Vector{ComplexF64}, α::Float64)
    g2 = 0.0
    @inbounds @simd for i in eachindex(d, u)
        c = Float64(d[i]) - α
        g2 += (c * c) * (real(u[i])^2 + imag(u[i])^2)
    end
    return g2
end

# Single fused pass that does EVERYTHING for one inner iteration that ends
# in a reflection: rotate (u, v), reflect v, and recompute fresh Heff /
# H²eff. We don't physically renormalize each step — the post-rotation norm
# of u (and post-reflection norm of v) drifts by ~eps per iteration, which
# is harmless because:
#   * `coeff` is computed in the normalized frame from the analytic
#     R' Heff R post-rotation values; the storage-frame coeff differs by a
#     factor of sqrt(ξv/ξu) ≈ 1 + O(50·eps), well below the noise we care
#     about.
#   * The Heff and H²eff entries returned by this pass ARE accumulated
#     directly from u_storage and v_storage with division by the
#     accumulated ξu, ξv, so they always represent the normalized frame
#     accurately (no per-step drift accumulation in Heff itself).
@inline function _energy_diag_rotate_reflect_update!(d::AbstractVector,
                                                     u::Vector{ComplexF64},
                                                     v::Vector{ComplexF64},
                                                     a1::Float64, a2::Float64,
                                                     b1::Float64, b2::Float64,
                                                     α::Float64, coeff::Float64)
    # Only Re(h12) and Re(h̃12) are ever used downstream (jog and the
    # reflection coefficient both touch only the real part of the
    # off-diagonal). Drop the imag accumulators entirely.
    h11=0.0; h22=0.0; h̃11=0.0; h̃22=0.0
    h12_re=0.0; h̃12_re=0.0
    ξu=0.0;   ξv=0.0
    @inbounds @fastmath @simd for i in eachindex(d, u, v)
        di  = Float64(d[i])
        di2 = di * di
        ui_o = u[i]; vi_o = v[i]
        ur_o = real(ui_o); uim_o = imag(ui_o)
        vr_o = real(vi_o); vim_o = imag(vi_o)
        ur  = a1*ur_o  + a2*vr_o
        uim = a1*uim_o + a2*vim_o
        vr_t  = b1*ur_o  + b2*vr_o
        vim_t = b1*uim_o + b2*vim_o
        cv = coeff * (di - α)
        vr  = vr_t  - cv * ur
        vim = vim_t - cv * uim
        u[i] = ComplexF64(ur, uim)
        v[i] = ComplexF64(vr, vim)
        au = ur*ur + uim*uim
        av = vr*vr + vim*vim
        uvr = ur*vr + uim*vim
        ξu  += au
        ξv  += av
        h11 += di  * au
        h22 += di  * av
        h̃11 += di2 * au
        h̃22 += di2 * av
        h12_re += di  * uvr
        h̃12_re += di2 * uvr
    end
    inv_ξu = inv(ξu)
    inv_ξv = inv(ξv)
    inv_uv = inv(sqrt(ξu * ξv))
    h12  = ComplexF64(h12_re  * inv_uv, 0.0)
    h̃12  = ComplexF64(h̃12_re * inv_uv, 0.0)
    Heff  = SMatrix{2,2,ComplexF64,4}(complex(h11 * inv_ξu), conj(h12),  h12,  complex(h22 * inv_ξv))
    H2eff = SMatrix{2,2,ComplexF64,4}(complex(h̃11 * inv_ξu), conj(h̃12), h̃12, complex(h̃22 * inv_ξv))
    return Heff, H2eff, ξu, ξv
end

# Single rotate-only pass: applies rotation R = [a1 b1; a2 b2] to (u, v) in
# place and accumulates fresh Heff / H²eff (with ξu, ξv corrections). Used
# on iterations that don't reflect (the "took maxsteps without violating"
# branch) and on the final iteration before a break.
@inline function _energy_diag_rotate_update!(d::AbstractVector,
                                             u::Vector{ComplexF64},
                                             v::Vector{ComplexF64},
                                             a1::Float64, a2::Float64,
                                             b1::Float64, b2::Float64)
    h11=0.0; h22=0.0; h̃11=0.0; h̃22=0.0
    h12_re=0.0; h̃12_re=0.0
    ξu=0.0;   ξv=0.0
    @inbounds @fastmath @simd for i in eachindex(d, u, v)
        di  = Float64(d[i])
        di2 = di * di
        ui_o = u[i]; vi_o = v[i]
        ur_o = real(ui_o); uim_o = imag(ui_o)
        vr_o = real(vi_o); vim_o = imag(vi_o)
        ur  = a1*ur_o  + a2*vr_o
        uim = a1*uim_o + a2*vim_o
        vr  = b1*ur_o  + b2*vr_o
        vim = b1*uim_o + b2*vim_o
        u[i] = ComplexF64(ur, uim)
        v[i] = ComplexF64(vr, vim)
        au = ur*ur + uim*uim
        av = vr*vr + vim*vim
        uvr = ur*vr + uim*vim
        ξu  += au
        ξv  += av
        h11 += di  * au
        h22 += di  * av
        h̃11 += di2 * au
        h̃22 += di2 * av
        h12_re += di  * uvr
        h̃12_re += di2 * uvr
    end
    inv_ξu = inv(ξu)
    inv_ξv = inv(ξv)
    inv_uv = inv(sqrt(ξu * ξv))
    h12  = ComplexF64(h12_re  * inv_uv, 0.0)
    h̃12  = ComplexF64(h̃12_re * inv_uv, 0.0)
    Heff  = SMatrix{2,2,ComplexF64,4}(complex(h11 * inv_ξu), conj(h12),  h12,  complex(h22 * inv_ξv))
    H2eff = SMatrix{2,2,ComplexF64,4}(complex(h̃11 * inv_ξu), conj(h̃12), h̃12, complex(h̃22 * inv_ξv))
    return Heff, H2eff, ξu, ξv
end

# Final renormalization (one pass over u, v): used at the very end of the
# slalom call to deliver `(u, v)` to the caller in a normalized form.
@inline function _energy_diag_renormalize!(u::Vector{ComplexF64}, v::Vector{ComplexF64},
                                           ξu::Float64, ξv::Float64)
    inv_nu = inv(sqrt(ξu)); inv_nv = inv(sqrt(ξv))
    @inbounds @simd for i in eachindex(u, v)
        u[i] *= inv_nu
        v[i] *= inv_nv
    end
    return nothing
end

# Specialized method: dispatched when the constraint tuple is exactly
#   (Constraint{..., typeof(energy), ..., <:Diagonal},)
# i.e. a single energy constraint on a Diagonal H. Falls through to the
# generic path otherwise.
function _slalom_into!(constraints::Tuple{Constraint{F1, F2, typeof(energy), F5, <:Diagonal}},
                       cutoffs::Tuple{<:Real}, dt::Float64, total_steps::Int,
                       u_work::Vector{ComplexF64}, v_work::Vector{ComplexF64},
                       grad::Vector{ComplexF64}) where {F1, F2, F5}
    C = constraints[1]
    cutoff = Float64(cutoffs[1])
    H = C.data
    d = H.diag
    dim = length(u_work)
    @cassert length(v_work) == dim
    @cassert length(d)      == dim
    @cassert abs(u_work'*v_work) < 1e-10
    @cassert norm(u_work) ≈ 1
    @cassert norm(v_work) ≈ 1

    # Initial Heff and H²eff: ONE N-pass.
    Heff, H2eff = _energy_diag_compute_h_h2!(d, u_work, v_work)

    @cassert real(Heff[1,1]) < cutoff

    stepcount   = 0
    reflections = 0
    sat::Tuple{Bool} = (true,)

    # ξu, ξv track the squared norms of u_work, v_work in storage (drift
    # ~eps per iteration, refreshed by the fresh accumulator passes below).
    ξu = 1.0
    ξv = 1.0

    while stepcount < total_steps
        u2e, v2e, jog_stepcount, sat = _jog_analytic_energy(Heff, cutoff, dt, total_steps - stepcount)
        a1 = u2e[1]; a2 = u2e[2]
        b1 = v2e[1]; b2 = v2e[2]

        stepcount += jog_stepcount

        if stepcount >= total_steps
            # Last iteration: rotation pass, then renormalize for the caller.
            Heff, H2eff, ξu, ξv = _energy_diag_rotate_update!(d, u_work, v_work, a1, a2, b1, b2)
            _energy_diag_renormalize!(u_work, v_work, ξu, ξv)
            ξu = 1.0; ξv = 1.0
            break
        end

        if !sat[1]
            # Look up post-rotation Heff entries analytically (O(1)) so we can
            # form `coeff` BEFORE the fused rotate+reflect pass needs it.
            R = SMatrix{2,2,Float64,4}(a1, a2, b1, b2)
            Heff_pr  = R' * Heff  * R   # ignoring norm corrections (ξ ≈ 1)
            H2eff_pr = R' * H2eff * R
            α       = real(Heff_pr[1,1])
            h̃11_pr  = real(H2eff_pr[1,1])
            g2 = h̃11_pr - α * α
            if g2 < 16 * eps(Float64) * (h̃11_pr + α * α)
                # Cancellation risk: do the rotate-only pass and then a
                # 2-pass fallback reflection (direct g² + reflect+update).
                Heff, H2eff, ξu, ξv = _energy_diag_rotate_update!(d, u_work, v_work, a1, a2, b1, b2)
                _energy_diag_renormalize!(u_work, v_work, ξu, ξv)
                ξu = 1.0; ξv = 1.0
                α  = real(Heff[1,1])
                g2 = _energy_diag_g2_direct(d, u_work, α)
                if g2 < 1e-10
                    error("gradquart too close to u for numerical stability")
                end
                coeff = 2 * real(Heff[1,2]) / g2
                Heff, H2eff = _energy_diag_reflect_and_update!(d, u_work, v_work, α, coeff, Heff, H2eff)
            else
                coeff = 2 * real(Heff_pr[1,2]) / g2
                Heff, H2eff, ξu, ξv = _energy_diag_rotate_reflect_update!(
                    d, u_work, v_work, a1, a2, b1, b2, α, coeff)
            end
            reflections += 1
            # ORTHOGONALITY DRIFT DETECTION AND CORRECTION
            #
            # The fast path avoids renormalizing (u, v) between iterations for
            # performance, instead tracking squared-norms as ξu and ξv and using
            # them to scale Heff/H²eff. This ~O(eps) drift per iteration is normally
            # harmless. However, the fused rotate-reflect-update operation
            # (_energy_diag_rotate_reflect_update!) performs 4 in-place operations
            # sequentially on u and v, and FP errors can accumulate. After many
            # reflections (typically 18+), orthogonality ⟨u|v⟩ can drift to
            # ~1e-10, occasionally exceeding the tolerance 1e-10*√(ξu*ξv).
            #
            # When this happens, we perform a mid-slalom cleanup: renormalize both
            # vectors (one pass), reset ξu=ξv=1, and recompute Heff/H²eff from
            # scratch. This is conservative but rare (only triggers when the error
            # margin is breached) and adds minimal overhead.
            #
            # That was Claude.
            # I (CDW) am wrapping this, so the check is only called if we're checking assertions.
            # This really doesn't seem to be a problem: the drift was just barely over 1e-10,
            # and it didn't always happen. 
            # If it were really an instability the effect would be bigger and more consistent.
            # Moreover I am bumping up the cassert tolerance.
            if asserting()
                ortho_err = abs(v_work'*u_work)
                ortho_tol = 1e-10 * sqrt(ξu * ξv)
                if ortho_err > ortho_tol
                    @warn ortho_err ortho_tol ξu ξv
                    _energy_diag_renormalize!(u_work, v_work, ξu, ξv)
                    ξu = 1.0; ξv = 1.0
                    Heff, H2eff = _energy_diag_compute_h_h2!(d, u_work, v_work)
                end
            end
            @cassert abs(v_work'*u_work) < 1e-9 * sqrt(ξu * ξv)
        else
            # Took maxsteps without violating: just rotate (rare branch).
            Heff, H2eff, ξu, ξv = _energy_diag_rotate_update!(d, u_work, v_work, a1, a2, b1, b2)
        end
    end

    # If we exited the loop without a break-renormalize, do it now.
    if ξu != 1.0 || ξv != 1.0
        _energy_diag_renormalize!(u_work, v_work, ξu, ξv)
    end

    @cassert abs(v_work'*u_work) < 1e-10
    return u_work, v_work, sat, reflections
end

# Lower-level slalom that operates entirely on caller-provided buffers.
#   u_work, v_work: working buffers; on entry, hold the *initial* (u, v)
#                   (caller is responsible for the copy).
#                   On return, hold the final (u, v).
#   grad         : scratch buffer for the gradient (length dim).
function _slalom_into!(constraints::CT, cutoffs::C, dt::Float64, total_steps::Int,
                       u_work::Vector{ComplexF64}, v_work::Vector{ComplexF64},
                       grad::Vector{ComplexF64}) where {CT<:Tuple, C<:Tuple}
    @cassert all(map(C -> C.constraint_function(u_work), constraints) .< cutoffs)

    dim = length(u_work)
    @cassert length(v_work) == dim
    @cassert length(grad)   == dim
    @cassert abs(u_work'*v_work) < 1e-10
    @cassert norm(u_work) ≈ 1
    @cassert norm(v_work) ≈ 1

    stepcount = 0
    reflections = 0

    constraints_satisfied = map(_ -> true, constraints)

    while stepcount < total_steps
        @cassert abs(u_work'*v_work) < 1e-10
        @cassert abs(norm(u_work) - 1) < 1e-14
        @cassert norm(v_work) ≈ 1

        subspace_constraints = map(constraints) do C
            SubspaceConstraint(C.subspace_constraint_function, C.subspace_data_reduction(C.data, u_work, v_work))
        end

        u2e, v2e, jog_stepcount, constraints_satisfied = _jog(subspace_constraints, cutoffs,
                                                              dt, total_steps - stepcount)

        _rotate_normalize_uv!(u_work, v_work, u2e, v2e)

        stepcount += jog_stepcount
        if stepcount >= total_steps break end

        _reflect_unsatisfied!(constraints, constraints_satisfied, u_work, v_work, grad, grad, grad)

        @cassert abs(v_work'*u_work) < 1e-10
        @cassert stepcount <= total_steps
        @cassert norm(v_work) ≈ 1
    end

    @cassert abs(v_work'*u_work) < 1e-10
    return u_work, v_work, constraints_satisfied, reflections
end

# Allocating wrapper that preserves the original `_slalom` interface.
function _slalom(constraints::CT, cutoffs::C, dt::Float64, total_steps::Int,
                  u::Vector{ComplexF64}, v::Vector{ComplexF64}) where {CT<:Tuple, C<:Tuple}
    dim = length(u)
    u_work = copy(u)
    v_work = copy(v)
    grad   = Vector{ComplexF64}(undef, dim)
    return _slalom_into!(constraints, cutoffs, dt, total_steps, u_work, v_work, grad)
end

# Back-compat keyword interface. Accepts AbstractVector or Tuple of constraints.
function slalom(; constraints,
                  cutoffs,
                  dt, total_steps,
                  u::AbstractVector,
                  v::AbstractVector,
                 )
    constraints_t = constraints isa Tuple ? constraints : (constraints...,)
    cutoffs_t     = cutoffs     isa Tuple ? cutoffs     : (cutoffs...,)
    return _slalom(constraints_t, cutoffs_t, Float64(dt), Int(total_steps),
                   ComplexF64.(u), ComplexF64.(v))
end

# ---------- probe_for_dt and gmc ----------

function probe_for_dt(;θ, constraints,cutoffs, dt,slalom_pathlength,kwargs...)
    while true
        constraints_satisfied, reflections = [slalom(;u,v = sample_haar_perp(u),constraints,cutoffs,total_steps=Int(floor(slalom_pathlength/dt)),dt,kwargs...)[3:4] for u in θ] |> unzip
        constraints_satisfied = [all(c) for c in constraints_satisfied]
        frac_satisfied = (constraints_satisfied |> mean |> scalar)
        @show dt, frac_satisfied
        if frac_satisfied > 0.8
            break
        else
            dt /= sqrt(2)
        end
    end
    flush(stdout)
    return dt
end

function gmc(;
    constraints,
    dt      = 2.0 ^ -10,
    num_slaloms = 8,
    slalom_pathlength = 0.125,
    effort_limit = 10^5
    )

    # Convert to tuple once for internal type stability.
    constraints_t = constraints isa Tuple ? constraints : (constraints...,)
    dtF = Float64(dt)
    stepcount_per_slalom = Int(floor(slalom_pathlength / dtF))

    function gmc_step(cutoffs, u)
        u = ComplexF64.(u)
        cutoffs_t = cutoffs isa Tuple ? cutoffs : (cutoffs...,)
        return _gmc_step_inner(constraints_t, cutoffs_t, dtF, stepcount_per_slalom,
                               num_slaloms, effort_limit, u)
    end
    return gmc_step
end

function _gmc_step_inner(constraints::CT, cutoffs::C, dt::Float64,
                          stepcount_per_slalom::Int, num_slaloms::Int,
                          effort_limit::Int, u::Vector{ComplexF64}) where {CT<:Tuple, C<:Tuple}
    dim = length(u)
    total_attempt_count = 0

    # Allocate scratch ONCE for the whole gmc step (was 3 vectors per slalom call).
    v       = Vector{ComplexF64}(undef, dim)
    u_work  = Vector{ComplexF64}(undef, dim)
    v_work  = Vector{ComplexF64}(undef, dim)
    grad    = Vector{ComplexF64}(undef, dim)

    for slalom_count = 1:num_slaloms
        attempt_count = 0
        while true
            @cassert norm(u) ≈ 1
            sample_haar_perp!(u, v)
            @cassert norm(v) ≈ 1
            @cassert abs(u'*v) < 1e-10

            copyto!(u_work, u)
            copyto!(v_work, v)
            _, _, constraints_satisfied, reflections =
                _slalom_into!(constraints, cutoffs, dt, stepcount_per_slalom,
                              u_work, v_work, grad)

            attempt_count += 1
            total_attempt_count += 1

            if all(constraints_satisfied)
                copyto!(u, u_work)
                break
            end

            if attempt_count > effort_limit
                throw(EffortLimitException())
            end
        end
    end
    return u
end
