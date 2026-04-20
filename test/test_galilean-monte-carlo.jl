@testitem "jog reversible" begin
    using LinearAlgebra
    using StaticArrays

    dim = 10

    H = GOE(dim)
    d, Ueig = eigen(H)

    CE = energy_constraint(H)
    CQ = quart_constraint(H)

    u = sample_haar(Float64,dim)
    v = sample_haar(Float64,dim)
    project_out!(u,v)
    v /= norm(v)

    # This ... makes sense in a twisty sort of way
    # but I'd do better to actually write out how subspace_data_reduction is morally a functor
    CES = SubspaceConstraint(CE.subspace_constraint_function, CE.subspace_data_reduction(CE.data,u,v))
    CQS = SubspaceConstraint(CQ.subspace_constraint_function, CQ.subspace_data_reduction(CQ.data,u,v))

    Eu = u'*H*u
    Qu = quart(H,u)

    @test abs( CES.subspace_constraint_function(CES.subspace_data,SVector(1,0)) - Eu ) < 1e-10
    @test abs( CQS.subspace_constraint_function(CQS.subspace_data,SVector(1,0)) - Qu ) < 1e-10

    constraints = [CES, CQS]

    unew_proj, vnew_proj, stepcount, constraint_satisfied = jog(
                                                                 subspace_constraint_functions = [c.subspace_constraint_function for c in constraints],
                                                                 subspace_data                 = [c.subspace_data                for c in constraints];
                                                                 cutoffs = [Inf,Inf], dt = 0.125, maxsteps = 10)

    # jog output is unit-norm and orthogonal on S1
    @test abs(norm(unew_proj) - 1) < 1e-10
    @test abs(norm(vnew_proj) - 1) < 1e-10
    @test abs(unew_proj' * vnew_proj) < 1e-10

    # with Inf cutoffs, should take all maxsteps
    @test stepcount == 10

    unew = u*unew_proj[1] + v * unew_proj[2]
    vnew = u*vnew_proj[1] + v * vnew_proj[2]

    CES = SubspaceConstraint(CE.subspace_constraint_function, CE.subspace_data_reduction(CE.data,unew,vnew))
    CQS = SubspaceConstraint(CQ.subspace_constraint_function, CQ.subspace_data_reduction(CQ.data,unew,vnew))
    uback_proj, vback_proj, stepcount, constraint_satisfied = jog(
                                                                 subspace_constraint_functions = [c.subspace_constraint_function for c in constraints],
                                                                 subspace_data                 = [c.subspace_data                for c in constraints];
                                                                 cutoffs = [Inf,Inf], dt = -0.125, maxsteps = 10)

    uback = unew*uback_proj[1] + vnew * uback_proj[2]
    vback = unew*vback_proj[1] + vnew * vback_proj[2]

    @test norm(uback - u) < 1e-10
    @test norm(vback - v) < 1e-10
end

@testitem "slalom reversible" begin
    using LinearAlgebra
    dim = 128
    H = GOE(dim)
    d, Ueig = eigen(H)

    constraints = [energy_constraint(H), quart_constraint(H)]
    cutoffs = [-0.7; 0.1]

    j = last_eigenindex_below(d, cutoffs[1]) - 10
    u = ComplexF64.(Ueig[:,j])

    nsteps = 128
    for dt = (2.0 .^ (0:-1:-20))
        v = sample_haar_perp(u)
        unew,vnew,constraints_satisfied, reflections = slalom(;constraints,cutoffs,dt,total_steps = nsteps,u,v)

        # We report whether the constraints are satisfied.
        # Is that report accurate?
        @test all(constraints_satisfied .== ([C.constraint_function(unew) for C in constraints] .< cutoffs))

        if all(constraints_satisfied)
            # output invariants
            @test abs(norm(unew) - 1) < 1e-10
            @test abs(unew' * vnew) < 1e-10

            # all constraints satisfied
            for (C, cutoff) in zip(constraints, cutoffs)
                @test C.constraint_function(unew) < cutoff
            end

            # reversibility: inner product should be ≈ 1 (phase-invariant)
            uback,vback,cs_back, refl_back = slalom(;constraints,cutoffs,dt=dt,total_steps = nsteps,u=unew,v=-vnew)
            if all(cs_back)
                @test abs(abs(uback'*u) - 1) < 1e-6
            end
        end

        flush(stdout)
    end

end

@testitem "slalom copies inputs" begin
    using LinearAlgebra
    dim = 32
    H = GOE(dim)
    d, Ueig = eigen(H)

    constraints = [energy_constraint(H)]
    cutoffs = [-0.5]

    j = last_eigenindex_below(d, cutoffs[1]) - 5
    u = ComplexF64.(Ueig[:, j])
    v = sample_haar_perp(u)

    u_before = copy(u)
    v_before = copy(v)

    slalom(; constraints, cutoffs, dt=2.0^-10, total_steps=64, u, v)

    @test u == u_before
    @test v == v_before
end

@testitem "gmc -- output validity" begin
    using LinearAlgebra
    dim = 128
    H = GOE(dim)
    d, Ueig = eigen(H)

    constraints = [energy_constraint(H), quart_constraint(H)]
    cutoffs = [-0.7, 0.1]

    j = last_eigenindex_below(d, cutoffs[1]) - 10
    u_in = ComplexF64.(Ueig[:,j])

    u_out = gmc(;constraints,dt=2.0 ^ -20,num_slaloms=2)(cutoffs, u_in)

    # normalized
    @test abs(norm(u_out) - 1) < 1e-10

    # all constraints satisfied
    for (C, cutoff) in zip(constraints, cutoffs)
        @test C.constraint_function(u_out) < cutoff
    end

    # walker actually moved
    @test norm(u_out - u_in) > 1e-5
end

@testitem "gmc -- EffortLimitException" begin
    using LinearAlgebra
    dim = 16
    H = GOE(dim)
    d, Ueig = eigen(H)

    constraints = [energy_constraint(H)]

    # Start at the ground state with a cutoff just above its energy.
    # The input satisfies the cutoff (so the slalom precondition holds),
    # but any motion increases energy past the cutoff, so gmc should hit
    # the effort_limit and throw.
    u = ComplexF64.(Ueig[:, 1])
    cutoff = d[1] + 1e-12

    @test_throws QuantumNestedSampling.EffortLimitException gmc(;constraints, dt=2.0^-10, num_slaloms=1, effort_limit=1)([cutoff], u)
end

@testitem "_rotate_normalize_uv! invariants" begin
    using LinearAlgebra
    using StaticArrays
    using Random
    Random.seed!(7)

    import QuantumNestedSampling: _rotate_normalize_uv!

    dim = 64

    # Naive reference: do the rotation into scratch, then normalize each
    # column. Bit-for-bit-equivalent to what _rotate_normalize_uv! computes
    # in exact arithmetic; same FP-precision target.
    function reference(u, v, u2e, v2e)
        a1 = u2e[1]; a2 = u2e[2]
        b1 = v2e[1]; b2 = v2e[2]
        u_new = a1 .* u .+ a2 .* v
        v_new = b1 .* u .+ b2 .* v
        u_new ./= norm(u_new)
        v_new ./= norm(v_new)
        return u_new, v_new
    end

    for trial = 1:5
        # A representative orthonormal (u, v) on the complex sphere.
        u_in = ComplexF64.(sample_haar(dim))
        v_in = sample_haar_perp(u_in)
        @assert abs(norm(u_in) - 1) < 1e-10
        @assert abs(norm(v_in) - 1) < 1e-10
        @assert abs(u_in' * v_in) < 1e-10

        # 1. Output norms = 1, regardless of how the inputs were scaled.
        let
            u = randn() .* copy(u_in)   # rescale inputs arbitrarily
            v = randn() .* copy(v_in)
            θ = 0.7
            u2e = SVector(cos(θ), sin(θ))
            v2e = SVector(-sin(θ), cos(θ))
            _rotate_normalize_uv!(u, v, u2e, v2e)
            @test abs(norm(u) - 1) < 1e-12
            @test abs(norm(v) - 1) < 1e-12
        end

        # 2. Equivalence with the naive (unfused) rotate-then-normalize
        #    reference, on a representative non-trivial rotation.
        let
            θ = 0.31
            u2e = SVector(cos(θ), sin(θ))
            v2e = SVector(-sin(θ), cos(θ))
            u_ref, v_ref = reference(u_in, v_in, u2e, v2e)

            u = copy(u_in); v = copy(v_in)
            _rotate_normalize_uv!(u, v, u2e, v2e)
            @test norm(u - u_ref) < 1e-12
            @test norm(v - v_ref) < 1e-12
        end

        # 3. Subspace preservation: u_new, v_new lie in span(u_in, v_in).
        #    Test by projecting onto a vector w that's orthogonal to that
        #    span: w'·u_new and w'·v_new must be ≈ 0.
        let
            w = sample_haar(dim)
            w .-= u_in .* (u_in' * w)
            w .-= v_in .* (v_in' * w)
            w ./= norm(w)
            @assert abs(u_in' * w) < 1e-10
            @assert abs(v_in' * w) < 1e-10

            # Use a non-orthogonal R to make sure we're not relying on it.
            u2e = SVector(0.6, 0.8)
            v2e = SVector(0.3, 0.4)
            u = copy(u_in); v = copy(v_in)
            _rotate_normalize_uv!(u, v, u2e, v2e)
            @test abs(w' * u) < 1e-12
            @test abs(w' * v) < 1e-12
        end

        # 4. Orthonormality preserved under an orthogonal R.
        let
            θ = 0.91
            u2e = SVector(cos(θ), sin(θ))
            v2e = SVector(-sin(θ), cos(θ))
            u = copy(u_in); v = copy(v_in)
            _rotate_normalize_uv!(u, v, u2e, v2e)
            @test abs(norm(u) - 1) < 1e-12
            @test abs(norm(v) - 1) < 1e-12
            @test abs(u' * v) < 1e-12
        end

        # 5. Inverse-rotation roundtrip: applying R and then R⁻¹ recovers
        #    the original (u, v) up to FP noise.
        let
            θ = 0.42
            u2e_fwd = SVector(cos(θ),  sin(θ))
            v2e_fwd = SVector(-sin(θ), cos(θ))
            u2e_inv = SVector(cos(θ), -sin(θ))   # R⁻¹ = Rᵀ for orthogonal R
            v2e_inv = SVector(sin(θ),  cos(θ))

            u = copy(u_in); v = copy(v_in)
            _rotate_normalize_uv!(u, v, u2e_fwd, v2e_fwd)
            _rotate_normalize_uv!(u, v, u2e_inv, v2e_inv)
            @test norm(u - u_in) < 1e-12
            @test norm(v - v_in) < 1e-12
        end
    end
end

@testitem "_reflect_one! invariants" begin
    using LinearAlgebra
    using Random
    Random.seed!(42)

    import QuantumNestedSampling: _reflect_one!, project_out!,
                                  cx_gradient_householder_reflection!

    dim = 64
    H = GOE(dim)
    C = energy_constraint(H)

    # Reference reflection: gradient → project_out (g = (I - uu*) ∇C) →
    # Householder reflect v through hyperplane orthogonal to g.
    function reference_reflect(C, u, v)
        g = Vector{ComplexF64}(undef, length(u))
        C.gradient_function(g, u)
        project_out!(u, g)
        v_out = copy(v)
        scratch = zeros(Float64, 2 * length(u))
        cx_gradient_householder_reflection!(g, v_out, scratch, scratch)
        return v_out
    end

    # The projected gradient g; the reflection should flip v's component
    # along g and preserve everything orthogonal to it.
    function projected_grad(C, u)
        g = Vector{ComplexF64}(undef, length(u))
        C.gradient_function(g, u)
        project_out!(u, g)
        return g
    end

    for trial = 1:5
        u = ComplexF64.(sample_haar(dim))
        v = sample_haar_perp(u)
        @assert abs(u' * v) < 1e-10
        @assert abs(norm(u) - 1) < 1e-10
        @assert abs(norm(v) - 1) < 1e-10

        # 1. Reflection property: amplitude of v along the projected
        #    gradient direction g flips sign; perpendicular components
        #    are unchanged. We check both halves explicitly.
        let
            g = projected_grad(C, u)
            v_out = copy(v)
            scratch = Vector{ComplexF64}(undef, dim)
            _reflect_one!(C, u, v_out, scratch)

            # Component-along-g amplitude is Re(g'·v) / |g|².
            g2 = real(g' * g)
            amp_in  = real(g' * v)     / g2
            amp_out = real(g' * v_out) / g2
            @test isapprox(amp_out, -amp_in; atol=1e-12, rtol=1e-12)

            # Perpendicular component preserved: (v - amp·g) should equal
            # (v_out - amp_out·g) up to FP noise.
            v_perp_in  = v     .- amp_in  .* g
            v_perp_out = v_out .- amp_out .* g
            @test norm(v_perp_in - v_perp_out) < 1e-10
        end

        # 2. Norm preservation (Householder is an isometry).
        let
            v_out = copy(v)
            scratch = Vector{ComplexF64}(undef, dim)
            _reflect_one!(C, u, v_out, scratch)
            @test abs(norm(v_out) - norm(v)) < 1e-12
        end

        # 3. Orthogonality preservation: u'·v stays ≈ 0 (the projected
        #    gradient g satisfies g ⊥ u by construction, so reflecting
        #    through the hyperplane ⟂ g preserves u'·v).
        let
            v_out = copy(v)
            scratch = Vector{ComplexF64}(undef, dim)
            _reflect_one!(C, u, v_out, scratch)
            @test abs(u' * v_out) < 1e-10
        end

        # 4. Involution: reflecting twice recovers the original v.
        let
            v_out = copy(v)
            scratch = Vector{ComplexF64}(undef, dim)
            _reflect_one!(C, u, v_out, scratch)
            _reflect_one!(C, u, v_out, scratch)
            @test norm(v_out - v) < 1e-10
        end

        # 5. Bit-for-bit-ish agreement with the reference implementation
        #    (gradient + project_out! + cx_gradient_householder_reflection!).
        let
            v_out = copy(v)
            scratch = Vector{ComplexF64}(undef, dim)
            _reflect_one!(C, u, v_out, scratch)
            v_ref = reference_reflect(C, u, v)
            @test norm(v_out - v_ref) < 1e-10
        end
    end
end

# ---------------------------------------------------------------------------
# Tests for the fused / specialized helpers in galilean-monte-carlo.jl.
#
# Each @testitem below is a unit test for one function:
#   _jog (discrete)                     — the per-step sincos walker
#   _jog_analytic_energy                — closed-form 2D walker
#   _energy_diag_compute_h_h2!          — initial Heff, H²eff
#   _energy_diag_g2_direct              — direct g² sum
#   _energy_diag_reflect_and_update!    — 2-pass fallback reflection
#   _energy_diag_rotate_reflect_update! — fused rotate+reflect+Heff (hot path)
#   _energy_diag_rotate_update!         — rotate-only variant + Heff
#   _energy_diag_renormalize!           — final unit-norm scaling
# ---------------------------------------------------------------------------

@testitem "_jog (discrete) walker" begin
    using LinearAlgebra
    using StaticArrays

    import QuantumNestedSampling: _jog, SubspaceConstraint, energy

    # Use TWO subspace constraints so dispatch lands on the discrete path
    # (the analytic path matches a 1-tuple of energy + SMatrix only).
    H1 = SMatrix{2,2,ComplexF64,4}(1.5, 0.3+0.2im, 0.3-0.2im, -0.5)
    H2 = SMatrix{2,2,ComplexF64,4}(0.4, -0.1im,    0.1im,      0.9)
    sc1 = SubspaceConstraint(energy, H1)
    sc2 = SubspaceConstraint(energy, H2)
    cutoffs = (1.2, 0.7)
    dt = 0.05
    maxsteps = 100

    unew, v_pt, k, sat = _jog((sc1, sc2), cutoffs, dt, maxsteps)

    # 1. unew = (cos(k·dt), sin(k·dt));  v_pt = (-sin(k·dt), cos(k·dt));
    #    they are orthonormal on the unit circle. Tolerance is a bit loose
    #    because the discrete walker accumulates t via repeated += dt
    #    rather than from sincos(k·dt) directly.
    sn_exact, cs_exact = sincos(k * dt)
    @test isapprox(unew[1], cs_exact;  atol=1e-10)
    @test isapprox(unew[2], sn_exact;  atol=1e-10)
    @test isapprox(v_pt[1], -sn_exact; atol=1e-10)
    @test isapprox(v_pt[2], cs_exact;  atol=1e-10)
    @test abs(unew' * v_pt) < 1e-12
    @test abs(unew' * unew - 1) < 1e-10
    @test abs(v_pt' * v_pt - 1) < 1e-10

    # 2. The returned `sat` matches the constraints evaluated at the
    #    returned position.
    x_at_k = SVector(cs_exact, sn_exact)
    sat_recomputed = (energy(H1, x_at_k) < cutoffs[1],
                      energy(H2, x_at_k) < cutoffs[2])
    @test sat == sat_recomputed

    # 3. ALL strictly earlier steps satisfied both constraints (otherwise
    #    the walker would have stopped sooner).
    for kk in 1:(k-1)
        sn, cs = sincos(kk * dt)
        x = SVector(cs, sn)
        @test energy(H1, x) < cutoffs[1]
        @test energy(H2, x) < cutoffs[2]
    end

    # 4. The "constraint hit" branch: stepcount < maxsteps AND we're still
    #    well inside the wrap boundary AND `sat` has at least one false.
    #    (Pick parameters that force this: cutoffs above are tuned to bite.)
    @test (k < maxsteps && abs(k*dt) <= π - dt) ⊻ all(sat) ||
          k == maxsteps   # accept also the "we hit the budget" branch
    if !all(sat)
        @test k < maxsteps          # didn't run out of budget
        @test abs(k*dt) <= π        # didn't wrap (we'd never start past π)
    end

    # 5. The "max budget" branch: with cutoffs = +Inf no constraint can
    #    bite, so we should walk exactly maxsteps (assuming maxsteps ≤
    #    K_dist for our small dt).
    let
        unew2, v_pt2, k2, sat2 = _jog((sc1, sc2), (Inf, Inf), dt, 50)
        @test k2 == 50
        @test all(sat2)
        sn, cs = sincos(50 * dt)
        @test isapprox(unew2[1], cs; atol=1e-10)
        @test isapprox(unew2[2], sn; atol=1e-10)
    end

    # 6. The "wrap" branch: with cutoffs = +Inf and a huge maxsteps, the
    #    walker should stop just before |t| exceeds π−dt.
    let
        big = 100_000
        unew3, v_pt3, k3, sat3 = _jog((sc1, sc2), (Inf, Inf), dt, big)
        @test k3 < big
        @test all(sat3)
        # We stopped because |t| > π−dt would have been reached on the
        # next step; the current k3 is therefore the last step inside
        # the wrap region.
        @test abs(k3*dt) <= π   # always true; sanity
        @test abs((k3+1)*dt) > π - dt
    end
end

@testitem "_jog_analytic_energy matches discrete _jog" begin
    using LinearAlgebra
    using StaticArrays

    import QuantumNestedSampling: _jog, _jog_analytic_energy,
                                  SubspaceConstraint, energy

    # Build a representative Heff and run both paths via the SAME (Heff,
    # cutoff, dt, maxsteps) tuple. The discrete one needs to be reached
    # via `invoke` because the dispatch would otherwise pick the analytic
    # method we're trying to compare against.
    function discrete(Heff, cutoff, dt, maxsteps)
        scs = (SubspaceConstraint(energy, Heff),)
        cuts = (cutoff,)
        return invoke(_jog, Tuple{Tuple, Tuple, Float64, Int}, scs, cuts, dt, maxsteps)
    end

    function check_match(Heff, cutoff, dt, maxsteps; atol=1e-9)
        u_a, v_a, k_a, sat_a = _jog_analytic_energy(Heff, Float64(cutoff), dt, maxsteps)
        u_d, v_d, k_d, sat_d = discrete(Heff, cutoff, dt, maxsteps)
        @test k_a == k_d
        @test sat_a == sat_d
        @test isapprox(u_a[1], u_d[1]; atol=atol)
        @test isapprox(u_a[2], u_d[2]; atol=atol)
        @test isapprox(v_a[1], v_d[1]; atol=atol)
        @test isapprox(v_a[2], v_d[2]; atol=atol)
    end

    dt = 0.05
    maxsteps = 200

    # General case (R > 0, mid-range thresh) — exercises the "first
    # re-entry into the high arc" fiddly branch.
    let
        Heff = SMatrix{2,2,ComplexF64,4}(1.5, 0.3+0.2im, 0.3-0.2im, -0.5)
        check_match(Heff, 0.8, dt, maxsteps)
        check_match(Heff, 0.8, -dt, maxsteps)   # negative dt
    end

    # R == 0 (degenerate) branch: h11 == h22 AND Re(h12) == 0.
    let
        Heff = SMatrix{2,2,ComplexF64,4}(0.7, 0.5im, -0.5im, 0.7)
        # cE = 0.7. Try cutoff above and below.
        check_match(Heff, 1.0, dt, maxsteps)   # cE < cutoff: never violates
        check_match(Heff, 0.5, dt, maxsteps)   # cE >= cutoff: violates at k=1
    end

    # thresh >= 1 branch: cutoff > max E. With H above, max E = cE + R.
    let
        Heff = SMatrix{2,2,ComplexF64,4}(1.5, 0.3+0.2im, 0.3-0.2im, -0.5)
        check_match(Heff, 100.0, dt, maxsteps)   # walk to budget
    end

    # thresh <= -1 branch: cutoff < min E. Always violates from k=1.
    let
        Heff = SMatrix{2,2,ComplexF64,4}(1.5, 0.3+0.2im, 0.3-0.2im, -0.5)
        check_match(Heff, -100.0, dt, maxsteps)
    end

    # cos(τ_1) ≥ thresh branch (step 1 is already inside the high arc).
    # E(0) = h11 = 1.5; if cutoff = 1.4 then E(0) > cutoff and step 1
    # likely also above cutoff (continuous in t).
    let
        Heff = SMatrix{2,2,ComplexF64,4}(1.5, 0.3+0.2im, 0.3-0.2im, -0.5)
        check_match(Heff, 1.4, dt, maxsteps)
    end

    # Maxsteps-bounded branch: very small maxsteps with no early hit.
    let
        Heff = SMatrix{2,2,ComplexF64,4}(0.0, 0.05im, -0.05im, 0.0)
        check_match(Heff, 0.5, dt, 5)
    end
end

@testitem "_energy_diag_compute_h_h2! correctness" begin
    using LinearAlgebra
    using StaticArrays
    using Random
    Random.seed!(11)

    import QuantumNestedSampling: _energy_diag_compute_h_h2!

    for trial = 1:5
        dim = 64
        d = randn(dim)
        H = Diagonal(d)
        u = ComplexF64.(sample_haar(dim))
        v = sample_haar_perp(u)

        Heff, H2eff = _energy_diag_compute_h_h2!(d, u, v)

        # Reference: explicit u'·H·u, u'·H·v, etc.
        Hu = H * u; Hv = H * v
        H2u = H * Hu; H2v = H * Hv

        @test isapprox(real(Heff[1,1]),  real(u' * Hu);    atol=1e-12)
        @test isapprox(real(Heff[2,2]),  real(v' * Hv);    atol=1e-12)
        @test isapprox(Heff[1,2],        u' * Hv;          atol=1e-12)
        @test isapprox(Heff[2,1],        conj(Heff[1,2]);  atol=1e-14)

        @test isapprox(real(H2eff[1,1]), real(u' * H2u);   atol=1e-12)
        @test isapprox(real(H2eff[2,2]), real(v' * H2v);   atol=1e-12)
        @test isapprox(H2eff[1,2],       u' * H2v;         atol=1e-12)
        @test isapprox(H2eff[2,1],       conj(H2eff[1,2]); atol=1e-14)
    end
end

@testitem "_energy_diag_g2_direct correctness" begin
    using LinearAlgebra
    using Random
    Random.seed!(13)

    import QuantumNestedSampling: _energy_diag_g2_direct

    for trial = 1:5
        dim = 64
        d = randn(dim)
        u = ComplexF64.(sample_haar(dim))
        α = randn()

        g2 = _energy_diag_g2_direct(d, u, α)

        # Reference: literal definition.
        g2_ref = sum(((d[i] - α)^2) * (real(u[i])^2 + imag(u[i])^2)
                     for i in eachindex(d, u))

        @test isapprox(g2, g2_ref; atol=1e-12, rtol=1e-12)

        # Cross-check against ‖(H - α I) u‖² (the same quantity in
        # matrix language).
        Hmα = Diagonal(d) - α*I
        g2_ref2 = real((Hmα * u)' * (Hmα * u))
        @test isapprox(g2, g2_ref2; atol=1e-10, rtol=1e-10)
    end
end

@testitem "_energy_diag_reflect_and_update! correctness" begin
    using LinearAlgebra
    using StaticArrays
    using Random
    Random.seed!(17)

    import QuantumNestedSampling: _energy_diag_reflect_and_update!,
                                  _energy_diag_compute_h_h2!,
                                  _energy_diag_g2_direct,
                                  _reflect_one!

    for trial = 1:5
        dim = 64
        d = randn(dim)
        H = Diagonal(d)
        C = energy_constraint(H)
        u_in = ComplexF64.(sample_haar(dim))
        v_in = sample_haar_perp(u_in)

        Heff, H2eff = _energy_diag_compute_h_h2!(d, u_in, v_in)
        α = real(Heff[1,1])
        g2 = _energy_diag_g2_direct(d, u_in, α)
        coeff = 2 * real(Heff[1,2]) / g2

        # Run the function under test:
        u = copy(u_in); v = copy(v_in)
        Heff_out, H2eff_out =
            _energy_diag_reflect_and_update!(d, u, v, α, coeff, Heff, H2eff)

        # Reference: do the reflection via _reflect_one!, then recompute
        # Heff/H²eff freshly.
        u_ref = copy(u_in); v_ref = copy(v_in)
        scratch = Vector{ComplexF64}(undef, dim)
        _reflect_one!(C, u_ref, v_ref, scratch)
        Heff_ref, H2eff_ref = _energy_diag_compute_h_h2!(d, u_ref, v_ref)

        # u doesn't move; v matches reference reflection.
        @test u == u_in
        @test norm(v - v_ref) < 1e-10

        # Heff/H²eff entries match a fresh recompute.
        # (h11, h̃11 carried through unchanged from input — check that
        #  the function preserves them.)
        @test Heff_out[1,1]   == Heff[1,1]
        @test H2eff_out[1,1]  == H2eff[1,1]
        @test isapprox(Heff_out[2,2],  Heff_ref[2,2];  atol=1e-10)
        @test isapprox(real(Heff_out[1,2]),  real(Heff_ref[1,2]);  atol=1e-10)
        @test isapprox(H2eff_out[2,2], H2eff_ref[2,2]; atol=1e-10)
        @test isapprox(real(H2eff_out[1,2]), real(H2eff_ref[1,2]); atol=1e-10)
    end
end

@testitem "_energy_diag_rotate_reflect_update! correctness" begin
    using LinearAlgebra
    using StaticArrays
    using Random
    Random.seed!(19)

    import QuantumNestedSampling: _energy_diag_rotate_reflect_update!,
                                  _energy_diag_compute_h_h2!,
                                  _rotate_normalize_uv!,
                                  _reflect_one!

    for trial = 1:5
        dim = 64
        d = randn(dim)
        H = Diagonal(d)
        C = energy_constraint(H)
        u_in = ComplexF64.(sample_haar(dim))
        v_in = sample_haar_perp(u_in)

        Heff, H2eff = _energy_diag_compute_h_h2!(d, u_in, v_in)

        # Pick an orthogonal R so post-rotation norms are 1 to FP
        # precision (matches the "fused vs reference" comparison cleanly).
        θ = 0.37
        a1, a2 = cos(θ), sin(θ)
        b1, b2 = -sin(θ), cos(θ)
        u2e = SVector(a1, a2)
        v2e = SVector(b1, b2)

        # Compute (α, coeff) from analytic post-rotation Heff/H²eff,
        # exactly as the slalom main loop does.
        R = SMatrix{2,2,Float64,4}(a1, a2, b1, b2)
        Heff_pr  = R' * Heff  * R
        H2eff_pr = R' * H2eff * R
        α  = real(Heff_pr[1,1])
        h̃11_pr = real(H2eff_pr[1,1])
        g2 = h̃11_pr - α*α
        coeff = 2 * real(Heff_pr[1,2]) / g2

        # Run the function under test:
        u = copy(u_in); v = copy(v_in)
        Heff_out, H2eff_out, ξu, ξv =
            _energy_diag_rotate_reflect_update!(d, u, v, a1, a2, b1, b2, α, coeff)

        # Reference: rotate-then-normalize, then reflect via _reflect_one!,
        # then freshly recompute Heff/H²eff.
        u_ref = copy(u_in); v_ref = copy(v_in)
        _rotate_normalize_uv!(u_ref, v_ref, u2e, v2e)
        scratch = Vector{ComplexF64}(undef, dim)
        _reflect_one!(C, u_ref, v_ref, scratch)
        Heff_ref, H2eff_ref = _energy_diag_compute_h_h2!(d, u_ref, v_ref)

        # 1. ξu, ξv are the squared norms of the storage-frame u, v that
        #    the function writes back. For an orthogonal R on orthonormal
        #    input they should be ≈ 1.
        @test isapprox(ξu, sum(abs2, u); atol=1e-12)
        @test isapprox(ξv, sum(abs2, v); atol=1e-12)
        @test abs(ξu - 1) < 1e-10
        @test abs(ξv - 1) < 1e-10

        # 2. Storage u, v match the (already-normalized) reference up to
        #    storage drift (ξ ≈ 1).
        @test norm(u .- u_ref) < 1e-10
        @test norm(v .- v_ref) < 1e-10

        # 3. Returned Heff / H²eff match a fresh recompute on the
        #    reference (u, v).
        @test isapprox(real(Heff_out[1,1]),  real(Heff_ref[1,1]);  atol=1e-10)
        @test isapprox(real(Heff_out[2,2]),  real(Heff_ref[2,2]);  atol=1e-10)
        @test isapprox(real(Heff_out[1,2]),  real(Heff_ref[1,2]);  atol=1e-10)
        @test isapprox(real(H2eff_out[1,1]), real(H2eff_ref[1,1]); atol=1e-10)
        @test isapprox(real(H2eff_out[2,2]), real(H2eff_ref[2,2]); atol=1e-10)
        @test isapprox(real(H2eff_out[1,2]), real(H2eff_ref[1,2]); atol=1e-10)
    end
end

@testitem "_energy_diag_rotate_update! correctness" begin
    using LinearAlgebra
    using StaticArrays
    using Random
    Random.seed!(23)

    import QuantumNestedSampling: _energy_diag_rotate_update!,
                                  _energy_diag_compute_h_h2!,
                                  _rotate_normalize_uv!

    for trial = 1:5
        dim = 64
        d = randn(dim)
        u_in = ComplexF64.(sample_haar(dim))
        v_in = sample_haar_perp(u_in)

        θ = 0.61
        a1, a2 = cos(θ), sin(θ)
        b1, b2 = -sin(θ), cos(θ)
        u2e = SVector(a1, a2)
        v2e = SVector(b1, b2)

        # Run the function under test:
        u = copy(u_in); v = copy(v_in)
        Heff_out, H2eff_out, ξu, ξv =
            _energy_diag_rotate_update!(d, u, v, a1, a2, b1, b2)

        # Reference: rotate-then-normalize, then freshly compute Heff/H²eff.
        u_ref = copy(u_in); v_ref = copy(v_in)
        _rotate_normalize_uv!(u_ref, v_ref, u2e, v2e)
        Heff_ref, H2eff_ref = _energy_diag_compute_h_h2!(d, u_ref, v_ref)

        # ξu, ξv are the squared norms of the storage-frame outputs.
        @test isapprox(ξu, sum(abs2, u); atol=1e-12)
        @test isapprox(ξv, sum(abs2, v); atol=1e-12)
        @test abs(ξu - 1) < 1e-10
        @test abs(ξv - 1) < 1e-10

        # Storage u, v match the normalized reference (storage frame ≈ 1).
        @test norm(u .- u_ref) < 1e-10
        @test norm(v .- v_ref) < 1e-10

        # Heff/H²eff match the reference recompute.
        @test isapprox(real(Heff_out[1,1]),  real(Heff_ref[1,1]);  atol=1e-10)
        @test isapprox(real(Heff_out[2,2]),  real(Heff_ref[2,2]);  atol=1e-10)
        @test isapprox(real(Heff_out[1,2]),  real(Heff_ref[1,2]);  atol=1e-10)
        @test isapprox(real(H2eff_out[1,1]), real(H2eff_ref[1,1]); atol=1e-10)
        @test isapprox(real(H2eff_out[2,2]), real(H2eff_ref[2,2]); atol=1e-10)
        @test isapprox(real(H2eff_out[1,2]), real(H2eff_ref[1,2]); atol=1e-10)
    end
end

@testitem "_energy_diag_renormalize! correctness" begin
    using LinearAlgebra
    using Random
    Random.seed!(29)

    import QuantumNestedSampling: _energy_diag_renormalize!

    for trial = 1:5
        dim = 64
        # Pick storage (u, v) with arbitrary norms; supply ξu = |u|², ξv = |v|².
        u = randn(ComplexF64, dim) .* (1 + 0.01*randn())
        v = randn(ComplexF64, dim) .* (1 + 0.01*randn())
        ξu = sum(abs2, u)
        ξv = sum(abs2, v)

        u_dir = u ./ sqrt(ξu)   # expected output directions
        v_dir = v ./ sqrt(ξv)

        _energy_diag_renormalize!(u, v, ξu, ξv)

        @test abs(norm(u) - 1) < 1e-12
        @test abs(norm(v) - 1) < 1e-12
        @test norm(u - u_dir) < 1e-12
        @test norm(v - v_dir) < 1e-12
    end
end
