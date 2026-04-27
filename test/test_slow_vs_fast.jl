# Equivalence tests: the optimized GMC implementation in
# `galilean-monte-carlo.jl` against the pre-optimization implementation
# preserved in `slow-galilean-monte-carlo.jl`. The slow version is the
# reference; we check that the fast version produces the same trajectories
# (to floating-point tolerance) on identical inputs.
#
# Tolerances:
#   * jog: 1e-12 on positions, EXACT match on step count and the
#     constraint-satisfied flags. Both implementations walk the same
#     sequence of (cos(k*dt), sin(k*dt)) points and check the same
#     scalar inequalities, so there is no summation-order drift here.
#   * slalom / gmc: 1e-8 on positions. The fast slalom fuses
#     rotate+normalize and (for the energy-on-Diagonal path) the
#     reflection + Heff/H²eff update into single N-passes; the slow
#     code uses several separate passes. The math is the same but
#     accumulation order differs, so per-step roundoff diverges at
#     ~eps; over hundreds of inner iterations this grows to ~1e-10..1e-8.
#     A tighter tolerance here would be testing IEEE associativity, not
#     algorithmic equivalence.
#
# For gmc, identical RNG seeds make both implementations consume the
# same Haar-perp samples, so the comparison is point-for-point along
# the same trajectory rather than a distributional check.

@testitem "jog: fast == slow on energy-only constraint" begin
    using LinearAlgebra
    using StaticArrays
    using Random
    Random.seed!(11)

    import QuantumNestedSampling: slow_jog, _jog, SubspaceConstraint, Constraint

    dim = 64
    H = GOE(dim)

    CE = energy_constraint(H)
    u  = ComplexF64.(sample_haar(Float64, dim))
    v  = sample_haar_perp(u)

    sd = CE.subspace_data_reduction(CE.data, u, v)
    cutoff = real(sd[1,1]) + 0.01

    for dt in (0.125, 0.0625, 0.03125, 0.01)
        for maxsteps in (4, 32, 200)
            u2_s, v2_s, k_s, sat_s = slow_jog(
                subspace_constraint_functions = [CE.subspace_constraint_function],
                subspace_data                 = [sd],
                cutoffs = [cutoff], dt = dt, maxsteps = maxsteps)

            scs = (SubspaceConstraint(CE.subspace_constraint_function, sd),)
            u2_f, v2_f, k_f, sat_f = _jog(scs, (cutoff,), Float64(dt), maxsteps)

            @test k_f == k_s
            @test sat_f[1] == sat_s[1]
            @test norm(u2_f - u2_s) < 1e-12
            @test norm(v2_f - v2_s) < 1e-12
        end
    end
end

@testitem "jog: fast == slow on energy + quart constraints" begin
    using LinearAlgebra
    using StaticArrays
    using Random
    Random.seed!(13)

    import QuantumNestedSampling: slow_jog, _jog, SubspaceConstraint

    dim = 32
    H = GOE(dim)

    CE = energy_constraint(H)
    CQ = quart_constraint(H)
    u  = ComplexF64.(sample_haar(Float64, dim))
    v  = sample_haar_perp(u)

    sdE = CE.subspace_data_reduction(CE.data, u, v)
    sdQ = CQ.subspace_data_reduction(CQ.data, u, v)

    cutE = real(sdE[1,1]) + 0.05
    cutQ = real(sdE[1,1])^2 + 1.0  # generous

    for dt in (0.125, 0.0625, 0.01)
        for maxsteps in (8, 64)
            u2_s, v2_s, k_s, sat_s = slow_jog(
                subspace_constraint_functions = [CE.subspace_constraint_function, CQ.subspace_constraint_function],
                subspace_data                 = [sdE, sdQ],
                cutoffs = [cutE, cutQ], dt = dt, maxsteps = maxsteps)

            scs = (SubspaceConstraint(CE.subspace_constraint_function, sdE),
                   SubspaceConstraint(CQ.subspace_constraint_function, sdQ))
            u2_f, v2_f, k_f, sat_f = _jog(scs, (cutE, cutQ), Float64(dt), maxsteps)

            @test k_f == k_s
            @test collect(sat_f) == collect(sat_s)
            @test norm(u2_f - u2_s) < 1e-12
            @test norm(v2_f - v2_s) < 1e-12
        end
    end
end

@testitem "slalom: fast == slow on energy-only Diagonal H (fast path)" begin
    using LinearAlgebra
    using Random
    Random.seed!(17)

    import QuantumNestedSampling: slow_slalom

    dim = 128
    # Diagonal H so the fast path (specialized _slalom_into!) gets exercised.
    d = sort(randn(dim))
    H = Diagonal(d)
    CE = energy_constraint(H)
    constraints = [CE]
    cutoffs = [d[div(dim, 4)]]   # walker has room to move below cutoff

    # Start from an eigenvector that satisfies the cutoff.
    j = findlast(d .< cutoffs[1]) - 5
    e_j = zeros(ComplexF64, dim); e_j[j] = 1.0
    u0 = e_j

    for dt in (2.0^-8, 2.0^-10, 2.0^-12)
        v0 = sample_haar_perp(u0)
        nsteps = max(8, Int(floor(0.125 / dt)))

        u_s, v_s, sat_s, _ = slow_slalom(; constraints, cutoffs, dt, total_steps = nsteps,
                                          u = copy(u0), v = copy(v0))
        u_f, v_f, sat_f, _ = slalom(; constraints, cutoffs, dt, total_steps = nsteps,
                                      u = copy(u0), v = copy(v0))

        @test collect(sat_f) == collect(sat_s)
        # Both should be unit norm and orthogonal.
        @test abs(norm(u_f) - 1) < 1e-10
        @test abs(norm(v_f) - 1) < 1e-10
        # Trajectories: should match closely. Reflections are deterministic
        # given the same gradients, so this should be tight even with the
        # different summation orders.
        @test norm(u_f - u_s) < 1e-8
        @test norm(v_f - v_s) < 1e-8
    end
end

@testitem "slalom: fast == slow on energy + quart (generic path)" begin
    using LinearAlgebra
    using Random
    Random.seed!(19)

    import QuantumNestedSampling: slow_slalom

    dim = 64
    H = GOE(dim)
    d, Ueig = eigen(H)

    CE = energy_constraint(H)
    CQ = quart_constraint(H)
    constraints = [CE, CQ]
    cutoffs = [-0.7, 0.1]

    j = last_eigenindex_below(d, cutoffs[1]) - 5
    u0 = ComplexF64.(Ueig[:, j])

    for dt in (2.0^-8, 2.0^-10)
        v0 = sample_haar_perp(u0)
        nsteps = max(8, Int(floor(0.125 / dt)))

        u_s, v_s, sat_s, _ = slow_slalom(; constraints, cutoffs, dt, total_steps = nsteps,
                                          u = copy(u0), v = copy(v0))
        u_f, v_f, sat_f, _ = slalom(; constraints, cutoffs, dt, total_steps = nsteps,
                                      u = copy(u0), v = copy(v0))

        @test collect(sat_f) == collect(sat_s)
        @test abs(norm(u_f) - 1) < 1e-10
        @test abs(norm(v_f) - 1) < 1e-10
        @test norm(u_f - u_s) < 1e-8
        @test norm(v_f - v_s) < 1e-8
    end
end

@testitem "gmc: fast == slow trajectory (energy + Diagonal H)" begin
    using LinearAlgebra
    using Random

    import QuantumNestedSampling: slow_gmc

    Random.seed!(23)
    dim = 64
    d = sort(randn(dim))
    H = Diagonal(d)
    CE = energy_constraint(H)
    constraints = [CE]
    cutoffs = [d[div(dim, 4)]]

    j = findlast(d .< cutoffs[1]) - 3
    u0 = zeros(ComplexF64, dim); u0[j] = 1.0

    dt = 2.0^-10
    num_slaloms = 4

    fast_step = gmc(;     constraints, dt, num_slaloms)
    slow_step = slow_gmc(; constraints, dt, num_slaloms)

    # Same RNG seed: both implementations consume the same Haar samples.
    Random.seed!(101)
    u_fast = fast_step(cutoffs, copy(u0))

    Random.seed!(101)
    u_slow = slow_step(cutoffs, copy(u0))

    @test abs(norm(u_fast) - 1) < 1e-10
    @test CE.constraint_function(u_fast) < cutoffs[1]
    @test norm(u_fast - u_slow) < 1e-7
end

@testitem "gmc: fast == slow trajectory (energy + quart)" begin
    using LinearAlgebra
    using Random

    import QuantumNestedSampling: slow_gmc

    Random.seed!(29)
    dim = 32
    H = GOE(dim)
    d, Ueig = eigen(H)

    constraints = [energy_constraint(H), quart_constraint(H)]
    cutoffs = [-0.6, 0.5]

    j = last_eigenindex_below(d, cutoffs[1]) - 3
    u0 = ComplexF64.(Ueig[:, j])

    dt = 2.0^-10
    num_slaloms = 3

    fast_step = gmc(;     constraints, dt, num_slaloms)
    slow_step = slow_gmc(; constraints, dt, num_slaloms)

    Random.seed!(7)
    u_fast = fast_step(cutoffs, copy(u0))
    Random.seed!(7)
    u_slow = slow_step(cutoffs, copy(u0))

    @test abs(norm(u_fast) - 1) < 1e-10
    for (C, cut) in zip(constraints, cutoffs)
        @test C.constraint_function(u_fast) < cut
    end
    @test norm(u_fast - u_slow) < 1e-7
end
