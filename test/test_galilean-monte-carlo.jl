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
