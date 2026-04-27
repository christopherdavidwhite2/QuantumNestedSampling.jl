# Pre-optimization (commit dede747) Galilean Monte Carlo, kept here for
# equivalence testing against the optimized implementation in
# `galilean-monte-carlo.jl`. Functions are renamed with a `slow_` prefix
# and not exported. `EffortLimitException` is the one defined in the fast
# file.
#
# NOTE: This file uses the CURRENT `cx_gradient_householder_reflection!`
# and `project_out!` from `linear-algebra.jl`, not the originals from
# dede747. The optimization commit rewrote those two helpers as fused
# single-pass kernels — algorithmically equivalent (same Householder
# reflection of v about grad in C^n ≅ R^{2n}, same projection of u out of
# v) but with different summation orders. So this "slow" code is
# faithful to the OLD outer slalom/jog/gmc structure, not bit-equivalent
# to dede747 down to the helpers. That's the right thing for a
# regression check on the GMC algorithm itself; if you ever need
# bit-exact dede747 behavior, restore the old `cx_gradient_householder_reflection!`
# and `project_out!` from that commit too.

function slow_jog(; subspace_constraint_functions :: Array{<:Function}, subspace_data :: Array, cutoffs :: Array{<:Real}, dt, maxsteps)
    Nconstraint = length(subspace_constraint_functions)
    @cassert length(cutoffs) == Nconstraint
    @cassert dt < π

    local x
    local t = dt
    local stepcount = 0
    local constraint_satisfied = Vector{Bool}(undef, Nconstraint)

    x = MVector{2,Float64}([1;0])

    while true
        t :: Float64
        x = SVector(cos(t),sin(t))
        stepcount += 1

        for j = 1:Nconstraint
            cutoff = cutoffs[j]
            constraint_satisfied[j] = subspace_constraint_functions[j](subspace_data[j], x) < cutoff
        end

        if !all(constraint_satisfied) break end
        if stepcount >= maxsteps      break end
        if abs(t) > π - dt                break end

        t += dt
    end

    unew = SVector(cos(t), sin(t))
    v_parallel_transport = SVector{2}(-sin(t), cos(t))

    @cassert abs(v_parallel_transport'*unew) < 1e-10

    return unew, v_parallel_transport, stepcount, constraint_satisfied
end

function slow_slalom(;constraints :: Array{<:Constraint},
                 cutoffs     :: Array{<:Real},
                 dt,total_steps,
                 u :: Array{ComplexF64},
                 v :: Array{ComplexF64},
                 )

    @cassert all([C.constraint_function(u) for C in constraints] .< cutoffs)

    u = copy(u)
    v = copy(v)

    dim = length(u)
    @cassert length(v) == dim
    @cassert abs(u'*v) < 1e-10
    @cassert norm(u) ≈ 1
    @cassert norm(v) ≈ 1

    stepcount = 0

    local constraints_satisfied

    local unew  = zeros(ComplexF64, dim)
    local vnew  = zeros(ComplexF64, dim)
    local grad  = zeros(ComplexF64, dim)
    local uRI   = zeros(Float64,2*dim)
    local vRI   = zeros(Float64,2*dim)

    local reflections = 0

    while stepcount < total_steps
        @cassert abs(u'*v) < 1e-10
        @cassert abs(norm(u) - 1) < 1e-14
        @cassert norm(v) ≈ 1

        subspace_constraints = [SubspaceConstraint(C.subspace_constraint_function, C.subspace_data_reduction(C.data,u,v)) for C in constraints]
        u2e, v2e, jog_stepcount, constraints_satisfied = slow_jog(subspace_constraint_functions = [c.subspace_constraint_function for c in subspace_constraints],
                                                             subspace_data                 = [c.subspace_data                for c in subspace_constraints],
                                                            ; cutoffs, maxsteps = total_steps - stepcount, dt)

        @. unew = u2e[1]*u + u2e[2]*v
        @. vnew = v2e[1]*u + v2e[2]*v

        @. u = unew
        @. v = vnew

        normalize!(u)
        normalize!(v)

        stepcount += jog_stepcount
        if stepcount >= total_steps break end

        for C in constraints[(!).(constraints_satisfied)]
            C.gradient_function(grad,u)
            project_out!(u,grad)

            if norm(grad) < 1e-5 error("gradquart too close to u for numerical stability") end

            @cassert abs(v'*u) < 1e-10
            @cassert abs(grad'*u) < 1e-10
            v = cx_gradient_householder_reflection!(grad, v, uRI, vRI)
            @cassert norm(v) ≈ 1
            @cassert abs(v'*u) < 1e-10
        end

        @cassert abs(v'*u) < 1e-10
        @cassert stepcount <= total_steps
        @cassert norm(v) ≈ 1
    end

    @cassert abs(v'*u) < 1e-10
    return u, v, constraints_satisfied, reflections
end

function slow_probe_for_dt(;θ, constraints,cutoffs, dt,slalom_pathlength,kwargs...)
    while true
        constraints_satisfied, reflections = [slow_slalom(;u,v = sample_haar_perp(u),constraints,cutoffs,total_steps=Int(floor(slalom_pathlength/dt)),dt,kwargs...)[3:4] for u in θ] |> unzip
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

function slow_gmc(;
    constraints :: Array{<:Constraint},
    dt      = 2.0 ^ -10,
    num_slaloms = 8,
    slalom_pathlength = 0.125,
    effort_limit = 10^5
    )

    stepcount_per_slalom = Int(floor(slalom_pathlength/dt))
    function gmc_step(cutoffs :: Array{<:Real}, u)
        u = ComplexF64.(u)
        dim = length(u)
        total_attempt_count = 0
        v = zeros(ComplexF64, dim)
        for slalom_count = 1:num_slaloms
            attempt_count = 0
            while true
                @cassert norm(u) ≈ 1
                sample_haar_perp!(u,v)
                @cassert norm(v) ≈ 1
                @cassert abs(u'*v) < 1e-10

                uproposed,vproposed, constraints_satisfied, reflections = slow_slalom(;constraints,cutoffs,dt,total_steps=stepcount_per_slalom,u,v,)

                attempt_count += 1
                total_attempt_count += 1

                if all(constraints_satisfied)
                    u = uproposed
                    break
                end

                if attempt_count > effort_limit
                    throw(EffortLimitException())
                end
            end
        end
        return u
    end
    return gmc_step
end
