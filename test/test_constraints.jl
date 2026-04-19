
@testmodule TestModule begin
using LinearAlgebra
using Test
using QuantumNestedSampling
function test_constraint_gradient(C :: Constraint, dim)
    dt = 1e-5

    u = sample_haar(dim)
    v = sample_haar(dim)
    project_out!(u,v)
    v /= norm(v)

    @assert norm(u) ≈ 1
    @assert abs(u'*v) < 1e-10

    @show 
    Δ = ( C.constraint_function(u + dt*v/2) - C.constraint_function(u - dt * v/2) ) / dt
    grad = Array{ComplexF64}(undef, dim)
    C.gradient_function(grad,u)

    discrepancyP = Δ - apply_cx_gradient(grad,v) < 100 * dt^2

    vRI = Array{Float64}(undef,2*dim)
    uRI = Array{Float64}(undef,2*dim)
    v = cx_gradient_householder_reflection!(grad,v,vRI,uRI)
    discrepancyM = Δ + apply_cx_gradient(grad,v) < 100 * dt^2
    return discrepancyP, discrepancyM
end
end

@testitem "fast_adjoint_mul" begin
    using LinearAlgebra

    N = 4
    Nr = 10
    for T = [Float64, ComplexF64]
        A = randn(T,N,N)
        c = randn(T,N)
        b = randn(T,N)
        α = randn(T)
        β = randn(T)

        answer = α*A'*b + β*c
        fast_adjoint_mul!(c,A,b,α,β)
        @test norm(answer - c) < 1e-10


        answer = A'*b 
        fast_adjoint_mul!(c,A,b)
        @test norm(answer - c) < 1e-10
    end
end



@testitem "energy gradient via constraint structure" setup=[TestModule] begin
    using LinearAlgebra

    dim = 10

    H = GOE(dim)
    C = energy_constraint(H)
    for r = 1:10
        P,M = TestModule.test_constraint_gradient(C,dim)
        @test P
        @test M
    end

    for r = 1:10
        C = energy_constraint(H)
        P,M = TestModule.test_constraint_gradient(C,dim)
        @test P
        @test M
    end

 end

@testitem "fourth moment via constraints structure" setup=[TestModule] begin
    using LinearAlgebra

    dim = 10

    H = GOE(dim)
    C = quart_constraint(H)
    for r = 1:10
        P,M = TestModule.test_constraint_gradient(C,dim)
        @test P
        @test M
    end
end

@testitem "effective" begin
    using LinearAlgebra

    dim = 10
    for r = 1:10
        H = GOE(10)
        u = sample_haar(dim)
        v = sample_haar(dim)
        project_out!(u,v)
        v /= norm(v)

        Heff = effective(H,u,v)

        φ = randn(ComplexF64,2)
        ψ = φ[1]*u + φ[2]*v
        @test abs(φ'*Heff*φ - ψ'*H*ψ) < 1e-10
    end
end

@testitem "fast_effective" begin
    using LinearAlgebra

    dim = 10
    s = Array{Float64}(undef, dim)
    for r = 1:10
        H = GOE(10)
        u = sample_haar(Float64,dim)
        v = sample_haar(Float64,dim)
        project_out!(u,v)
        v /= norm(v)

        Heff = fast_effective(H,u,v,s)

        φ = randn(ComplexF64,2)
        ψ = φ[1]*u + φ[2]*v
        @test abs(φ'*Heff*φ - ψ'*H*ψ) < 1e-10
    end
end

@testitem "quart vs quart expanded" begin
    dim = 10
    for r = 1:10
        H = GOE(dim)
        u = sample_haar(dim)
        @test abs( quart(H,u) - quart_expanded((H,H^2, H^3,H^4),u)) < 1e-10
    end
end

@testitem "fast_quart" begin
    dim = 10
    for r = 1:10
        H = GOE(dim)
        u = sample_haar(Float64,dim)
        @test abs( quart(H,u) - fast_quart(H)(u) ) < 1e-10
    end
end

@testitem "energy -- direct" begin
    using LinearAlgebra
    using Random
    Random.seed!(401)
    dim = 10

    # diagonal Hamiltonian: energy of basis vector = eigenvalue
    d = sort(randn(dim))
    Hdiag = Diagonal(d)
    for k = 1:dim
        ek = zeros(dim); ek[k] = 1.0
        @test abs(energy(Hdiag, ek) - d[k]) < 1e-14
    end

    # dense GOE: closure form agrees with direct form
    H = GOE(dim)
    for _ = 1:10
        u = sample_haar(dim)
        E_direct = energy(H, u)
        E_closure = energy(H)(u)
        E_manual = real(u' * H * u)
        @test abs(E_direct - E_manual) < 1e-10
        @test abs(E_closure - E_manual) < 1e-10
    end

    # Float64 states
    for _ = 1:10
        u = sample_haar(Float64, dim)
        @test abs(energy(H, u) - real(u' * H * u)) < 1e-10
    end
end

@testitem "energy_gradient -- standalone finite difference" begin
    using LinearAlgebra
    using Random
    Random.seed!(402)
    dim = 10
    # central FD: truncation error ~ dt^2, roundoff ~ eps/dt;
    # at dt=1e-5 the two are comparable at ~1e-10
    dt = 1e-5

    for _ = 1:10
        H = GOE(dim)
        u = sample_haar(dim)
        grad = Array{ComplexF64}(undef, dim)
        energy_gradient(H)(grad, u)

        for _ = 1:5
            h = sample_haar(dim)
            fd = (energy(H, u + dt * h / 2) - energy(H, u - dt * h / 2)) / dt
            analytic = apply_cx_gradient(grad, h)
            @test abs(fd - analytic) < 100 * dt^2
        end
    end
end

@testitem "fast_gradquart vs gradquart" begin
    using LinearAlgebra
    using Random
    Random.seed!(403)
    dim = 10

    for _ = 1:10
        H = GOE(dim)
        u = sample_haar(dim)

        grad_slow = gradquart(H)(u)
        grad_fast = Array{ComplexF64}(undef, dim)
        ret = fast_gradquart(H)(grad_fast, u)

        @test norm(grad_fast - grad_slow) < 1e-8
        @test ret === grad_fast
    end
end

@testitem "effective -- Hermiticity and equivalence" begin
    using LinearAlgebra
    using Random
    Random.seed!(404)
    dim = 10

    # GOE (Float64)
    for _ = 1:10
        H = GOE(dim)
        u = sample_haar(Float64, dim)
        v = sample_haar(Float64, dim)
        project_out!(u, v)
        v /= norm(v)

        Heff = effective(H, u, v)
        s = Array{Float64}(undef, dim)
        Heff_fast = fast_effective(H, u, v, s)

        @test norm(Heff - Heff') < 1e-10
        @test norm(Heff - Heff_fast) < 1e-10
    end

    # GUE (ComplexF64)
    for _ = 1:10
        H = QuantumNestedSampling.GUE(dim)
        u = sample_haar(dim)
        v = sample_haar(dim)
        project_out!(u, v)
        v /= norm(v)

        Heff = effective(H, u, v)
        s = Array{ComplexF64}(undef, dim)
        Heff_fast = fast_effective(H, u, v, s)

        @test norm(Heff - Heff') < 1e-10
        @test norm(Heff - Heff_fast) < 1e-10
    end
end

@testitem "apply_cx_gradient" begin
    using LinearAlgebra
    using Random
    Random.seed!(405)
    dim = 10
    # central FD: truncation ~ dt^2, roundoff ~ eps/dt; balance near dt=1e-5
    dt = 1e-5

    H = GOE(dim)
    for _ = 1:10
        u = sample_haar(dim)
        h = sample_haar(dim)
        grad = Array{ComplexF64}(undef, dim)
        energy_gradient(H)(grad, u)

        result = apply_cx_gradient(grad, h)
        @test result isa Real

        fd = (energy(H, u + dt * h) - energy(H, u - dt * h)) / (2 * dt)
        @test abs(result - fd) < 100 * dt^2
    end
end
