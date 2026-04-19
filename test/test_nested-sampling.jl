
@testitem "nested sampling" begin
    using LinearAlgebra
    using Random
    Random.seed!(601)

    dim = 10
    nlives = 3 ∪ ( 2 .^ 2:4)
    for nlive = nlives
        for _ = 1:10
            steps = 3*nlive
            H = GOE(dim)
            Estar, θstar, θ = nested_sampling(H; steps, nlive)

            # Estar strictly decreasing
            @test all( ( Estar[1:end-1] - Estar[2:end] ) .> 0 )

            # final live points satisfy the final energy constraint
            for u in θ
                @test energy(energy_constraint(H).data, u) < Estar[end]
                @test abs(norm(u) - 1) < 1e-10
            end
        end
    end
end

@testitem "Xlinstep and Xlogstep" begin
    # Xlogstep definition
    for nlive in [4, 8, 16, 32, 100]
        @test Xlogstep(nlive) == 1 - 1/nlive
    end

    # first weight
    nlive = 10
    t = 1 - 1/nlive
    @test Xlinstep(nlive, 1) ≈ (1 - t^2)/2

    # weights positive and decreasing
    N = 200
    w = [Xlinstep(nlive, i) for i in 1:N]
    @test all(w .> 0)
    @test all(diff(w) .< 0)

    # weights sum to ≈ 1 for large N
    N_large = 10000
    w_sum = sum(Xlinstep(nlive, i) for i in 1:N_large)
    @test abs(w_sum - 1) < 1e-3
end

@testitem "postprocessing -- thermodynamic identity" begin
    using LinearAlgebra
    using Random
    Random.seed!(602)

    dim = 8
    H = GOE(dim)
    nlive = 16
    Estar, _, _ = nested_sampling(H; nlive, steps=200)

    Z = partition(Estar, nlive)
    E = energy(Estar, Z, nlive)
    Cv = heatcapacity(Estar, Z, E, nlive)
    Var = energy_variance(Estar, Z, E, nlive)

    # Cv(β) = β² * Var(E, β)  — algebraic identity, exact on same data
    for β in [0.1, 0.5, 1.0, 2.0, 5.0]
        @test abs(Cv(β) - β^2 * Var(β)) < 1e-10
    end
end

@testitem "postprocessing -- diagonal Hamiltonian" begin
    using LinearAlgebra
    using Random
    Random.seed!(603)

    # diagonal Hamiltonian with known eigenvalues
    eigenvalues = sort(randn(8))
    H = Diagonal(eigenvalues)

    nlive = 32
    Estar, _, _ = nested_sampling(H; nlive, steps=500)

    Z_ns = partition(Estar, nlive)
    E_ns = energy(Estar, Z_ns, nlive)

    for β in [0.1, 0.5, 1.0]
        Z_exact = sum(exp.(-β * eigenvalues))
        E_exact = sum(eigenvalues .* exp.(-β * eigenvalues)) / Z_exact

        # loose tolerance: nested sampling at small nlive is noisy
        @test abs(Z_ns(β) / Z_exact - 1) < 0.5
        @test abs(E_ns(β) / E_exact - 1) < 0.5
    end
end
