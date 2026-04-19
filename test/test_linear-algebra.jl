
@testitem "Householder" begin
    using LinearAlgebra
    using Random
    Random.seed!(101)
    dim = 10

    for T in [Float64, ComplexF64]
        for _ = 1:10
            u = randn(T, dim)
            v = randn(T, dim)

            # --- pure version ---
            ur = householder_reflection(v, u)
            v̂ = v / norm(v)

            # reflection property: v̂'(u + ur) ≈ 0
            @test abs(v̂' * ur + v̂' * u) < 1e-10

            # isometry: norm preserved
            @test abs(norm(ur) - norm(u)) < 1e-10

            # explicit formula
            @test norm(ur - (u - 2 * (v̂' * u) * v̂)) < 1e-10

            # involution: reflecting twice recovers original
            urr = householder_reflection(v, ur)
            @test norm(urr - u) < 1e-10

            # --- in-place version ---
            v2 = copy(v)
            u2 = copy(u)
            ret = householder_reflection!(v2, u2)

            # return value is the same object as u2
            @test ret === u2

            # v is normalized as a side effect
            @test abs(norm(v2) - 1) < 1e-10

            # --- equivalence: mutating and pure agree ---
            @test norm(u2 - ur) < 1e-10

            # --- involution of mutating version ---
            # after the first call, v2 is normalized; save it
            # then apply the same reflection to the already-reflected u2
            v̂_saved = copy(v2)
            u2_reflected = copy(u2)
            householder_reflection!(copy(v̂_saved), u2_reflected)
            @test norm(u2_reflected - u) < 1e-10
        end
    end

    # --- edge cases ---

    # parallel vectors: u = α*v → reflection gives -u
    for T in [Float64, ComplexF64]
        v = randn(T, dim)
        α = randn(T)
        u = α * v
        ur = householder_reflection(v, u)
        @test norm(ur + u) < 1e-10

        # same for mutating version
        v2 = copy(v)
        u2 = copy(u)
        householder_reflection!(v2, u2)
        @test norm(u2 + u) < 1e-10

        # orthogonal vectors: u ⊥ v → reflection leaves u unchanged
        u = randn(T, dim)
        v = randn(T, dim)
        project_out!(v, u)  # now u ⊥ v
        ur = householder_reflection(v, u)
        @test norm(ur - u) < 1e-10

        v2 = copy(v)
        u2 = copy(u)
        householder_reflection!(v2, u2)
        @test norm(u2 - u) < 1e-10
    end
end

@testitem "cx_gradient_householder_reflection!" begin
    using LinearAlgebra
    using Random
    Random.seed!(202)
    dim = 10

    for _ = 1:10
        # random complex vectors
        v_orig = randn(ComplexF64, dim)
        u_orig = randn(ComplexF64, dim)

        # --- equivalence with manual real/imag decomposition ---
        v1 = copy(v_orig)
        u1 = copy(u_orig)
        vRI = zeros(Float64, 2 * dim)
        uRI = zeros(Float64, 2 * dim)
        ret = cx_gradient_householder_reflection!(v1, u1, vRI, uRI)

        # manual: decompose, reflect, reconstruct
        vRI_manual = zeros(Float64, 2 * dim)
        uRI_manual = zeros(Float64, 2 * dim)
        @. vRI_manual[1:dim] = real(v_orig)
        @. vRI_manual[dim+1:end] = imag(v_orig)
        @. uRI_manual[1:dim] = real(u_orig)
        @. uRI_manual[dim+1:end] = imag(u_orig)
        householder_reflection!(vRI_manual, uRI_manual)
        u_expected = uRI_manual[1:dim] .+ im .* uRI_manual[dim+1:end]

        @test norm(u1 - u_expected) < 1e-10

        # return value is same object as u1
        @test ret === u1

        # isometry: norm preserved
        @test abs(norm(u1) - norm(u_orig)) < 1e-10
    end

    # --- key slalom invariant: if grad ⊥ u and norm(u)≈1, then v_reflected ⊥ u ---
    for _ = 1:10
        u = sample_haar(dim)
        v = sample_haar_perp(u)
        grad = sample_haar(dim)
        project_out!(u, grad)  # grad ⊥ u

        vRI = zeros(Float64, 2 * dim)
        uRI = zeros(Float64, 2 * dim)
        v_refl = cx_gradient_householder_reflection!(copy(grad), copy(v), vRI, uRI)
        @test abs(v_refl' * u) < 1e-10
    end
end

@testitem "project_out!" begin
    using LinearAlgebra
    using Random
    Random.seed!(303)
    dim = 10

    for T in [Float64, ComplexF64]
        for _ = 1:10
            u = randn(T, dim)
            v = randn(T, dim)

            # basic orthogonality
            v_proj = project_out!(u, copy(v))
            @test abs(v_proj' * u) < 1e-10

            # idempotence: projecting twice gives same result
            v_proj2 = project_out!(u, copy(v_proj))
            @test norm(v_proj2 - v_proj) < 1e-10

            # self-projection gives zero
            u_proj = project_out!(u, copy(u))
            @test norm(u_proj) < 1e-10

            # decomposition: v = α*u + w with w ⊥ u → result ≈ w
            w = randn(T, dim)
            project_out!(u, w)  # now w ⊥ u
            α = randn(T)
            v_composed = α * u + w
            v_result = project_out!(u, copy(v_composed))
            @test norm(v_result - w) < 1e-10
        end
    end
end
