@testitem "int types" begin
    @test QuantumNestedSampling.uint_type_for_max(255) == UInt8
    @test QuantumNestedSampling.uint_type_for_max(256) == UInt16

    # all bit-width boundaries
    @test QuantumNestedSampling.uint_type_for_bits(7) == UInt8
    @test QuantumNestedSampling.uint_type_for_bits(8) == UInt16
    @test QuantumNestedSampling.uint_type_for_bits(15) == UInt16
    @test QuantumNestedSampling.uint_type_for_bits(16) == UInt32
    @test QuantumNestedSampling.uint_type_for_bits(31) == UInt32
    @test QuantumNestedSampling.uint_type_for_bits(32) == UInt64
    @test QuantumNestedSampling.uint_type_for_bits(63) == UInt64
    @test QuantumNestedSampling.uint_type_for_bits(64) == UInt128
    @test QuantumNestedSampling.uint_type_for_bits(127) == UInt128
    @test_throws ErrorException QuantumNestedSampling.uint_type_for_bits(128)
end

@testitem "sanity checking" begin
    L = 8
    for r = 1:10
        a = rand(0:2^L - 1)
        @test a == evalpoly(2, digits(a, base=2, pad=L))
    end
end

@testitem "normalize!" begin
    using LinearAlgebra

    for T in [Float64, ComplexF64]
        for _ = 1:10
            u = randn(T, 10)
            u_dir = u / norm(u)
            QuantumNestedSampling.normalize!(u)
            @test abs(norm(u) - 1) < 1e-14
            @test norm(u - u_dir) < 1e-14
        end
    end
end