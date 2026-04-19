
@testitem "cdf -- known distributions" begin

    # two eigenvalues, symmetric
    a = [-1.0, 1.0]
    F = cdf(a)
    @test abs(F(-2.0)) < 1e-10       # below all eigenvalues → 0
    @test abs(F(0.0) - 0.5) < 1e-10  # midpoint by symmetry → 0.5
    @test abs(F(2.0) - 1.0) < 1e-10  # above all eigenvalues → 1

    # single eigenvalue
    a1 = [0.0]
    F1 = cdf(a1)
    @test abs(F1(-1.0)) < 1e-10
    @test abs(F1(0.0) - 0.5) < 1e-10
    @test abs(F1(1.0) - 1.0) < 1e-10

    # monotonicity for a 5-eigenvalue system
    a5 = [-2.0, -0.5, 0.3, 1.1, 2.5]
    F5 = cdf(a5)
    xs = range(minimum(a5) - 1, maximum(a5) + 1, length=200)
    vals = F5.(xs)
    @test all(diff(vals) .>= -1e-10)  # monotonically non-decreasing

    # boundary values
    @test F5(minimum(a5) - 10) < 1e-5
    @test F5(maximum(a5) + 10) > 1 - 1e-5
end
