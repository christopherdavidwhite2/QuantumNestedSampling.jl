
@testitem "Householder" begin
    dim = 10
    for _ = 1:10
        u = randn(ComplexF64,dim)
        v = randn(ComplexF64,dim)
        v_old = deepcopy(v)
        u_old = deepcopy(u)
        ur = householder_reflection!(v,u)
        @test abs(v_old'*ur + v_old'*u_old ) < 1e-10
    end
end

@testitem "project_out!" begin
    dim = 10
    for _ = 1:10
        u = randn(ComplexF64,dim)
        v = randn(ComplexF64,dim)
        v = project_out!(u,v)
        @test abs(v'*u) < 1e-10
    end
end