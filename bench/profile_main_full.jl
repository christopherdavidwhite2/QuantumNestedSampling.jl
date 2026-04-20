using QuantumNestedSampling
using LinearAlgebra
using Profile

import QuantumNestedSampling.ising_1d
import QuantumNestedSampling.asserting

asserting() = false

V = 8
N = 2^V
H = ising_1d(N; hz=0, hx=1, pbc=false)
d, _ = H |> Array |> eigen
Hd = Diagonal(d)

nlive = 2
slalom_pathlength = 8
Emin = -0.2

# warm up
nested_sampling(Hd, Emin; nlive, slalom_pathlength, quiet=true)

Profile.clear()
Profile.@profile begin
    for _ in 1:10
        nested_sampling(Hd, Emin; nlive, slalom_pathlength, quiet=true)
    end
end

io = IOBuffer()
Profile.print(io; format=:flat, sortedby=:count, mincount=30)
print(String(take!(io)))
