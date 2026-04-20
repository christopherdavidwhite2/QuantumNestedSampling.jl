using QuantumNestedSampling
using LinearAlgebra
using BenchmarkTools

import QuantumNestedSampling.ising_1d
import QuantumNestedSampling.asserting

asserting() = false

V = 8
N = 2^V
H = ising_1d(N; hz=0, hx=1, pbc=false)
d, v = H |> Array |> eigen
Hd = Diagonal(d)

nlive = 2
slalom_pathlength = 8
Emin = -0.2

# warm up
println("warmup ...")
nested_sampling(Hd, Emin; nlive, slalom_pathlength, quiet=true)

println("\n=== Diagonal Ising, nlive=2, slalom_pathlength=8 ===")
b = @benchmark nested_sampling($Hd, $Emin; nlive=$nlive, slalom_pathlength=$slalom_pathlength, quiet=true) samples=5 seconds=20
display(b); println()

println("\n=== GOE 64, nlive=4, steps=200 ===")
H2 = QuantumNestedSampling.GOE(64)
nested_sampling(H2; nlive=4, steps=200)
b2 = @benchmark nested_sampling($H2; nlive=4, steps=200) samples=5 seconds=20
display(b2); println()
