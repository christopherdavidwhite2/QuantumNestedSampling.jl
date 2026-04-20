using QuantumNestedSampling
using LinearAlgebra
using StaticArrays

import QuantumNestedSampling: ising_1d, asserting, _jog, SubspaceConstraint, _jog_analytic_energy, energy

asserting() = false

V = 8
N = 2^V
H = ising_1d(N; hz=0, hx=1, pbc=false)
d, _ = H |> Array |> eigen
Hd = Diagonal(d)

# Build a SubspaceConstraint of the kind energy_constraint produces
EC = QuantumNestedSampling.energy_constraint(Hd)
u = QuantumNestedSampling.sample_haar(N)
v = QuantumNestedSampling.sample_haar(N)
QuantumNestedSampling.project_out!(u, v); v ./= norm(v)

Heff = EC.subspace_data_reduction(EC.data, u, v)
sc = SubspaceConstraint(EC.subspace_constraint_function, Heff)

println("typeof(sc): ", typeof(sc))
println("typeof(Heff): ", typeof(Heff))

# What method gets called?
m = which(_jog, (Tuple{typeof(sc)}, Tuple{Float64}, Float64, Int))
println("_jog method dispatched to: ", m)

# Compare analytic vs general
# Build the general path by force
function _jog_general_force(scs, cutoffs, dt, maxsteps)
    invoke(_jog, Tuple{Tuple, Tuple, Float64, Int}, scs, cutoffs, dt, maxsteps)
end

cutoff = -0.1
dt = 2.0^-10
maxsteps = 8192
scs = (sc,)
cuts = (cutoff,)

r_fast = _jog(scs, cuts, dt, maxsteps)
r_gen  = _jog_general_force(scs, cuts, dt, maxsteps)

println("\nfast: k=", r_fast[3], " satisfied=", r_fast[4], " unew=", r_fast[1])
println("gen : k=", r_gen[3],  " satisfied=", r_gen[4],  " unew=", r_gen[1])
println("k diff: ", r_fast[3] - r_gen[3])
println("unew diff: ", maximum(abs.(r_fast[1] - r_gen[1])))
