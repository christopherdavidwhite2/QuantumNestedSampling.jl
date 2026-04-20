using QuantumNestedSampling
using LinearAlgebra
using Random

Random.seed!(42)

dim = 16
H = QuantumNestedSampling.GOE(dim)
d, Ueig = eigen(H)
EC = energy_constraint(H)
u = ComplexF64.(Ueig[:, 1])
# Rotate u away from eigenvector by a small step, like the slalom does
v = QuantumNestedSampling.sample_haar_perp(u)
dt = 2.0^-10
u2 = cos(dt) .* u .+ sin(dt) .* v
v2 = -sin(dt) .* u .+ cos(dt) .* v

println("|u2| = ", norm(u2))
println("|v2| = ", norm(v2))
println("u2 . v2 = ", abs(u2'*v2))

grad = similar(u)
EC.gradient_function(grad, u2)
println("|grad| = ", norm(grad))
println("u2'*grad = ", u2'*grad)

# Apply current _reflect_one!
v3 = copy(v2)
QuantumNestedSampling._reflect_one!(EC, u2, v3, grad)
println("\nAfter _reflect_one!:")
println("|v3| = ", norm(v3))
println("u2 . v3 = ", abs(u2'*v3))
