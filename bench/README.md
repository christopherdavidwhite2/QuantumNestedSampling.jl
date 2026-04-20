# Benchmarking & optimization notes

This directory holds the scripts and notes from two optimization passes on
the nested-sampling + Galilean Monte Carlo inner loop. The headline result
is on the workload from `profile_ns-gmc.jl` (Diagonal Ising on V=8 spins,
`nlive = 2`, `slalom_pathlength = 8`):

  - **Round 1: 469 ms → 89 ms (5.2×)** — generic-path fusion, analytic jog,
    incremental rotate+normalize, fused gradient/Householder reflection.
  - **Round 2: 89 ms → 32 ms (2.8×)** — energy + Diagonal H specialization
    that maintains Heff and H²eff incrementally (no per-iteration
    fast_effective N-pass) and fuses rotation + reflection into a single
    N-pass per iteration that also accumulates the next iteration's Heff
    entries directly.
  - **Combined: 469 → 32 ms ≈ 15× speedup; 3.56 M → 8 K allocs (≈ 450×).**
  - All 1851 tests still pass after every step.

For a step-by-step log of which change earned which slice of the speedup,
see [`RESULTS.md`](RESULTS.md) (round 1 in the upper table, round 2 below
the horizontal rule). For higher-level context and pointers to where the
work lives in the source tree, read on.

## What changed in the source code

The optimization touched four files:

  - [`src/constraints.jl`](../src/constraints.jl) — parameterized
    `Constraint` and `SubspaceConstraint` on their function and data types
    (was `::Function` / `::Any`, which forced runtime dispatch); added a
    `fast_effective(::Diagonal, …)` specialization; switched
    `quart_constraint` to use a tuple of Hamiltonian powers; pointed
    `energy_constraint`'s `subspace_constraint_function` directly at `energy`
    (the singleton-typed function, so we can dispatch on it).
  - [`src/galilean-monte-carlo.jl`](../src/galilean-monte-carlo.jl) — almost
    entirely rewritten:
      - `_jog` (the inner cos/sin walk) is now a tuple-based, type-stable
        kernel that uses incremental rotation instead of `sincos(t)` per
        step; in addition there's a fast-path
        `_jog_analytic_energy` that finds the first-violation step in
        closed form for the (very common) single-energy-constraint case.
      - `_slalom_into!` is a new lower-level entry point that operates
        entirely on caller-provided buffers; the old `_slalom` is now an
        allocating wrapper around it.
      - `_rotate_normalize_uv!` fuses the 2×2 in-place rotation with
        renormalization in two passes (was 6 passes via separate rotate +
        normalize on each of u and v).
      - `_reflect_one!` fuses the reflection pipeline (gradient →
        project_out → Householder) into 4 passes; computes
        `|g|² = Σ|grad − αu|²` directly to stay numerically stable when
        grad is nearly parallel to u (e.g. starting at an eigenvector).
      - `_reflect_unsatisfied!` and `_eval_constraints` are recursive
        over the constraint tuple so the compiler unrolls them.
      - `_gmc_step_inner` allocates the (u, v, grad) scratch buffers
        ONCE per gmc step and reuses them across slalom calls.
  - [`src/linear-algebra.jl`](../src/linear-algebra.jl) — direct complex
    Householder reflection (no real/imag splitting, no scratch); single-pass
    `project_out!` (combined `norm(u)²` + `u'*v`).
  - [`src/nested-sampling.jl`](../src/nested-sampling.jl) — one-line change:
    pass the constraint as a 1-tuple `(EC,)` instead of a `Vector` so the
    fully-typed Tuple-of-Constraints flows down through `gmc` →
    `_gmc_step_inner` → `_slalom_into!` and the compiler specializes
    everything.

The public APIs (`gmc`, `slalom`, `jog`, `nested_sampling`, `Constraint`) are
unchanged. The kwarg signatures of `slalom` and `jog` still accept Vectors of
constraints — they convert to tuples internally.

## What the changes did NOT do

I did NOT touch the algorithmic structure of nested sampling, of slalom, of
the constraint API, or of jog's discrete walk semantics. In particular:

  - The analytic energy jog returns the SAME `(unew, v_parallel_transport,
    stepcount, constraint_satisfied)` tuple as the discrete walk would have
    (modulo unavoidable last-bit FP differences). It just gets there in O(1)
    instead of O(maxsteps).
  - All defensive `@cassert` invariants are still checked (when assertions
    are enabled).
  - The reversibility property tested by `test_galilean-monte-carlo.jl` is
    preserved.

Things I considered but did NOT do, in case it's useful for the next person:

  - **Update `Heff` incrementally** instead of recomputing it from scratch
    each slalom inner iteration. After a pure rotation it's a 2×2 transform
    of the old `Heff` (O(1) instead of O(N)). After a reflection only h22
    and h12 change, and the change can in principle be expressed in terms of
    `H·u` and `H²·u`. Would save ~20% of the remaining time but couples the
    constraint API to the slalom internals.
  - **Analytic jog for the quartic constraint.** Quart is a degree-4
    polynomial in `(cos 2t, sin 2t)`, so a degree-8 polynomial in `e^{it}`.
    Solving analytically is doable, but messier than the energy case.
  - **A specialized fused gradient + α + project + Householder kernel for
    energy + Diagonal H.** For that combo, `α = u'*grad = u'*H*u = h11`
    which we already know from `Heff`, so the gradient pass + α pass would
    collapse together — but again it requires plumbing `h11` from the
    slalom outer loop into the reflection.

## Round 2: incremental Heff for energy + Diagonal H

Round 2 added a SECOND specialized `_slalom_into!` method dispatched on
`Tuple{Constraint{<:Any, <:Any, typeof(energy), <:Any, <:Diagonal}}`. The
generic / multi-constraint path is untouched, and the dense (GOE 64)
benchmark is unaffected — it falls through to the round-1 code as before.

The architectural shift is that the 2×2 `Heff` and `H²eff` matrices are
maintained as live state across the inner loop, never recomputed via an
N-pass `fast_effective` call. Each iteration is then a single
`_energy_diag_rotate_reflect_update!` call that:

  1. rotates `(u, v)` in place by `R = [a1 b1; a2 b2]` (the analytic jog
     output);
  2. reflects `v` in storage via the closed-form `coeff = 2 Re(h12) / g²`
     where `g² = h̃11 − α²` (with a cancellation safeguard that falls back
     to the direct `(u,d)` sum if the analytic g² is within ~16 ε of
     cancelling); and
  3. accumulates the next iteration's `Heff` and `H²eff` entries (and ξu,
     ξv norm corrections) FRESH from `(u_storage, v_storage, d)` in the
     same loop, so we never need an R'·M·R bookkeeping update for the
     iteration's output.

We don't physically renormalize `(u, v)` per step — the storage drift is
~ε per iteration, which is harmless because:

  * the reflection coefficient is scale-invariant in `g`, so a slightly
    off-norm `u` only changes the coefficient by `√(ξv/ξu) ≈ 1 + 50ε`;
  * the Heff entries returned by the kernel are normalized by the freshly
    accumulated `ξu, ξv`, so they always represent the true normalized
    frame to FP precision (no per-iteration drift accumulation in Heff).

A final renormalize pass before the slalom returns ensures the caller sees
a unit-norm `u`.

Two further small wins are folded in:

  * Only `Re(Heff[1,2])` and `Re(H²eff[1,2])` are ever consumed
    downstream (analytic jog reads `bE = real(h12)`; reflection coeff
    reads `real(Heff[1,2])`). We drop the imag accumulators for `h12` and
    `h̃12` in the kernel — saving 2 reductions and a `Im(conj(u)·v)`
    cross product per element.
  * `@fastmath` on the SIMD inner loops gives the compiler permission to
    reassociate the long FMA / accumulator chains; this turns out to
    unlock ~10 % on top of `@simd` alone for this kernel.

The new kernels live in
[`src/galilean-monte-carlo.jl`](../src/galilean-monte-carlo.jl):

  - `_energy_diag_compute_h_h2!` — initial-Heff/H²eff fast pass.
  - `_energy_diag_rotate_reflect_update!` — the hot fused kernel
    (one N-pass per inner iteration).
  - `_energy_diag_rotate_update!` — rotate-only variant (rare branch
    where the jog took maxsteps without violating).
  - `_energy_diag_renormalize!` — final unit-norm pass for the caller.

## What's in this directory

### Benchmarks

  - **`bench_baseline.jl`** — the main benchmark. Two cases:
      1. **Diagonal Ising** — `nested_sampling(Hd, -0.2; nlive=2,
         slalom_pathlength=8)` on a `Diagonal` from the open Ising chain
         (V=8 spins, dim 256). This is the workload from
         `../profile_ns-gmc.jl` and the one used to drive the optimization.
         Hits the analytic energy fast-path in `_jog`.
      2. **GOE 64** — `nested_sampling(GOE(64); nlive=4, steps=200)` on a
         dense Hermitian Hamiltonian. The slow path for `fast_effective`
         (no Diagonal specialization), but still goes through the analytic
         jog.

    Run with `julia --project=. bench/bench_baseline.jl`. Each case reports
    a BenchmarkTools `Trial` (5 samples, ≤ 20 s budget). Used as the
    "before / after" probe for every change in `RESULTS.md`.

  - **`RESULTS.md`** — the running log of timings as each optimization was
    applied. One row per change, with median, allocation count, and a
    one-line description. Read top-to-bottom for the story.

### Profiling

  - **`profile_main.jl`** — runs the Diagonal Ising case 5 times under
    `Profile.@profile` and prints a flat profile (mincount=50). Quick pass
    for "where am I spending time now?". Used between optimization rounds.
  - **`profile_main_full.jl`** — same, but 10 reps and mincount=30, for a
    higher-resolution view when the easy hotspots have been knocked out.

    Both print to stdout; pipe through `tail -50` to see the hot lines.
    File:line references in the output map directly to the source.

### Diagnostics / sanity checks

  - **`check_dispatch.jl`** — verifies that the analytic energy `_jog`
    method actually fires for the typical use case (single energy constraint
    with `SMatrix{2,2,ComplexF64,4}` subspace data) and that its output
    matches the general discrete `_jog`. Useful when tweaking the
    `_jog`-method-table or the `Constraint`/`SubspaceConstraint` type
    parameters: if the dispatch quietly stops matching, the analytic path
    silently de-activates and you'd see only a small slowdown rather than a
    compile error. This script prints the dispatched method and a numerical
    diff so you can tell.
  - **`count_inner.jl`** — instruments `_jog_analytic_energy` to count how
    many times it's called per `nested_sampling` run, the average step count
    `k` returned, the maximum, and the total. Useful for understanding the
    inner-loop volume (in the main case: ~75k jog calls per run, average
    k ≈ 175). If you change the algorithm in a way that makes jog return
    smaller k on average (more reflections per slalom), this is the script
    that will tell you.
  - **`debug_reflection.jl`** — minimal repro for the numerical-stability
    issue I hit when first writing the fused reflection. Constructs a
    realistic `(u, v, grad)` (rotated slightly off the ground state),
    applies `_reflect_one!` once, prints `|v|` after. The current 4-pass
    `_reflect_one!` keeps `|v|` to within ~1e-15 here; the rejected 3-pass
    version drifted to ~1e-10 per call, which accumulated into a failed
    `norm(v) ≈ 1` assertion after many iterations. Re-run if you change
    `_reflect_one!`.

## How to use this for the next round of optimization

A typical iteration looks like:

  1. Edit code in `src/`.
  2. `julia --project=. -e 'using Pkg; Pkg.test()'` — make sure the 1851
     tests still pass. The `slalom reversible` and `gmc -- output validity`
     tests are the most sensitive correctness checks; the
     `gmc -- EffortLimitException` test catches numerical-stability
     regressions in reflection.
  3. `julia --project=. bench/bench_baseline.jl` — confirm the change moves
     the headline number in the right direction. Append a row to
     `RESULTS.md` so the trail of changes stays legible.
  4. `julia --project=. bench/profile_main.jl` (or `profile_main_full.jl`)
     — see what the new hotspot is.
  5. (optional) `julia --project=. bench/check_dispatch.jl` if you're
     touching the `_jog` method table or the constraint type parameters,
     to confirm the analytic path is still being chosen.

If you're going to add a new specialized fast-path to `_jog` (analogous to
`_jog_analytic_energy`), the dispatch trick is to make sure the
`SubspaceConstraint`'s element types are concrete and unique to your
constraint kind, then add a `_jog(scs::Tuple{SubspaceConstraint{typeof(your_fn),
your_data_type}}, ...)` method. `check_dispatch.jl` shows how to verify it
fires.

If you add a new benchmark case, mirror the existing ones in
`bench_baseline.jl` — same warmup-then-`@benchmark` pattern, same number of
samples, so rows in `RESULTS.md` stay comparable across the table.

## A note on assertions

The `@cassert` macro short-circuits when the module-level
`asserting()` returns false. The `bench/*.jl` scripts override it via
`asserting() = false` at top level (the same trick `profile_ns-gmc.jl`
uses), so the asserts are no-ops during benchmarking. The test suite leaves
asserts ON, so any invariant violation introduced by future changes will
be caught there.
