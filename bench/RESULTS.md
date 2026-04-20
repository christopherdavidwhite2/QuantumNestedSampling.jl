# Optimization log

Two benchmarks (5 samples each, BenchmarkTools median):

  - **Diagonal Ising** — `nested_sampling(Hd, -0.2; nlive=2, slalom_pathlength=8)`
    Diagonal H from open Ising chain on V=8 spins (dim 256), single energy
    constraint, ~200 NS iterations × 8 slaloms × ~8192 inner steps.
  - **GOE 64** — `nested_sampling(GOE(64); nlive=4, steps=200)`
    Dense Hermitian (not diagonal), single energy constraint.

Run on the same machine; assertions OFF (`asserting() = false`) for the
diagonal case as in `profile_ns-gmc.jl`.

| step | change | Diag Ising median | GOE 64 median | Diag allocs |
| --- | --- | --- | --- | --- |
| 0 | baseline (as cloned) | 469 ms | 15.5 ms | 3.56 M |
| 1 | parameterize `Constraint`/`SubspaceConstraint`, tuple-based slalom/jog (eliminates dynamic dispatch) | 371 ms | 11.7 ms | 1.99 M |
| 2 | recursive `_eval_constraints`/`_reflect_unsatisfied!` + `fast_effective(::Diagonal)` | 315 ms | 12.3 ms | 1.11 M |
| 3 | inner-loop sincos rotation in `_jog` (avoid per-step `sincos`) | 258 ms | 10.8 ms | 1.06 M |
| 4 | analytic-energy fast-path for `_jog` (closed-form first-violation step) | 220 ms | 10.1 ms | 1.03 M |
| 5 | direct complex Householder in `cx_gradient_householder_reflection!` (no real/imag splitting, no scratch) | 168 ms | 10.2 ms | 0.93 M |
| 6 | fuse rotate + normalize in slalom inner loop into a single 2-pass kernel; drop `unew`/`vnew` scratch | 160 ms | 8.7 ms | 1.02 M |
| 7 | combine `norm(u)` + `u'*v` into one pass in `project_out!` | 135 ms | 8.7 ms | 0.94 M |
| 8 | preallocate slalom scratch (u/v work + grad) once per gmc step instead of per slalom call; introduce `_slalom_into!` lower-level entry | 104 ms | 7.6 ms | 0.26 M |
| 9 | fuse the entire reflection pipeline (gradient + project_out + Householder) into 4 passes; numerically stable variant computing `\|g\|²` directly | 89 ms | 7.6 ms | 0.26 M |

**Final speedup on the main case: 460 → 89 ms ≈ 5.2×.**
**GC time on main case: 2% → 0%.**

## Where the remaining time goes (final profile)

In the inner slalom loop (the only loop that matters), per inner iteration the
work is:

  1. compute the 2×2 effective Hamiltonian `Heff` from current `(u, v)`
     — for a single energy constraint with `H::Diagonal` this is one fused pass
     `(uHu, vHv, uHv) ← Σ_i d_i (...)`.
  2. analytically locate the first discrete step that violates the cutoff
     (closed-form, ~constant time per call instead of ~175 cos/sin steps).
  3. rotate `(u, v)` in place by the chosen 2×2 unitary AND renormalize, in a
     single fused 2-pass kernel.
  4. reflect `v` for each violated constraint via gradient-based Householder,
     fused into 4 passes (gradient → α → project-grad-in-place + accumulate
     `(|g|², Re(g'v))` → update `v`).

Roughly final breakdown of the remaining ~89 ms:
  - reflection pipeline (gradient + projected-Householder): ~40%
  - rotate + renormalize: ~30%
  - Heff compute: ~20%
  - jog (analytic), control flow, etc.: ~10%

These four chunks all touch the full N-dim vectors once or twice each per
inner iteration. Further wins would need either an algorithmic change
(e.g. update Heff incrementally instead of from scratch each iteration after
a reflection — possible but would couple slalom and the constraint API
non-trivially), or even more aggressive fusion across phase boundaries that
the constraint abstraction currently hides.

### A wrong turn (kept here as a cautionary note)

I first tried a 3-pass fused reflection that computed `|g|² = |grad|² − |α|²`.
That formula loses precision via catastrophic cancellation when `grad` is
nearly parallel to `u` (e.g. starting at an eigenvector — exactly the
`gmc -- EffortLimitException` test). The norm of `v` then drifts by ~1e-10
per reflection and after ~100 reflections trips the
`@cassert norm(v) ≈ 1` assertion. The 4-pass form here computes `|g|²` as a
direct sum of `|grad − αu|²`, which is stable.

## Notes

  - The Diagonal Ising benchmark is the one in `profile_ns-gmc.jl`.
  - The GOE 64 benchmark exercises the slow path (no Diagonal specialization,
    no analytic jog match — Heff still has SMatrix{2,2,ComplexF64,4} subspace
    data so the analytic dispatch fires there too in fact).
  - Allocations counted only for the Diagonal Ising case.

---

# Round 2 (incremental Heff)

Picking up from row 9 (89 ms). The README's "things I considered but did not
do" list flagged incremental Heff updates as a ~20% win that would couple the
constraint API to the slalom internals. Going for it anyway, via a
specialized `_slalom_into!` method dispatched on
`Tuple{Constraint{..., typeof(energy), ..., <:Diagonal}}` — the dense /
multi-constraint path is untouched.

| step | change | Diag Ising median | GOE 64 median | Diag allocs |
| --- | --- | --- | --- | --- |
| 9 | (carryover from round 1) | 89 ms | 7.6 ms | 0.26 M |
| 10 | maintain Heff and H²eff incrementally across the slalom inner loop for energy + Diagonal H. After rotation, both 2×2 matrices update via `R' * M * R` plus norm corrections (O(1)); the per-iteration `fast_effective` call goes away. Reflection uses analytic `coeff = 2 Re(h12) / g²` (with `g²` computed directly over (u, d) for FP stability) and a single fused (v-update + h12/h22/h̃12/h̃22 recompute) pass. | 59 ms | 7.6 ms | 0.008 M |
| 11 | use the analytic `g² = h̃11 − α²` (with a `g² < 16ε(h̃11 + α²)` cancellation check that falls back to the direct sum) and fold the second renormalization pass into the reflection's update pass. Saves one full N-pass per inner iteration. | 47 ms | 7.4 ms | 0.008 M |
| 12 | fuse the rotation and the reflection into a SINGLE N-pass (`_energy_diag_rotate_reflect_update!`). The reflection coefficient is taken from the analytic `R' * Heff * R` (post-rotation) values, and Heff/H²eff entries for the next iteration are accumulated FRESH in the same pass (no R'·M·R bookkeeping needed for the iteration's output, no per-iteration physical renormalization — drift is ~ε per step, refreshed in the accumulators). | 40 ms | 7.5 ms | 0.008 M |
| 13 | drop the imag-part accumulators for `h12` and `h̃12` from the fused kernel. The whole pipeline (analytic jog, reflection coefficient, post-rotation R'·M·R) only ever reads `real(Heff[1,2])` and `real(H²eff[1,2])`, so the 2 imag reductions and the `Im(conj(u)·v)` cross product per element are pure waste. | 36 ms | 7.4 ms | 0.008 M |
| 14 | wrap the SIMD inner loops with `@fastmath` (in addition to `@simd`) to let the compiler reassociate the long FMA / accumulator chains and emit denser AVX vector instructions. | 32 ms | 7.5 ms | 0.008 M |

**Round-2 speedup on the main case: 89 → 32 ms ≈ 2.8× on top of round 1, or 460 → 32 ms ≈ 14× from the original baseline.**

Allocations dropped 33× (mainly because the per-iteration
`subspace_data_reduction` map and its `SubspaceConstraint`/`SMatrix`
allocations are gone — Heff lives in registers across iterations).
