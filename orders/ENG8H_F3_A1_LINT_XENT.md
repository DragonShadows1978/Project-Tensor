# ENG8H-F3 Amendment 1: the lint allowlist takes F3's lines; cross_entropy refuses before its first launch; R-HH2 as implemented; resume after the RED

Amends: `orders/ENG8H_F3_REV3_FIXES.md` (31e286188). Everything there holds except what this amendment changes.
ID reuse: none

## What happened

The seat stopped RED on two registered gates. Both blocking findings (R3-01, R3-02) are fixed on Build H, and every
other gate passes.

- **GHH2 failed on the lint rows.** R-HG7 keys the lint's allowlist by file, enclosing function and count. The order
  limited lint edits to R-HH6's parser fix, so F3's own product lines (R-HH1, R-HH2) are not in the allowlist. That is
  the lead's registration fault. The seat also did not register the second lint-row difference (same cause), and
  correctly did not register it after seeing the result.
- **GHH3 failed on one census class.** CUDA logits [2,0] with an empty host onehot [2,0], in FP32 and FP16, are
  refused "reduce: out must be a CUDA tensor (got host storage)" after three launches. Builds E, F and G behave the
  same.
  - Build B "served" the call by launching kernels that write a host output: exactly the host-storage path ENG8-H
    exists to close. So the refusal is right.
  - Its place breaks R-HF3 (no CUDA call before a refusal).
  - It predates F3, and R-HH8 kept the seat from changing it.
- **The seat's reading of R-HH2** (traversal only) needed a ruling.

## Rulings (binding)

- **A1-1 (GHH2), the allowlist:**
  - `scripts/eng8h_gh0_lint.py` joins the writable set for one edit: add allowlist rows for exactly the F3 product
    lines the seat listed. Those are `kernels.cu` (`apa_selective_attention_int4_profile`), `autograd.h` (`Variable`),
    and `autograd.cpp` (`Tensor::from_op`, `Tensor::backward_impl`), each with file, function, normalized line, count,
    and the removed line it replaces.
  - Remove F2's row that F3 made unused.
  - Then re-run GHH2's lint rows on H's own tree. They must give G's results. Register first, in
    `artifacts/eng8h_f3/GHH2_EXPECTED_A1.json`: no lint row differs from G.
- **A1-2 (GHH3), cross_entropy refuses before its first launch:**
  - For `cross_entropy` with a CUDA logits operand and a host onehot (any extents, the zero last extent included),
    the refusal comes before the path's first CUDA call. The message stays G's
    ("reduce: out must be a CUDA tensor (got host storage)"), or becomes the `cross_entropy` onehot form under R-H4.
    Choose one, and register the choice and its message before the after-run.
  - No other `cross_entropy` input changes outcome.
  - `ops.cpp` joins the writable set, for `cross_entropy` only.
  - Re-run GHH3 (the census) on the new build. Every storage refusal comes with zero work calls.
  - Add mutant mHH4 (the A1-2 check removed), killed by the [2,0] row.
- **A1-3 (R-HH2), as implemented:** backward never traverses an edge that was inactive when built. That meets R-HH2.
  - Op closures still accumulate into an operand that was frozen when the op ran (for example `a + b` with `a`
    frozen). That has been the behaviour from Build B to G. It is registered by the lead as a separate item
    (ENG-FROZEN-ACCUM), not this round's.
- **A1-4, the build:**
  - The product change in A1-2 makes a new build. Name it H2: `tensor_cuda/build-eng8h/H2/`, with the mutants under
    `/tmp/eng8hf3_mut/`.
  - Re-run on H2: GHH1's rows, GHH2 (with A1-1), GHH3, GHH4 in both lanes (register any new IDs first, per L186),
    GHH6 (mHH1 to mHH4), and GHH7.
  - Restage GHH5's lines for H2, with dry runs. Build H's receipts stay as they are; H2's go beside them, named `*_H2`.

## Mechanism & scope

- **Measures:** as the base order, plus the lint allowlist covering F3's lines, and `cross_entropy`'s refusal before
  any launch.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h/orders/ENG8H_F3_REV3_FIXES.md`
- **Exercises:** as the base order, with Build H2.
- **Does not cover:**
  - as the base order;
  - ENG-FROZEN-ACCUM;
  - other `cross_entropy` behaviour.
- **Required evidence:**
  - as the base order;
  - the A1-1 allowlist diff, with sha256 before and after;
  - the A1-2 diff and its registered message choice;
  - Build H2's receipts;
  - the re-run gates above;
  - `GHH2_EXPECTED_A1.json`;
  - mHH4's result.
- **Operand census:** as the base order, plus the callers of `cross_entropy` in the package and the consumer roots
  (grep).
- **Baseline isolation:** Build G is the reference. Build H's receipts are kept, and H2's are new.
- **Forbidden configuration:**
  - as the base order;
  - an allowlist row beyond F3's lines;
  - any `cross_entropy` change beyond A1-2;
  - changing a registered expectation after seeing a result.

## Registration checklist (order-lint)

- **L09:** clock files none: no compared file carries clock fields.
  - line 32: GHH2's lint rows compare each row's verdict and failure list with G's exactly.
  - line 41: the census compares each refusal's work-call count with zero exactly.
- **L12:** the inherited gate is the test suite per ID, G against H2. New IDs are registered first.
- **L35:** as the base order. This amendment resumes after a STOP caused by the lead's registration (A1-1), and a
  pre-existing class (A1-2).
- **L38:** existing tests change only as R-HH7 allows.
- **L56:** as the base order.
- **L74:** filter risk off Codex (Claude Opus 5.5 Agent seat). Plain wording: a lint table, and an ordering fix.
- **L127:** Claude seat: the final message is the report, filed at `artifacts/eng8h_f3/REPORT.md`. The first report is
  kept as `REPORT_r1_RED.md`.
- **L186:** observed in lanes 99 and empty: after-run of Build H -> 8 differing IDs; list registered before the gate.
  H2's new IDs, if any, are registered in `artifacts/eng8h_f3/INTENDED_CHANGES.json` before the gate.
- **All other lessons:** as the base order's checklist.

## Done

As the base order. Also:
- A1-1's allowlist diff;
- A1-2's diff and message choice;
- every gate re-run on H2;
- the restaged lines.
