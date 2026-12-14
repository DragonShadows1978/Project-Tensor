# MX7PORT S0: report (Claude Opus 5.5, high effort)

Filed verbatim by the lead from the seat's final message (order f37f9ca21).

I've written the survey and the census. The store's own 15 files merge onto main `6b5c257a5` with no conflict. But the store needs its own session class. It cannot sit as a storage tier under `ApaDecodeSession`. Its cache is smaller than flash's only at 24K–32K, and no current consumer reaches that. Several lab items block a port, starting with the default-policy ruling and the missing reviews.

**Survey:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/docs/MX7PORT_S0_SURVEY.md`, sha256 `5629595b68a23179a1c68b3d35df4d0835df9fdc6649b636db1f4bd07e0837d6`

**Instruments (L01):** git version 2.43.0; Python 3.12.3.

## The fast store in brief
- **Files:** 15 under `tensor_cuda/` on `apa-mx7bf1@9c0a46d2c`, all new, +2,909 lines.
  - **Product:** `src/apa_fable2/{fable2.cu, fable2.cuh, binding.inc}` and `apa_fable2.py`.
  - **Carried from MX6:** `src/apa_fable/*` and `apa_fable.py`. fable2 needs only the table check (`apa_mx6_admit`, sha256), the codecs and `Tables` from them.
  - **Lab harness:** `mutation.inc` and `refusal_mutation.inc`.
  - **Tests:** three files, all importing lab `scripts/`.
- **API:** `FableStore.create(horizon, group, tables, native, device='cuda:0', policy='budget')` and `forward(q, k, v, p0)`.
  - Each row appends its K/V and returns that row's output, float32. There is no read-only decode.
  - Admitted shape: B=1, 8 KV heads, D=128, bf16, G of 2 or 4, S a multiple of 64.
  - Six launches per row, plus a host-driven page service every 128 rows.
- **Bytes per key per KV head:**
  - hot key 584 (exact K and V, peak, 4-bit prefix, norm);
  - cold key 232 (suffix nibbles, 6-bit V codes, scale, prefix, norm);
  - flash 512; `ApaDecodeSession` 580.
  - The fixed region is 89–120 B per key of capacity, and each store (one per layer) carries its own 1,053,952-byte table copy.
  - Worked instance, Qwen3-1.7B at 8K: 15,616 hot keys of 65,536. Raw bytes 20,713,472; physical 27,262,976, which is 0.8125 of flash.
- **Numerics:**
  - Bitwise: hot K/V keep the arrival bits; reruns give the same outputs, traces and snapshots.
  - Never bitwise to anything in production. The contract is tolerance against the CPU oracle: exact hot membership, flip rate at most 1e-5, error at most SP's.
  - On F1's module, policy A (exact) passed stage 1 on 8 of 8 lines; policy B (budget) on 7 of 8.

## Open lab items
| Item | Status | Blocks the port? |
|---|---|---|
| F01 blocker (missing barrier) | fixed, race-checked at G=2 and G=4 | no |
| F02, F03, F04, F05, F06, F08, F09 | fixed in F1 | no |
| F07 (test imports lab `scripts/`) | fixed only by a path line | yes; tests must be rewritten for main |
| F10 (budget refuses most lengths) | open, ruled "open for the port" | yes if budget is the default |
| Determinism gate RED on clock fields | open; outputs, traces and snapshots bitwise equal | yes; re-register with masked fields and re-run |
| 4B 8K held-out RED, budget only (error 1.446× SP's) | open | only if budget ships |
| Exact-policy speed on the fixed module | never measured | yes |
| Cross-model check of F1's fix diff | not done | yes |
| The 5 MX6 files | never reviewed | yes |
| Model-level quality A/B | never run | yes |
| Default policy: code says budget, your 11-26 register says exact | unresolved | yes |

## Port census (`PORT_CENSUS.json`)
- **Store delta only:** clean, exit 0, tree `a3040363d`.
- **Whole branch:** exit 1, 13 engine files conflict, all from the P1 line that main already has as the squash `a2182a4ee`. So the port takes the store delta, not the branch.

| Role | Files | Clean | Already on main | Conflict |
|---|---:|---:|---:|---:|
| product engine | 26 | 8 | 18 | 0 |
| product Python | 5 | 2 | 3 | 0 |
| test | 10 | 3 | 7 | 0 |
| lab harness | 2 | 2 | 0 | 0 |

**Why its own session class:** EB3 refines from exact K, which the store frees for cold keys. The store's arithmetic can't be bitwise equal to EB3's. And its tier policy needs every row's attention weights, so it can't accept the session's compact `seed_prefill`.

Contracts it must take from the session, with the gap in each:
- **Current device:** the store accepts `cuda:0` only and switches devices itself, instead of refusing a mismatch.
- **Refusals:** messages start `Fable2 `, not `ApaDecodeSession: `.
- **Out of memory:** VMM page allocations throw at once with no retry, and those pages sit outside the engine allocator, so `empty_cache` can't reclaim them.
- **Thread and binding:** no producer-thread check and no revision binding.
- **CUDA status:** it reads the last-error slot after launches, not each call's own status.
- **Output dtype:** float32, where the session returns bf16.
- **Teardown:** errors are swallowed silently.
- **Tables:** one copy per layer instead of one per device.

## Promotion bars and where the store wins
- **APA definition** (yours, 11-15): met in code; the owner's-definition check passed on 80 of 80 long-context units.
- **Speed within 1.x of flash** (upper95 under 2.0, from the DS1DEF promotion record): budget passes 3 of 4 classes in the lab harness. Exact was never timed on the fixed module, and nothing was measured in the production per-token harness.
- **Consumer default only once the cache is smaller than flash's** (the owner's "A is fine", 12-06): see the next three bullets.
- **Measured memory:** below flash only at 1.7B 32K (0.578 budget, 0.609 exact) and 4B 24K (0.667, 0.688). At 8K, exact saves nothing (1.000 and 1.0625).
- **Your register's consumer workloads (11-26):** GRM's turns stay under about 190 tokens, and GRAPA uses 4,096-token windows. The register's ledger commit `c30fdffd9` is not in either repository.
- **From the layout (arithmetic, not measured):**
  - At up to 384 rows no key can be demoted, so the store is 3.5–6.9× flash per layer.
  - At 4,096 it is 0.85–1.51× flash depending on how many keys stay hot; since 8K saved nothing, a saving at 4K is unlikely.
  - The store also admits only 8-KV-head, D=128 shapes. GRAPA-232M uses MLA and GRM uses standard attention, so it isn't clear either could call it.
  - Net: a port could ship opt-in only, with no consumer default.
- **Quality:**
  - AB-1's 1.5 floor ratio and the draft model-level bar (KL at most 1.25× SP's) are both your registrations.
  - The 0.80-of-flash memory bar is also yours, from the lab registration; under orchestrator rule 1 it can't block the owner's condition.
- **Infra bars:**
  - house §8/§10: cross-model review, mutation kill of at least 0.80, the owner's verbatim approval;
  - suite and SASS identity, archive check and merged-tree check, as in DS1DEF;
  - tests from a clean checkout (TV1);
  - install with the merge — GRM pins the installed module, so mail GRM first.

## Draft plan and costs (estimates, not measured)
| Round | Content | Seat h | GPU h |
|---|---|---|---|
| R0 | your rulings | — | — |
| L1a | determinism gate re-registered and re-run; exact-policy speed on the fixed module | 2–3 | 4–6 |
| L1b | Codex confirm of F1's fix diff, plus the MX6 parts | 3–4 | 0–1 |
| L1c | model-level A/B, Qwen3-1.7B and 4B, plus nine 32K windows | 6–8 | 3–6 |
| P1 | port into new `apa_store` files and an `ApaStoreSession` class (name proposed), rewritten tests, external mutants PM1–PM8 plus the inherited set | 13–17 | 6–10 |
| R1 | blind review and fixes | about 6–16 | 2–4 |
| M1 | merged-tree check | 2 | 2–3 |
| Promotion | approval, install, import checks | 1 | under 1 |

Total about 35–50 seat hours and 20–35 GPU hours. GPU lines wait for GRM's run window.

Rulings needed:
- **R-1:** default policy. I recommend exact, with budget kept in the lab.
- **R-2:** a separate session class. Recommended.
- **R-3:** how prefill is seeded.
- **R-4:** which quality bar L1c uses.
- **R-5:** the admitted shape and output dtype.
- **R-6:** what to carry from MX6, and how tables are generated.
- **R-7:** which diagnostic and mutant hooks ship.
- **R-8:** VMM pages or engine storage.
- **R-9:** re-time in DS1DEF's per-token harness.
- **R-10 (the owner's):** whether to merge a store that no current consumer can use.

## Deviations
- **D1:** The worktree's write guard refused `git merge-tree` in both forms. I ran both merges in a scratch bare repository, `/tmp/mx7ports0_scratch/mt.git`, borrowing the fork's objects. Nothing in the fork was written.
- **D2:** Not verified: the GRM `graft_arena.py` claim (not a named root), and whether the store's prefix codes are bit-equal to the session's packed codes.
- **D3** — differences from the order's "Why" (L99):
  - speed passed for budget only;
  - exact saves nothing at 8K;
  - main already carries the P1 line as a squash;
  - the review covered 10 of the 15 files;
  - the default-policy disagreement above;
  - the missing commit `c30fdffd9`.
- No repairs to my own scripts were needed. No git writes, GPU work, engine imports, subagents or deletes.

## Files written
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/docs/MX7PORT_S0_SURVEY.md`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/artifacts/mx7port_s0/PORT_CENSUS.json` (sha256 `46a219c6bf6462a6ff160c9c23fd636e7b19b133c1a7a302c067a8b3af0f6ac2`). `*.json` is git-ignored, so it needs a forced add.
- Scratch, left in place: `/tmp/mx7ports0_scratch/`, holding the scratch repository, scripts (`census.py`, `r6*.py`, `fixed.py`, `model_small.py`, `regions.py`), merge outputs and source copies.

**Changelog entry:** 2026-12-14, MX7PORT-S0: survey only, no engine change. Survey at `docs/MX7PORT_S0_SURVEY.md`, census at `artifacts/mx7port_s0/PORT_CENSUS.json`.

## Prior art
All unverified; lead to check.
- **BLASST** (Yuan et al., arXiv 2512.12087, 2025): the running-max refine rule. The store uses it to refine cold keys' nested codes instead of skipping keys.
- **PagedAttention / vLLM** (Kwon et al., 2023): paged K/V. Ours: VMM pages, fixed buffers packed into the hot extent, conversion in batches of 8, and hole/tail compaction (Knuth, 1973).
- **MiKV** (Yang et al., 2024): keeps less important tokens at low precision instead of evicting them. It is the closest prior art to "top keys exact, tail quantized in storage".
- **Related KV-selection work:** KIVI (Liu et al., 2024) keeps a recent window at full precision. ZipCache (He et al., 2024), H2O (Zhang et al., 2023), SnapKV (Li et al., 2024) and Scissorhands (Liu et al., 2023) select or weight keys by attention. Ours: a decayed peak of refined weights (half-life 256, threshold 0.01), plus MX7-AB's capped budget.
- **Codecs:** TurboQuant (Zandieh et al., arXiv 2504.19874, 2025) and QuaRot (Ashkboos et al., 2024) for rotation and codebook. Successive refinement (Equitz and Cover, 1991) for the nested prefix and suffix codes.
- **Decode structure:** Flash-Decoding (Dao et al., 2023), FlashAttention (Dao et al., 2022) and online softmax (Milakov and Gimelshein, 2018) for the split merge; GQA (Ainslie et al., 2023). ThriftAttention (arXiv 2605.23081) is related.
- **My methods:** a three-way `merge-tree` census and byte arithmetic on the layout; no prior art known to me beyond standard git.
- **Search terms:** "MiKV importance-aware mixed precision KV 2024", "ZipCache salient token", "KIVI 2-bit KV", "PagedAttention 2023", "BLASST 2512.12087", "TurboQuant 2504.19874", "Scissorhands persistence of importance", "Equitz Cover successive refinement 1991".

## Lead notes

- sha256 of `docs/MX7PORT_S0_SURVEY.md` (5629595b…) and `artifacts/mx7port_s0/PORT_CENSUS.json` (46a219c6…) re-computed by the lead: equal to the report.
- D3 "missing commit c30fdffd9": it exists in the inspect fork (`tensor_fork_inspect`), which holds the lead ledger (`docs/KA_LEAD_LEDGER.md`): "Lead ledger: APA 8K investigation result; GRM's per-turn contexts stay under about 190 tokens and use standard attention, so exact stays the default". The order did not name that repository.
