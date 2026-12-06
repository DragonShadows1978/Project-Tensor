# APA-DS1PORT-I1 A15 round 4 report

**GREEN for the seat.** R4.1 passed at entry and closeout. G8 and all 462 dry runs passed on the pinned round 2 candidate. The lead owns r15 apply, L160 on the applied archive including H1 and H2, and the GPU run required for round acceptance.

| Gate | Evidence class | Result |
|---|---|---|
| R4.1 | SHA-256 verification | Both pinned files and all 12 payload digests matched at entry and closeout. [Entry](R4_1_ENTRY.json) · [Closeout](R4_1_CLOSEOUT.json) |
| G8 tri null | Synthetic scorer test | Ten cells passed, with 36 blocks per cell. A2/A1 and both null upper bounds were exactly 1.000 in each cell. [G8 receipt](G8_SCORER_SYNTH.json) |
| G8 tri P/B | Synthetic scorer test | Ten cells passed with P/B exactly 1.000 and P/B upper 95% bounds of 1.000422 to 1.003382. The scorer consumed all 360 P records, checking their merged P digest from the staged source map. [G8 receipt](G8_SCORER_SYNTH.json) · [Receipt verification](CLOSEOUT_VERIFICATION.json) |
| G8 speed | Synthetic scorer test | The q17/2048 cell scored 12 blocks with SP/flash 1.500 and SP-tk8/flash 1.250. The other four speed cells were unscored as expected. The speed scorer reads zero module digests. [G8 receipt](G8_SCORER_SYNTH.json) · [Speed scorer](../../../../scripts/apa_ds1port_score.py#L21) |
| Dry runs | Runner dry-run gate | All 42 correctness, 60 speed and 360 tri lines exited 78 with `FORGE_GPU_DRY_RUN=1`. Every emitted worker argv exactly matched the sealed command including its `-r15` output. The runner returned before lease acquisition. [Per-line receipt](DRY_RUNS.jsonl) · [Summary](DRY_RUNS_SUMMARY.json) |

G8 used a scratch copy of the scorer's complete seal inputs, with round 2's payload overlaid and the manifest's absolute token input read at its pinned path. The fixture generator selected q17/2048 for the speed cell and swapped adjacent P times within each tri cell. Each P value differs from that block's B value while the arithmetic means remain equal. The generator wrote P records only after all null cells passed. Scratch files remain under `/tmp/ds1port_r15d_scratch/`. [Copy inventory](SCRATCH_COPY.jsonl) · [Fixture generator](g8_scorer_fixture.py)

The initial read-only discovery calls omitted the timeout wrapper. A shim marker search also caught echoed lines, and the first helper-writing command failed to parse with `syntax error near unexpected token '('`. Subsequent setup and gates used the timeout wrapper, and the ledger records the corrected marker and helper command. The gate results required zero harness repairs. [Ledger](LEDGER_A15R4.md)

## Prior art

NIST FIPS 180-4 (2015) supplies SHA-256. Project-Tensor DS1PORT A14 round 2 and A15 (2026) supply the scorer schema, seal checks and registered gates. The fixture adds constructed r15 records and specific block values. The existing scorer cites Efron and Tibshirani's paired bootstrap (1993) and A14's adaptation of Schuirmann's equivalence bounds (1987). Unverified — lead to check “Efron Tibshirani An Introduction to the Bootstrap 1993” and “Schuirmann two one-sided tests equivalence 1987”. System-Claude's GW3/L79 (2026) supplies the dry-run contract, and the driver checks the returned argv against the sealed lists. [Candidate checker](check_candidate.py) · [Scorer](../../../../scripts/apa_ds1port_score.py) · [Dry-run driver](dry_runs.py)
