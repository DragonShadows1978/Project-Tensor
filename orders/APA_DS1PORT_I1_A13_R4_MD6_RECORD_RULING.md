# APA-DS1PORT-I1 Amendment 13, round 4: lead ruling on round 3's G4 stop (`G0_SOURCES.json` `mutants.MD6.new` takes A13.2's string); re-seal r11 and re-run G4 and G5 (Claude seat; no GPU)

Amends: `orders/APA_DS1PORT_I1_A13_MUTANT_REREGISTRATION.md` (`61214bccc`) and
`orders/APA_DS1PORT_I1_A13_R2_CARRY_RULING.md` (`a5ea982de`). Round 3 (Claude seat, records and report committed in
`9d7d8666e`) passed every gate except G4. G4's `verify()` stopped at `apa_ds1port_seal.py:87`, as the round-2 ruling's
forbidden-configuration line made it. This file records the lead's ruling and is otherwise A13 and the round-2 ruling
unchanged. It is registered before the round starts and is immutable.

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port`,
limited as A13 states (`artifacts/apa_ds1port_impl/r11_staging/`, `tensor_cuda/build-ds1port/r11_staged/` and scratch
under `/tmp`). Edits to the staged payload, a scratch export, the re-seal and dry runs there are AUTHORIZED. No rebuild.

## Round 3's finding (verified by the lead)

- `verify()` builds `observed.mutants` from the `mutation` record of each `BUILD_*.json` (`apa_ds1port_seal.py:86`) and
  asserts that `observed` equals `G0_SOURCES.json` (`:87`).
- Live `G0_SOURCES.json` holds `mutants.MD6.new` = `copy_rows(k,rows,start-1);`. A13.2 registers
  `copy_rows(k,rows,start>0?start-1:start);`, and the staged `BUILD_MD6.json` records it. So `mutants.MD6.new` has to
  change with `builds.MD6.module`.
- Readers of `G0_SOURCES.json`, from a grep of `scripts/` at `1d4a50ba0`:
  - `apa_ds1port_step.py:40` (`check_seal()`: `auxiliary`, `patch_file`, `patch`, `builds`);
  - `apa_ds1port_score.py:56` (`builds`);
  - `apa_ds1port_seal.py:87` (`verify()`: the whole map);
  - `apa_ds1port_seal.py:194` (pinned as a `cpu_receipts` entry);
  - `apa_ds1port_seal.py:252` (the A7 reseal record: `builds`, `auxiliary`, `source_count`).
  Only `verify()` reads `mutants`. No line, score or `check_seal()` reads it.

## Lead ruling

- **`G0_SOURCES.json` changes on exactly two keys:**
  - `builds.MD6.module`: `0d2078ed…` to `ad4b766852ec5c3f90448bc5d03a24075084ecc15dabc72334075cc9a2103f5f` (round 3);
  - `mutants.MD6.new`: `copy_rows(k,rows,start-1);` to `copy_rows(k,rows,start>0?start-1:start);`.
  Each is a text substitution; every other byte stays identical to live (`5eff04f5…`).
- **Re-seal.** Run `reseal_r11` from the r10 manifest (`d149f2e2`) in a fresh scratch export with the final payload.
  Round 3's seal `6819927a…` is superseded; nothing from it is applied.
- **Unchanged from round 3, asserted by sha256:** the three payload scripts, `BUILD_MD6.json` and the staged MD6 tree.
- **H1 and H2 are not re-run by the seat.** The final seal differs from round 3's only in `G0_SOURCES.json`'s bytes and
  its pin, and no line reads `mutants`. Round 3's H1 and H2 stand for the seat's part. The lead's L160 runs H2, G2 and
  H1 on a git archive of the applied commit under the final seal before any GPU line, as A13's acceptance already
  requires.
- **Round 3's files.** Before writing, move every round-3 file this round replaces, name unchanged, into
  `artifacts/apa_ds1port_impl/r11_staging/round3/` (move, never delete). List each with its sha256 in your ledger.
- **Lead order fault:** the round-2 ruling named `builds.MD6.module` as the only change. It did not census the keys of
  `G0_SOURCES.json` that derive from the MD6 mutation record. Cost: one gate stop and this round.

## Work

1. Record `git rev-parse HEAD`, the live seal pins (`LIVE_BEFORE` form) and `git status --porcelain --ignored`.
   Check that the payload scripts, `BUILD_MD6.json` and the staged MD6 tree match round 3's records.
2. Move round 3's replaced files into `round3/`, as above.
3. Write the payload `G0_SOURCES.json` from live by the two substitutions. Show the key-level diff (exactly the two
   keys) and the before and after sha256.
4. In a fresh scratch export with the payload applied, run `reseal_r11` from the r10 manifest. Then run
   `--verify-only` (G4) and `--check-seal`. Then run the 31 dry runs and the carried-list check (G5).
5. Re-stage the manifest, sidecar, `APPLIED.sha256`, `RERUN.tsv`, `CARRIED.tsv`, `DRY_RUNS.jsonl`,
   `G5_CARRIED_AND_DRY.json` and `G0_SOURCES_DIFF.json`. Rewrite `APPLY_R11.md` for the final seal, without the open
   conflict section.
6. G3/G6 status audit, as round 3.

## Gates

- **G4:** `apa_ds1port_seal.py --verify-only` passes on the staged tree, with A13.3's record checks as round 3.
- **G5:** as A13: 31 of 31 re-run lines dry-run to exit 78; the 469 carried lines hold their registered exits.
- **G0:** the key-level diff of `G0_SOURCES.json` against live is exactly `builds.MD6.module` and `mutants.MD6.new`.
- **G3/G6:** as A13 with the round-2 payload list; the live seal files, every file they hash, every live build tree
  and `gpu/` are byte-identical start and end.

**Registered acceptance.** As A13: the lead applies r11 and its L160 (H2, G2, H1 on the applied commit) passes; every
r11 re-run line exits 1 on the GPU with its `mutation-mismatch.json`.

## Mechanism & scope

- **Measures:** as A13: whether each DS1 mutant is killed by the check it is registered against.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port/orders/APA_DS1PORT_I1_A13_MUTANT_REREGISTRATION.md`
- **Exercises:** the `G0_SOURCES.json` update, the r11 re-seal, `verify()` and the dry runs.
- **Does not cover:** as A13; H1 and H2 on the final seal (the lead's L160).
- **Operand census:** A13.1, as A13.
- **Baseline isolation:** as A13: main `7a21f68e` is Build B; P and MD1 to MD5 build trees are reused unchanged; MD6 is
  round 3's staged tree, not rebuilt.
- **Required evidence:** `G0_SOURCES.json`'s before and after sha256 and its key-level diff; the r11 manifest and sidecar
  digests; `--verify-only` and `--check-seal` output; the 31 dry-run exits; the carried list; the moved round-3 files
  with sha256; live seal hashes before and after; the status audit.
- **Forbidden configuration:**
  - any change to `G0_SOURCES.json` other than the two keys;
  - any change to the payload scripts, `BUILD_MD6.json` or the staged MD6 tree;
  - re-running or re-sealing a base line;
  - deleting a round-3 file;
  - executing `APPLY_R11.md`;
  - A13's list otherwise.

## Registration checklist (order-lint)

- **L56:** as A13 (the lead's re-registration under A12's closing clause; no repair allowance).
- **L59:** the registration is this file's commit; the start record is `r11_staging/DISPATCH_HEAD_R4.txt`, written
  first (a Claude seat has no `SHIM-RUN` line).
- **L99:** the ruling's premises, each checked by the lead before sealing:
  - `verify()` derives `mutants` from the build records (`apa_ds1port_seal.py:86`) and compares the whole map (`:87`);
  - live `G0_SOURCES.json` `mutants.MD6.new` is `copy_rows(k,rows,start-1);` (lead read, `json.load`);
  - only `verify()` reads `mutants` (the census above);
  - round 3's diagnostic shows `verify()` passing with that one value changed (`r11_staging/VERIFY_R11_DIAGNOSIS.log`).
- **L01:** as A13 (versions appended to `r11_staging/preflight_L01_A5.txt`).
- **L09:** identity: `G0_SOURCES.json` after equals live on every key except the two. clock files none:
  `G0_SOURCES.json` holds no clock value. per-run ids none: excluded; null pair live `G0_SOURCES.json` vs itself ->
  pass (round 3's `G0_SOURCES_DIFF.json` method).
- **L16:** the cheapest passes, and what excludes each:
  - change only `mutants.MD6.new` and leave the module pin. Excluded: `check_seal()` fails on the MD6 module, and G5's
    dry runs stop;
  - re-seal without updating `G0_SOURCES.json`. Excluded: `verify()` fails at `:87` (round 3's receipt);
  - skip the re-seal and reuse round 3's manifest. Excluded: its `G0_SOURCES.json` pin no longer matches, so
    `check_seal()` fails.
- **L41:** as A13 (A13.1's reach table, unchanged).
- **L118:** consumers of what this round changes: the five readers of `G0_SOURCES.json` above; only `verify()` reads the
  changed `mutants` key.
- **All other lessons:** as answered in A13, unchanged.

## Rules

As A13. Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. NO git writes. NO
subagents. No background waits. No deletes (`/tmp` is exempt). No GPU. No walks of `/` or `/mnt`. RED honesty. Lean
code. Prior Art Directive applies. Ceiling: 2 hours.

## Done

Your final message is the report: the G0 diff and sha256; the r11 manifest and sidecar digests; G4's `--verify-only`
and `--check-seal` output; G5's dry-run exits and carried list; the moved round-3 files with sha256; live seal hashes
before and after; every file you created (`git status --porcelain -uall`); deviations, prior art and the CHANGELOG
entry.
