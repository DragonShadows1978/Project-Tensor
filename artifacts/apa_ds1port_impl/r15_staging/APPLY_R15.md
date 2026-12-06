# APA-DS1PORT r15 handoff

**HOLD. G4 failed under the registered pin rules.** The candidate manifest is `57e911cb7386ad13c68ee6cb7b048ef00ea873caf532fd99fa73aab23c65cc61`. Keep r14 installed in the worktree pending the lead's ruling. [G4_CHECK_SEAL.log](G4_CHECK_SEAL.log) · [G4_PIN_CONFLICT.json](G4_PIN_CONFLICT.json)

## Reproduce the result in the retained scratch copy

```bash
cd /tmp/ds1port_r15_scratch/reseal
env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 timeout 1800 nice -n 19 \
  python3 -B -P scripts/apa_ds1port_seal.py --check-seal
```

The candidate exits 1 on the r14 pin for the replaced `G0_SOURCES.json`. The two replacement build records have the same conflict. The applied hash list identifies the seven candidate files in the scratch copy, and the patch replays at fuzz zero. [APPLIED.sha256](APPLIED.sha256) · [APPLIED_CHECK.log](APPLIED_CHECK.log) · [PATCH_REPLAY.log](PATCH_REPLAY.log)

The next registration needs to resolve the three receipt pins, the inherited verifier's arm paths and baseline checks, H1's former P binding, and the synthetic fixture's tri-cell coverage. [REPORT.md](REPORT.md)
