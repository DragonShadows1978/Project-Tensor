# TV1 round 2 F3: lead L160 re-run on the lead's commit 4a69057cf (2026-12-01 11:0x)

`git archive 4a69057cf` exported with the commit's own `scripts/tv1r2_f1_export.py --arm after`, then the committed
replay scripts run against that export (lead driver `tv1_f3_l160.sh`, kept in the lead's scratch):
- `scripts/tv1r2_f3_replay_collections.py <export> <scratch> F3 --g4 artifacts/tv1r2/f2/G4_F2.json`
  (`GR_COLLECTIONS_LEAD.txt`):
  - P1 exit 0: G3 passes on F2's real receipts.
  - P4: the real receipts pass on the CPU and GPU compare. The removed root-default ID is rejected
    (`missing_default: 1`) and the dropped shard ID is rejected (`unexpected: 3`), on both.
  - P5: the real G4 receipt passes. The off-list origin error is rejected, both isolated and coherent.
- `scripts/tv1r2_f3_replay_mutants.py <export> <scratch> G1_LEAD_4a69057cf.json F3` (`GR_P10_LEAD.txt`): **49 of 49
  killed**.

**Verdict: L160 PASS.** The lead's commit reproduces the seat's GR results. Home paths in the copied transcripts are
written as `$HOME`.
