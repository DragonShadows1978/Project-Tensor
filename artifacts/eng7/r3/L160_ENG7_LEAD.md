# ENG7-PX: lead L160 re-run on the lead's commit 8ffb84047 (2026-12-01 13:3x-13:4x)

With the round's own helpers (lead drivers `eng7_l160.sh`, `eng7_l160_gates.sh`):
- `scripts/eng7_build.py L160 8ffb84047`: archived the commit, checked its product sources and G1 test against the P
  receipt (48 sources), and built it. Module sha256 `19c54d7164a7…` (`BUILD_L160_8ffb84047e69.json`).
- `scripts/eng7_cpu_gate.py L160_8ffb84047e69 G1`: 12 passed (`G1_L160_8ffb84047e69.json`).
- `scripts/eng7_cpu_gate.py L160_8ffb84047e69 G4`: 5,867 IDs (3,032 passed, 2,253 failed, 567 skipped, 15 errors),
  **0 differences from the seat's P record and 0 from Build B** (`G4_L160_8ffb84047e69_CPU.json`).
The first gate call named the arm `L160`; the build had registered it as `L160_8ffb84047e69`. That was corrected and
the gates re-run.

**Verdict: L160 PASS.**
