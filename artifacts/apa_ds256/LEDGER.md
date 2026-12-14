# APA DS256 ledger

- 2026-12-14 · Read the supplied House Rules, AGENTS.md, DS1DEF session,
  SPQ1 preparation and EB3 selector. Base 6b5c257a. Created the authorized
  BlackOrchardLabs fork and branch apa/decode-width-256. No upstream edits.
  Acting as PR lead for the requested commits. No subagents.
- Source inspection: D128 is fixed in the public wrapper, cache allocator,
  prepare shared storage, and EB3 launch templates. A shape-only change
  would be wrong. Prior art: Project-Tensor DS1DEF, SPQ1, EB3 (2026),
  TurboQuant (Zandieh et al., 2025) for normalized rotation and Lloyd-Max
  codes as implemented here, Flash-Decoding (2023) for chunk reduction.
  Our work is a D256 adaptation. No new selection or quantization rule.
