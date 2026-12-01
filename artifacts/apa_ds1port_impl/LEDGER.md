# APA-DS1PORT-I1 ledger

- Start record in logs/apa_ds1port_impl_r1.log, line 10, SHIM-RUN 20261201T123344Z-54387. Branch apa-ds1port, order 7b74225b4. Read the house-rules mirror, production AGENTS.md and the sealed registration.
- Source verification. The four registration prefixes matched. All seven explicitly listed product paths matched the B blob hashes in HEAD and on disk. PREFLIGHT.json records the full hashes. Initial free space was 87 GiB on ForgeRealm and 66 GiB on /tmp.
- C4 source trace. Checked both pybind entries, the prepare and pack launchers, NDArray construction, Storage allocation, data_ptr, pool setup and the launch status check. Only EB3 and EB4 implement switch and restore among those four compact entries.
- Mechanism check. Parsed the two pinned A7 call expressions and the corresponding B function signatures. Python inspect.Signature.bind rejected both before engine execution. Receipt in PREFLIGHT.json. Checked exact-K object identity and timing-loop source separately.
- House rules §3 stop before builds or gates. Awaiting a harness amendment and the C4 decision. Instrument versions and wrapper status in INSTRUMENTS.log.
- Prior art. Project-Tensor DS1 and P1 (2026) are the source contracts. This seat performed a source and signature check and introduced no algorithm or optimization.

## Amendment 1

- SHIM-RUN 20261201T124336Z-89658, registration d2304d40d4fc. Read the order, prior mechanism report, ruling amendment, draft, contracts, DS1 executables and main API/guards. Verified four registration hashes and seven unchanged product sources against B, and the 18 source/dependency hashes against DS1 and disk. Receipts in BINDING_A1.json and COPY_DEPS.json.
- CPU source preflight. Ran the scratch Python audit under timeout with CUDA visibility empty. Used AST-derived Python signatures and pybind declarations. Counted 142 rows over 141 sites. Both A6 compact EB controls reject valid_rows. The old dump branch rejects valid_rows. The other branch binds positionally but supplies an ApaSpq1Workspace to py::tuple. Applied tuple() to an uninitialized instance of the extracted original class and recorded its TypeError. EB2b's amended keyword shape binds.
- C1 source trace. The original A7b dtype fixture passes the table rotation into the rotated-row slot, conflicting with main's shape refusal. Checked the shapes and the historical device messages. Also recorded the zero-span prepare projection and missing explicit G2 carry.
- House rules §3 stop before product or executable edits and all gates. No build, repair, dry-run or device execution. JSON files are evidence for the preflight only. Source and stage reach on strict P entries remain unscored.
- Prior art. PEP 362 (2006) provides inspect.Signature.bind. Project-Tensor DS1 A6/A7/A7b and P1 (2026) provide the source traces and historical assertions. No product algorithm introduced.
