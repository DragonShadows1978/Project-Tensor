# APA-DS1PORT-I1 ledger

- Start record in logs/apa_ds1port_impl_r1.log, line 10, SHIM-RUN 20261201T123344Z-54387. Branch apa-ds1port, order 7b74225b4. Read the house-rules mirror, production AGENTS.md and the sealed registration.
- Source verification. The four registration prefixes matched. All seven explicitly listed product paths matched the B blob hashes in HEAD and on disk. PREFLIGHT.json records the full hashes. Initial free space was 87 GiB on ForgeRealm and 66 GiB on /tmp.
- C4 source trace. Checked both pybind entries, the prepare and pack launchers, NDArray construction, Storage allocation, data_ptr, pool setup and the launch status check. Only EB3 and EB4 implement switch and restore among those four compact entries.
- Mechanism check. Parsed the two pinned A7 call expressions and the corresponding B function signatures. Python inspect.Signature.bind rejected both before engine execution. Receipt in PREFLIGHT.json. Checked exact-K object identity and timing-loop source separately.
- House rules §3 stop before builds or gates. Awaiting a harness amendment and the C4 decision. Instrument versions and wrapper status in INSTRUMENTS.log.
- Prior art. Project-Tensor DS1 and P1 (2026) are the source contracts. This seat performed a source and signature check and introduced no algorithm or optimization.
