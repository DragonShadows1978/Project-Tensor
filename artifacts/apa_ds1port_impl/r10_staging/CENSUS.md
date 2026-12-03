# A12 append census

The registered grep returned 75 hits. [L166_GREP.txt](L166_GREP.txt) records every matching line. [L118_CENSUS.tsv](L118_CENSUS.tsv) classifies each hit against the dispatch tree. The earlier A11 route census and H1 cover the standalone witnesses and the model entry groups. G-scripts (the seal and GPU dry run) hash or route these paths. They do not call the engine. H2 executes each route through the no-device barrier. H1 executes the CPU preparation. G2 feeds the model call sequence into the row observer and the quoted runner receipt code.

G reaches line 322 of `apa_ab1_arms.py` on P pitched SP and SP-tk8. Only the logit observer encloses prefill. The replay census produces scoped copy or timing records after prefill. For example, `gpu/copy-q17-2048-r9/P-SP-copy.json` has 64 records starting at position 2056 and 27 row-write entries per record, each 2,048 bytes. Replay's decode-only calls retain that receipt. The two P probes take G during prefill and use the A11 probe evidence. The 32K copy-memory diagnostic uses the B SP-tk8 route only. The changed sealed append module is a dependency of copy, copy-memory, speed, append-rows and logits. The seal/step changes implement r10 publication and folder routing.

| Mutant | Registered killing check | G reach | H reach |
| --- | --- | --- | --- |
| MD1 | Distinct EB4 K/V pitch swap. `GPU.distinct` at `B2_H4_KV1_S257` plus the `apa_ds1port_step.py` distinct worker requires B/compact equality and a P-pair mismatch. Exit 1. | Standalone witness. | `observe` is outside this route. |
| MD2 | Distinct EB4 VI offset uses the V pitch. Same distinct full-width oracle and exit 1. | Standalone witness. | `observe` is outside this route. |
| MD3 | Distinct EB4 scale offset derives pitch from V. Same distinct full-width oracle and exit 1. | Standalone witness. | `observe` is outside this route. |
| MD4 | Distinct EB4 code capacity derives from K rather than codes. Same distinct full-width oracle and exit 1. | Standalone witness. | `observe` is outside this route. |
| MD5 | Distinct last visible K row uses compact stride. Same distinct full-width oracle and exit 1. | Standalone witness. | `observe` is outside this route. |
| MD6 append-rows | `append_rows.run` compares full-width K, V, codes and scales against B. A K mismatch makes the worker exit 1. | Standalone 60→63→64→67→68 suffix witness, with first write at row 60. | Same `run()` and oracle. |
| MD6 logits, 25 lines | `apa_ds1port_step.py:116–119` returns 1 on full-width teacher-forced logit mismatch. A12 also registers exit 2 with a CUDA error traceback through `append_pitched`. Manifest expected exit stays 1. | `BUILD_MD6.json` changes `copy_rows(k,rows,start)` to `start-1`. G reaches this copy on every prefill chunk beginning at start zero instead of first reaching it at decode transition. | The prefill call is now checked by H. An engine exception propagates. Decode-only receipt checks then apply if the engine completes. |

Source evidence for the mutant mutations is `BUILD_MD1.json` through `BUILD_MD6.json`. The exit rules are in the step and the A12 registration. The r9 P failure in `gpu/logit-cell-q17-2048-r9/P-logit-cell.log:68` ends in `AssertionError` at the r9 observer's one-row assertion. The r9 runner records all 25 logit exits as 2, with the mutant group held back.
