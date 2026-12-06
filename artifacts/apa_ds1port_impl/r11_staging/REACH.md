# A13.1 reach table

Sources: the Python callers (`GPU.distinct`, `append_rows.run`, `SPLayer.forward`, `Runner.prefill`, `DS1_GPU_RUNNER.logits`), the r10 comparison receipts `gpu/MD1-r10` to `gpu/MD5-r10`, `gpu/MD6-r10/MD6-append.json`, `lead/r10_queue/R10_VERDICT.json` and `MD6_SEGV_CORES.json`. No native source was opened. The MD6 call census was printed by running Python on the sealed configuration ([host/reach.py](host/reach.py) -> [REACH_MD6.json](REACH_MD6.json)).

## MD1 to MD5 (distinct line, `GPU.distinct`, registered exit 1)

The compact reference calls pass compact slices: `kc=k.slice(2,0,S)` and `vc=v.slice(2,0,S)` (capacity S), `vic,vsc` quantized from `vc` (capacity S), and `wc.packed` whose codes have capacity `cc=S+384` (`GPU.py:53-66,78,86`). The pitched candidate passes the full buffers with capacities `ck=S+512`, `cv=S+320`, `ci=S+192`, `cs=S+off[3]` and the same code capacity `cc` (`GPU.py:79,87`). A mutation that swaps or substitutes two strides or capacities reaches the compact call only where the two compact operands differ in capacity.

| Mutant | Mutation (BUILD_MDn.json) | Calls it changes | Compact reference reached (shapes) | r10 `B_compact` false | Killing check | r10 exit | r11 killed set (G2) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MD1 | EB4 `k_row_stride`/`v_row_stride` swapped | `apa_eb4_pitched` (ck != cv) | no: `kc`, `vc` both capacity S | 0 of 66 | distinct kill, `B2_H4_KV1_S257` field differs from B | 1 | 1 field, equals r10's rule |
| MD2 | EB4 VI offset uses the V pitch | `apa_eb4_pitched` (ci != cv) | no: `vic`, `vc` both capacity S, width 128 | 0 of 66 | as MD1 | 1 | 1 field, equals r10's rule |
| MD3 | EB4 scale offset derives pitch from V | `apa_eb4_pitched` (cs != cv/128) | no: `vsc` capacity S equals `vc` pitch / 128 | 0 of 66 | as MD1 | 1 | 1 field, equals r10's rule |
| MD4 | EB4 code capacity read from `k` not `codes` | `apa_eb4_pitched` (ck != cc) and `apa_eb4` compact (S != cc) | yes: `kc` capacity S, `wc` codes capacity S+384 | 10 of 66, all `B2_H4_KV1_S257/EB4/*`, each with mismatches > 0 | A13.2 rule: B_compact-false fields must also differ from B; killed = mismatches > 0 | 2 (old `assert all B_compact`) | 10 fields (r10's rule would assert) |
| MD5 | packed last-row offset uses compact stride | `append_pitched` pack at j == S-1 (k_row_stride != S*D) | no by the receipt; shapes alone do not settle it (the compact `wc.append(k.slice(2,0,n))` passes a view of the same pitched buffer, and whether the compact pack uses this offset is native-only) | 0 of 66 | as MD1 | 1 | 28 fields, equals r10's rule |

Only `B=2, KV=1` fields can show a stride or capacity defect (head offset `bh>0`); the `B1_H2_KV1_S513` geometry has `bh=0` only, which is why every killed field of every mutant is `B2_H4_KV1_S257/*`.

## MD6 (new mutation, A13.3): `copy_rows(k,rows,start>0?start-1:start)`

Every K copy with `start > 0` writes its rows from `start-1` (overwriting the previous last row, leaving the newest row as it was); `start == 0` copies as P. The mutation is in the engine's `append_pitched` K copy only.

- **25 logit lines** ([MD6_LOGIT_CONFIG.tsv](MD6_LOGIT_CONFIG.tsv), every call in [MD6_APPEND_REACH.tsv](MD6_APPEND_REACH.tsv)): P's SP arm calls `append_pitched` once per pitched layer (layers 1 to 27 on Qwen3-1.7B, 1 to 35 on Qwen3-4B; layer 0 is exact) for each prefill chunk (`apa_ab1_arms.py:322`, chunks from `Runner.prefill`, 2,048 rows, the 7,936 window ending in 1,792) and for each decode step (`apa_ab1_arms.py:349`, one row at S0..S0+N-1). The first prefill chunk (start 0) is unchanged; every later chunk and every decode call is changed: 176,875 changed calls and 771 unchanged over the 25 lines. Lines with S0 = 2,048 have one prefill chunk, so only their decode calls change. Killing check: full-width teacher-forced logit mismatch (`DS1_GPU_RUNNER.py:293` returns the equality, `apa_ds1port_step.py:116-119` writes `mutation-mismatch.json` and returns 1). r10 (old MD6, start-1 at start 0): 12 lines raised `cudaErrorInvalidValue` through `append_pitched`, 13 ended on SIGSEGV inside `cudaMemcpy2DAsync`; none reached the comparison.
- **`append-rows` line** (`append_rows.py`): the host-row refusal at start 60 (refused before any copy; r10 asserted unchanged state), four suffix copies at starts 60, 63, 64, 67 with 3, 1, 3, 1 rows (all start > 0, so the new mutation writes 59..61, 62, 63..65, 66, exactly as the old one), and the external-revision refusal at 68. Killing check: K field differs from B (`append_rows.py:136`). r10 exit 1 with K, codes and scales differences in all four steps; r11 behaviour is the same call by call.
