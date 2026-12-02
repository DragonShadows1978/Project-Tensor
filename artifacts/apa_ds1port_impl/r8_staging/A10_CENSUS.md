# A10 collection census

[A10_CENSUS.tsv](A10_CENSUS.tsv) has one row for each of the 245 original suite lines and the new split line. The outside path column names test inputs that determine the collected node IDs. Standard Python and library imports and the CUDA visibility guard are part of the execution environment. [Collection audit summary and source hashes](A10_CENSUS_META.json)

| r7 result | Shards | Evidence |
| --- | ---: | --- |
| Sealed IDs matched | 213 | B and P receipts include exactly the selected IDs. The worker's selector checks the full file ID set before selecting. |
| Sealed IDs differed | 3 | B collected all 128 LSTM IDs. The old full catalogue has 117. The 12 real fixture IDs replace one `[NOTSET]`. The B collection assertion stopped each line before the P worker. |
| Collection unobserved in r7 | 29 | B failed opening `/dev/null` before recording pytest output. A9 H2 matched selected IDs for 22 on both builds and reached the registered collection skip for seven. |

The differing rows are `suite-021-01`, `suite-021-02` and `suite-021-03`. All depend on `/mnt/ForgeRealm/Project-Voice/artifacts/p1t/fixtures/manifest.json`. The module reads the file at `tc_signal/tests/test_lstm.py:160-169`, generates parameter IDs at line 182, and gets the fixture path and pin from `tc_signal/tests/tcs_lstm_census.py:87-89`. The new `suite-021-04` has this same dependency and uses the full list from the three original B receipts. [Ordered lists](A10_G1_IDS.json)

The 29 r7 failures are individually named with their logs in the TSV. Their tested code was checked for parameterization data reads. Examples from the wider execution-path census include the following.

- The five `tc_signal` fix modules refer to the external pybind11 include directory at `test_fix2_findings.py:50-51`, `test_fix3_findings.py:43-44`, `test_fix6_findings.py:51-52`, `test_fix7_findings.py:58-59` and `test_fix8_findings.py:52-53`. Their compiler calls run in fixtures or tests. The path's contents do not generate collection IDs.
- SP3 and SP4G use external registration, adapter and model data from test bodies and fixtures. For example, `tensor_cuda/tests/test_apa_sp4g.py:28-30,92-94,245-246` reads the SP2 registration and Gemma adapter in tests. Its import-time dynamic module loader at lines 21-23 reads from the export. The A2–A7 tests likewise load their dynamic modules from the export. The earlier A9 H2 rows collected these modules on both builds.
- `tc_signal/tests/tcs_census.py:7-9` and `tc_signal/tests/m4_census.py:11-13` cite Voice inputs for frozen shape values. Their collection parameters use literal census rows.
- `tensor_cuda/tests/test_apa_p1f1_cpu.py:30-31,326-327` names the external nonpacked module and checks it in a test body. `scripts/apa_ds1port_test_inputs.py:102-111` maps the Voice BP1 inputs for BWD-R1 execution. These paths do not generate IDs.

The real B host audit covered all 118 targets with CUDA hidden and matched the r7 full-file list for each of its 105 collected files. Static review covered the 13 no-device skips. The census records no additional observed ID differences. The 29 pre-collection failures still lack r7 device collection observations.
