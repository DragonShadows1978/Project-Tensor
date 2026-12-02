# TV1-R2-REV2 commands and verbatim outputs

Each command below ran separately under the following shell prefix. Commands that run pytest use a private scratch directory. The complete source for each command is beside its output.

```sh
timeout 1800 nice -n 19 env CUDA_VISIBLE_DEVICES= TMPDIR=/tmp/tv1rev2_scratch PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
```

The export paths and several probe directories are write-once. These are the commands of record for the registered run.

## export

```sh
bash artifacts/tv1rev2/probes/export.sh
```

```text
e2768ea55 e2768ea552791ede152e5659652ed3c15ece8b2c export=/tmp/tv1rev2_e2768ea55
7a21f68e 7a21f68e4509134ca301b625756552aabedeed85 export=/tmp/tv1rev2_7a21f68e
```

## audit

```sh
bash artifacts/tv1rev2/probes/audit.sh
```

```text
archive entries identical to lead inventory: 34192
registered audit exit=1
strace: test_ptrace_get_syscall_info: PTRACE_TRACEME: Operation not permitted
strace: ptrace(PTRACE_TRACEME, ...): Operation not permitted
strace: PTRACE_SETOPTIONS: Operation not permitted
strace: cleanup: waitpid(-1, __WALL): No child processes
FileNotFoundError: [Errno 2] No such file or directory: '/tmp/tv1rev2_scratch/audit/test_apa_p1f1_cpu/pytest.json'
```

## gates

```sh
python3 -B -P artifacts/tv1rev2/probes/gates.py
```

```text
lead G2: 22 runs, 374 outcomes, 6 empty runs
baseline runner exists: False
staged commit: 74d4c5273 patch: True shards: 71
amended moves missing from plan: 2
scoped G3 control: True
baseline call passed: True tensor_cuda/tests/test_apa_sp4g_a7.py::test_a7_deadline_inclusive_worker_and_outer
ordinary ID missing from default: True
no lab evidence: True
missing rewrite: True listed missing: True
rewrite teardown failed: True
returned diagnostic skipped for wrong product: True
unregistered failure replacing registered reason: True
allowed R9 absent skip: False
tracked file flags: 0
external control flags: 1
system non-runtime data flags: 0
split file operation flags: 0
altered source/sidecar-only validation: accepted
```

## fixtures

```sh
python3 -B -P artifacts/tv1rev2/probes/fixtures.py
```

```text
test_protocol2_wrong_stream_sha_red SKIP external pinned fixture absent: PROTOCOL-2 Hugging Face inputs
test_hf_snapshot_cpu_import_load_and_sliced_head SKIP external pinned fixture absent: MiniCPM3-4B Hugging Face snapshot
present manifest SHA-256: 6b20d0ea9be4a5fee9878ca07056218d7724bdb563a254e62ae94e8bb043cbf2
s                                                                        [100%]
=========================== short test summary info ============================
SKIPPED [1] test_lstm_slice.py:12: got empty parameter set for (case)
1 skipped in 0.02s
```

## collection

```sh
bash artifacts/tv1rev2/probes/collection.sh
```

```text
production exit=0
collected 71 collection errors 0
lab exit=0
collected 5 collection errors 0
artifacts/apa_sp4g/lab_test_test_apa_sp4g_a2.py::test_a2_rail_bookkeeping_distinguishes_observed_and_deferred
artifacts/apa_sp4g/lab_test_test_apa_sp4g_a7.py::test_a7_pool_on_before_load_and_june_flags
absent exit=0
collected 3 collection errors 0
test_protocol2_wrong_stream_sha_red[file_bytes] skipped Skipped: external pinned fixture absent: PROTOCOL-2 Hugging Face inputs
test_hf_snapshot_cpu_import_load_and_sliced_head skipped Skipped: external pinned fixture absent: MiniCPM3-4B Hugging Face snapshot
test_r9_non_packed_module_raises_clear_error_before_allocating skipped Skipped: TensorCUDA build product absent: non-packed module
```

## census

```sh
python3 -B -P artifacts/tv1rev2/probes/census.py
```

```text
changed files 29 complete source lines 9166
whole-file AST identical: test_apa_p1f2_cpu, test_apa_sp1_1, test_apa_sp1_reference, test_apa_sp3_a5, test_apa_sp3_a6, test_apa_sp4g, test_apa_sp4g_a4, test_apa_sp4g_a5, test_apa_spd1
intended rows 145 unique IDs 145 {'retire-to-lab': 50, 'rewrite': 30, 'return-to-suite': 45, 'parametrize-narrowed': 1, 'hardening': 13, 'message-only': 2, 'reason-change': 4}
exact baseline AST for moved IDs: 50 / 50
test_a2_rail_bookkeeping_distinguishes_observed_and_deferred main 58 lab 43 production None
test_a7_pool_on_before_load_and_june_flags main 256 lab 95 production None
amended G4 root: {'exit': 1, 'collected': 6616, 'lab_ids_in_root': [], 'moved_ids_in_root': [], 'errors': 93} passed: True
independent production-module imports in changed labs: ['artifacts/apa_sp4g/jobs_a4/lab_test_test_apa_sp4g_a5.py:20']
lead G2 test files 22 registered GPU after files 124
```

## default

```sh
bash artifacts/tv1rev2/probes/default.sh
```

```text
7a21f68e root exit=1
e2768ea55 root exit=1
7a21f68e root 1682 production 1282 root collection errors 164
e2768ea55 root 1623 production 1223 root collection errors 165
unexpected lost default IDs: ['tensor_cuda/tests/test_apa_sp1_host.py::test_flag_off_is_a_hard_opt_in_guard[01]', 'tensor_cuda/tests/test_apa_sp1_host.py::test_flag_off_is_a_hard_opt_in_guard[0]', 'tensor_cuda/tests/test_apa_sp1_host.py::test_flag_off_is_a_hard_opt_in_guard[2]', 'tensor_cuda/tests/test_apa_sp1_host.py::test_flag_off_is_a_hard_opt_in_guard[None]', 'tensor_cuda/tests/test_apa_sp1_host.py::test_flag_off_is_a_hard_opt_in_guard[]', 'tensor_cuda/tests/test_apa_sp1_host.py::test_flag_off_is_a_hard_opt_in_guard[true]', 'tensor_cuda/tests/test_apa_sp1_host.py::test_invalid_scalars_rejected_before_device[-1-0]', 'tensor_cuda/tests/test_apa_sp1_host.py::test_invalid_scalars_rejected_before_device[0-0]', 'tensor_cuda/tests/test_apa_sp1_host.py::test_invalid_scalars_rejected_before_device[1--1]', 'tensor_cuda/tests/test_apa_sp1_host.py::test_invalid_scalars_rejected_before_device[1-inf]', 'tensor_cuda/tests/test_apa_sp1_host.py::test_invalid_scalars_rejected_before_device[1-nan]', 'tensor_cuda/tests/test_apa_sp1_host.py::test_invalid_scalars_rejected_before_device[inf-0]', 'tensor_cuda/tests/test_apa_sp1_host.py::test_invalid_scalars_rejected_before_device[nan-0]', 'tensor_cuda/tests/test_apa_sp1_host.py::test_rank_and_cpu_device_rejected_without_launch', 'tensor_cuda/tests/test_apa_sp1_host.py::test_unsupported_dtype_rejected_without_launch']
added default IDs: []
moved IDs left in default: []
scratch /tmp/tv1rev2_scratch/default.Wm6P1T
```

## diagnostics

```sh
python3 -B -P artifacts/tv1rev2/probes/diagnostics.py
```

```text
fix8 intentional failure exit: 1 all 16 shim entries in detail: True in reason: True
G1 unknown mutant exit: 0 total: 0 killed: 0
distinct input file failures normalize equally: True
```

## r9

```sh
bash artifacts/tv1rev2/probes/r9.sh
```

```text
configured library: _ctypes.cpython-312-x86_64-linux-gnu.so
.                                                                        [100%]
1 passed in 0.33s
```

## provenance

```sh
bash artifacts/tv1rev2/probes/provenance.sh
```

```text
G2 empty plan: passed=True runs=0
archive source bytes changed: True
check_export: accepted
```

## summary

```sh
python3 -B -P artifacts/tv1rev2/probes/summary.py
```

```text
bare-export default IDs lost by registered class: {'retire-to-lab': 44, 'rewrite': 15}
unlisted lost default IDs: 0
SP1 host collection: E   ModuleNotFoundError: No module named '_tensor_cuda'
registered rewrites with recorded G1 kill: 30
returned IDs with baseline-identical test function: 45
production registration bytes SHA-256: 3b8df8bfdd6e3d351395f96ca654bfe9070a26bfaed390d73cc620546a7ff027 G1 seed: 2026090601
amended rule 2 census: {'SP3': 26, 'SP4G': 6}
F17 row: tc_signal/tests/test_bwd_r4b_public_conv_backward.py:124-125 (fixture root absent; manifest pin through fixture() at :126)
126 if root is None or not Path(root).is_dir():
127 pytest.skip(f"{setting} fixture root absent")
128 fixture(bp, labels[0])  # manifest sha256 pin
```
