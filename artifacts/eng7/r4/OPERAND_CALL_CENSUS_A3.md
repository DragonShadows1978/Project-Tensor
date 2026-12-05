# ENG7-PX A3 operand and subprocess census

## Result and operand reads

| Call site | Path and contract |
|---|---|
| `scripts/eng7_a3.py:105–144, :244, :276` | Mixed reads the same arm's `device/<arm>/gpu/positive_float32/result.json` and requires `CONTROL_DETECTED`. M04 also reads `device/B/gpu/mixed-<key>/result.json` and accepts exactly the registered leak outcomes. Suite P reads `device/B/G4.json` and requires completed, nonempty per-ID results. The launcher checks these files before dispatch. The leased worker reads them again before use. |
| `scripts/eng7_lines.py:39, :123–136` | Build receipt, witness-binding receipt, module, bound PX1 registry and witness files, all archived source-map paths and the non-B patch. The launcher and leased worker use the same module, source and witness pins. |
| `scripts/eng7_a3.py:78–102, :147–155` | Round-4 tool pins and, for suites, staged pin file, suite copy and build receipt. Mixed then loads the arm's bound `px1_witness.py` and its `px1_lines.py`, and checks the arm, operand and module binding. |
| `artifacts/eng7/witness/px1_witness.py:22–32` | Mixed loads the pinned module and its package `__init__.py` at the engine boundary. `scripts/eng7_a3.py:175` resolves the pinned CUDA runtime library. |
| `scripts/eng7_a04.py:43–65` | Mixed uses the archived NumPy seed, logits, sentinel positions, values and sink, and prepares the seven registered runs in `scripts/eng7_a3.py:158–160`. No input file is read here. |
| `scripts/eng7_a3.py:180–183`, `artifacts/eng7/witness/px1_witness.py:52–54, :76–83` | The mixed comparator reads the seven `{tag}_out.npy` files that this same leased command saved before it compares. |
| `scripts/eng7_suite.py:24–32, :36–49, :64–68, :77–79` | The staged suite reads its tool pin and checker bytes, the staged build receipt and module. It reads optional resume `progress.json`, prepares the registered pytest roots and arguments, then uses the archived package and ENG6 per-ID aggregator. It rereads the pinned sources after pytest. |
| `scripts/eng7_a3.py:224, :229–234` | On a successful suite return the wrapper reads `/tmp/eng7_scratch/r3/G4_device_<arm>/progress.json` from that arm's suite. P compares with the B results already read under the prerequisite contract. |

`device` in this table is `artifacts/eng7/r3/device`. H1 records the exact paths and producers for all 20 lines. The G4 scope ends at suite preparation and the first possible engine call. Individual pytest node subprocesses occur in the subsequent suite execution.

## Executables

| Call site | Invocation and resolution |
|---|---|
| `scripts/eng7_a3.py:76` | Staging calls pinned absolute `ldconfig -p` to locate the registered CUDA-runtime soname. |
| `scripts/eng7_a3.py:293–295, :318` | Staging calls pinned `timeout`, `nice` and Python with the real A3 launcher. |
| `scripts/eng7_a3.py:252–254, :290` | The launcher starts the actual pinned `forge-gpu-run` through pinned absolute Python. It gives the dispatcher pinned absolute `timeout`, `nice` and Python for the leased command. |
| `scripts/eng7_a3.py:243` | The leased A3 worker starts the absolute pinned `forge-gpu-lease-check --require-held` through pinned absolute Python. |
| `scripts/eng7_a3.py:203–221` | Suite starts absolute pinned `bwrap`, which starts pinned Python with the staged suite. The resolved checker is read-only bound at its absolute path inside the namespace. |
| `scripts/eng7_suite.py:23–32, :56` | The inner suite starts the same absolute checker through the running interpreter. The inner copy checks the pin before invoking it. |
| `scripts/eng7_host_a3.py:31, :170, :189` | H1 makes the two real checker invocations and the real CPU-namespace invocation using those same executable paths. The checker returns 3 without a lease. |

The corresponding round-3 sites were `scripts/eng7_lines.py:139–141, :161, :170–171`, `scripts/eng7_step.py:18, :156–163` and round-3 `eng7_gpu_suite.py:22`. The original `eng7_step.py:114` sample subprocess serves G2, sign, cost and scan. The sealed `px1_witness.py:308` lease invocation is in the GW entry. The imported bound registry's `px1_lines.py:67, :84` serve the standalone PX1 dispatch and staging. A3's mixed and suite commands reach none of those three call paths.
