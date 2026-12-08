# APA-DS1DEF-F2 report

**RED at G-F2d.** The three CPU witnesses and three comment removals landed. G-F2a, G-F2b, and G-F2c passed. All 839 normalized sm89 SASS functions matched F1, but 20 symbol-relative address references differed in two host `.text` blocks. The registered stop fired. The r4 P module is unqualified under the F2 carry-over rule, and the GPU evidence remains bound to F1. [Gate receipt](G-F2d.json) · [Host diff](G-F2d-host.diff)

## Changes and witnesses

| Mutant | Production witness | ENG3 count | Mutant failure and exit |
|---|---|---|---|
| X4 | `heads=5, kv_heads=2` with otherwise valid geometry and scale returns `ApaDecodeSession: requires 2 <= H/KVH <= 8 and divisible heads`. The integer quotient is 2. [Test](../../../tensor_cuda/tests/test_apa_ds1def_host.py#L83) | 0 | `RuntimeError: ApaDecodeSession: cudaGetDevice failed: cudaErrorNoDevice: no CUDA-capable device is detected`, exit 1. [Log](MUTANT_X4.log) |
| X6 | A production DLPack-imported query with `data_ptr() % 16 == 8` reaches the native current-device check and returns `ApaDecodeSession: current CUDA device differs from session device`. [Test](../../../tensor_cuda/tests/test_apa_ds1def_host.py#L220) | One counted `cudaGetDevice` intercepted by the CPU fixture and zero other calls. The fixture supplies the query's result, so zero calls enter the real runtime during decode. | `AssertionError: ApaDecodeSession: query must be 8-byte aligned`, exit 1. [Log](MUTANT_X6.log) |
| X9 | The joint wrong-scale and missing-EB3 case returns `ApaDecodeSession: scale must be float32(1/sqrt(128))`. The standalone packed-export test removes the session decode binding locally. The same test also ran with the sha256-pinned non-packed native module and `_spo2 is None`. [Test](../../../tensor_cuda/tests/test_apa_ds1def_host.py#L115) · [Non-packed check](NONPACKED_plain_module.log) | 0 | `RuntimeError: ApaDecodeSession: requires a packed EB3 build`, exit 1 with both native modules. [Packed log](MUTANT_X9.log) · [Non-packed log](NONPACKED_X9.log) |

The DLPack comment was shortened at F1 test lines 333–334, now line 368. The preload-order comment at F1 test line 376 was removed immediately above today's line 410. The allocator comment was replaced by an empty line at native header line 101. [DLPack citation](../../../tensor_cuda/tests/test_apa_ds1def_host.py#L368) · [Device fixture](../../../tensor_cuda/tests/test_apa_ds1def_host.py#L410) · [Header](../../../tensor_cuda/src/apa_spo/packed_launcher.cuh#L101) · [Patch against F1](PRODUCT.patch)

Patch SHA-256 is `ab801ae3525a3d8ae68a472bab31f3d898291fd42f2ea586a1b593faf4155eb1`. [Sidecar](PRODUCT.sha256)

## Gates and build

Driver commands, native tool commands, pytest commands, and observed exits are in the command ledger and raw logs. The run order was registration, G-F2c, fresh build, G-F2a, G-F2b, and G-F2d. [Commands and exits](GATE_COMMANDS.tsv) · [Implementation ledger](LEDGER.md)

| Gate | Result |
|---|---|
| G-F2a · production suite | **PASS, exit 0.** Plain `python3 -B -m pytest -q -p no:cacheprovider --basetemp /tmp/ds1def_f2_scratch/plain-pytest -rs tests/test_apa_ds1def_host.py` on the r4 export. 99 passed in 36.63 s, zero skips, caller preload absent. [Log](G-F2a.log) |
| G-F2b · mutation tests | **PASS, exit 0.** The existing `scripts/apa_ds1def_mutants.py` scorer ran on isolated copies with the r4 module. The 99-test baseline passed, and M1–M13, U1–U5, X4, X6, and X9 each failed at their named test with pytest exit 1. The export source hashes matched before and after the mutations. The non-packed X9 control and mutant exited 0 and 1. [Immutable mutant registration and diffs](MUTANT_REGISTRATION.json) · [Registration SHA-256](MUTANT_REGISTRATION.sha256) · [Baseline log](MUTANT_BASELINE.log) · [Per-mutant commands, exits and logs](MUTANTS.json) · [Gate receipt](G-F2b.json) |
| G-F2c · header token comparison | **PASS, exit 0.** GNU `cpp -fpreprocessed -dD -E -P -x c++` exited 0 on each input. The 326 nonblank output lines were byte-identical after comment removal. Both raw inputs had 404 lines. Only physical line 101 differed. [Commands and exits](G-F2c.log) · [Hashes and line counts](G-F2c.json) |
| G-F2d · module comparison | **RED, exit 1.** Both `cuobjdump -sass` and both `objdump -d --no-show-raw-insn` runs exited 0. R9's M4 SASS method matched all 839 functions, with 552 path-hash rewrites and 28 translation-unit rewrites per arm. The fresh F1 SASS also matched its historical R9 receipt. Host section sets matched and 383 of 385 normalized host blocks matched. The other two blocks differed. [Commands and tool exits](G-F2d.log) · [Per-function and per-block receipt](G-F2d.json) |

The packed Release build used the F1 configure pins for CUDA 12.6.85 and sm89, with one fresh TensorCUDA target in r4 P. The build used the F1 source map plus the two F2 files and validated every copied source before and after compilation. The configure and build exited 0. F1 r3 P module SHA-256 is `a267efb044931e29cd607380be8435c7975c4108001161b76f14aa001caea1c9`. F2 r4 P module SHA-256 is `aa608eac55afc71ae3ba9248831dbb0502d6c47e67832e2a0f7239c0bb7cf417`. [Build commands and output](BUILD_P.log) · [Build record](BUILD_P.json)

### Differing host symbols

The normalized diff contains 20 RIP-relative `lea` references whose disassembly labels are `_ZTSPFviE@@Base+<offset>`. Each printed symbol-relative offset decreased by `0x60`. For example, `_ZTSPFviE@@Base+0x9d2787` became `_ZTSPFviE@@Base+0x9d2727`. These are the containing blocks as named by GNU objdump on the stripped modules. The diff establishes a change in the retained disassembly references. [Full diff](G-F2d-host.diff) · [F1 raw host dump](f1.objdump.gz) · [F2 raw host dump](f2.objdump.gz)

| Section | Objdump block label | Changed references |
|---|---|---:|
| `.text` | `_ZNSt6vectorIfSaIfEED1Ev@@Base-0x1d6950` | 10 |
| `.text` | `_ZNSt6vectorIiSaIiEE17_M_realloc_insertIJiEEEvN9__gnu_cxx17__normal_iteratorIPiS1_EEDpOT_@@Base` | 10 |

All blocks in `.init`, `.plt`, `.plt.got`, `.plt.sec`, and `.fini` matched. The gate terminated with `AssertionError: G-F2d differences: see gate receipt and host diff`. The registered comparison preserved symbol-relative offsets. [Gate output and block hashes](G-F2d.json) · [F1 SASS](f1.sass.gz) · [F2 SASS](f2.sass.gz)

## Operand census

- Session test readers include the G7 CPU suite and catalogue, G3's refusal runner and legacy copy, the mutation scorer, and the source and suite registration code. [Reader lines](READERS.txt)
- The native header is included at `launcher.cuh:337` via `kernels.cu:9889`. Source readers are `test_apa_ds1def_host.py:58`, `test_apa_p1f2_cpu.py:431`, and `test_apa_p1f3_cpu.py:137,276`. [Reader lines](READERS.txt)
- L167 patch and module readers are in the build, CPU, mutation, registration, and step scripts. The new patch and r4 module are recorded here. The F1 seal, amendment and cited GPU receipts retained their registered hashes, and the F1 module matched the sealed build map. [Pin readers](READERS.txt) · [F1 pins and comparisons](G-F2d.json)

## Deviations and scope

- The seat lacked the expected `MemoryMax=14G` cgroup. The cgroup filesystem was read-only and the user systemd bus returned `Failed to connect to bus: Operation not permitted`. The build ran serially with a 14 GiB per-process address-space limit. GNU time reported a maximum resident set of 1,042,192 KiB. The registered free-space and memory-available floors passed. [Ledger](LEDGER.md) · [Build log](BUILD_P.log)
- X6's device lookup contributes one call to ENG3 because the production counter sees the query before the fixture answers it. The zero-call assertion covers other CUDA calls and the fixture prevents the counted query from reaching the real CUDA runtime. [Witness](../../../tensor_cuda/tests/test_apa_ds1def_host.py#L224)
- G-F2d is the stop. X5 stays under REV2's public-API ruling, and Q-1 remains the lead's later A/B. GPU runs, re-sealing, promotion, Git writes, deletions and DELETE_ME moves were zero. [Order](../../../orders/APA_DS1DEF_F2_NITS.md) · [Inventory](FILES_WRITTEN.tsv)

## Prior art

Project-Tensor ENG3 and F1 (2026) supply the production CUDA-call counter, the existing device-query fixture, and the DLPack operand setup. REV2 supplies the three mutation definitions. F2 adds the three witness inputs and their observations. DeMillo, Lipton and Sayward (1978) supply the established single-fault mutation method already used by F1. Project-Tensor DS1 M4 and DS1DEF R9 (2026) supply the per-function SASS method and its normalization. GNU CPP and GNU Binutils supply preprocessing and disassembly. External attribution is unverified — lead to check `DeMillo Lipton Sayward 1978 mutation testing`, `GCC -fpreprocessed`, and `NVIDIA CUDA Binary Utilities cuobjdump`. [Ledger](LEDGER.md)

## CHANGELOG entry

**2026-12-07 · APA-DS1DEF-F2 · implementation commit pending (order `ce4d391b5`).** Add CPU witnesses for head divisibility, acceptance of 8-byte query alignment, and scale refusal before the packed EB3 build check, as ruled on REV2. Remove the three specified comment passages, keeping the native header's line count. G-F2d returned RED on two host disassembly blocks. The rebuilt module has no F1 GPU qualification carry-over. [Entry](CHANGELOG.md) · [Every retained file written](FILES_WRITTEN.tsv)
