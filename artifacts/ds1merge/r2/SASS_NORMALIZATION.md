# M4(a) SASS normalization registration

Registered before the instrument smoke dump or either comparison dump.

- Canonicalize any internal-linkage path discriminator in a mangled function or referenced symbol name. Preserve the rest of the symbol and check for collisions.
- Exclude file and fatbin build IDs and container banners from function text. Retain architecture and per-function boundaries.
- Exclude only module-relative rebasing offsets caused by functions placed elsewhere. Preserve local instruction offsets, opcodes, operands including immediates and branch targets, register names, predicates and instruction encoding words. A demonstrated symbol-preserving relocation can only replace its rebased address field. Preserve any other difference in the comparison.
- No additional masks registered. The judged P against itself is the null pair.

## Applied rewrites

For the selected functions, the CUDA mangler's internal-linkage path discriminator was canonicalized in 12 occurrences per dump. The identifying token was the first eight hexadecimal digits of each observed `<hash>_10_kernels_cu_e6abaa50` discriminator. The token was `b701de9a` for P and `6a8e7013` for the promotion build. The rest of the mangled name was retained. This affects two fields per selected internal-linkage diagnostic kernel. There were no canonical symbol collisions.

One fatbin header was excluded per dump. Zero build-ID fields and zero module-offset fields were rewritten. Architecture `sm_89`, local instruction and branch offsets, every operand and both encoding words were retained. The 16 packed-launcher functions cover the `spq1` rotate, prepare, TQ4 pack and INT4 pack kernels and the six INT4 stats template instantiations explicitly launched in the header. The other INT4 stats instantiations belong to other call sites.

The independent smoke and judged-P dumps gave 62 identical functions in the null comparison. The promotion and judged P each contained the same 62 selected functions. The 15 differing functions contain 327 changed `LDS` rows and 45 changed `STS` rows per side in the unified diff. These are shared-memory operands and their instruction encodings. For example, one EB3 `select_pv` has `STS [R27.X4+0x262c], R16` in P and `STS [R27.X4+0x2624], R16` in the promotion build at local offset `0x5490`. Both operand values remain in the comparison. The evidence establishes a SASS difference and leaves its runtime and timing effects unmeasured.

[Function counts and rewrite counts](SASS_RESULT.json) · [Per-function results](SASS_FUNCTIONS.tsv) · [Instruction diffs](SASS_FUNCTION_DIFFS.txt.gz)
