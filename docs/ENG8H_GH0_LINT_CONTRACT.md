# ENG8-H GH0 source checker contract

GH0 checks the placement of `require_cuda_storage` and the coverage of its
operand list for CUDA launch, cuBLAS GEMM/Matmul, CUB device and CUDA copy or
set statements in the scanned engine source. The statement pass scans
`tensor_cuda/src` for `.cu`, `.cpp` and `.cuh` files. It records the existing
order exclusions, internal buffers and the hand-mapped sites. The diff pass
classifies changes under `tensor_cuda/src` and `tensor_cuda/include` against the
base tree using the existing guard and change rules.

The runtime refusal happens in the engine when the guard executes. GH0 reads
source text. Runtime refusal, compiler acceptance and execution on a GPU are
outside this check.

The statement check runs through `test_source_every_statement_guarded`. The
statement and diff checks run together at GH0 in each ENG8-H round:

    python3 -B -P scripts/eng8h_gh0_lint.py <tree> <base-tree> <out.json>

## Accepted source format

Use LF line endings. Outside comments and literals, use printable ASCII,
tabs and LF. Ordinary string and character literals and raw string literals
may contain the data allowed by the rules below. The checker keeps literal
contents for condition equality and counts physical LF lines for locations.

The checker reports `FAIL_lexical_refusal` with the file, physical LF line and
reason for these layouts. A refusal makes the run FAIL.

| Layout refused | Review item or ruling |
|---|---|
| CR anywhere, or a backslash followed by spaces or tabs and then LF. | F6 R-HK1, REV7 R7-02/R7-03 |
| NUL, vertical tab or form feed anywhere, including inside comments and literals. | REV8 R8-03/R8-07, R-HM1 |
| An unterminated block comment or string, character or raw string literal. | F6 R-HK1, REV7 R7-02 siblings |
| A backslash-LF splice within a comment or literal, or a directive continuation containing a comment opener outside a literal or a raw string literal. | REV7 R7-02/R7-05 |
| A backslash-LF splice outside a directive or its continuation, or one with any preceding byte other than a space or tab. | REV7 R7-02, REV8 R8-02/R8-04, R-HM1 |
| Non-ASCII or non-printable bytes, a UTF-8 byte-order mark, dollar signs, trigraphs, digraphs other than the template spelling `<::`, or a backslash other than a permitted splice, all outside comments and literals. | REV7 R7-04/R7-06 |
| A logical line (after splices) whose first token is `#` followed by text other than a recognized directive name or end of line, after whitespace and comments. A physical continuation line of a directive, for example one starting with the `##` paste operator, is part of that directive and is not checked by this rule. | REV8 R8-05, R-HM1, REV9 R9-01 |
| `//` or `/*` inside an angle-bracket header name in `#include` or `#include_next`. | REV8 R8-06, R-HM1 |
| `#define` or `#undef` of any of `R`, `u8`, `u`, `U`, `L`, `u8R`, `uR`, `UR` or `LR`. | REV8 R8-01, R-HM1 |

The recognized directive names are `if`, `ifdef`, `ifndef`, `elif`, `elifdef`,
`elifndef`, `else`, `endif`, `include`, `include_next`, `define`, `undef`,
`line`, `error`, `warning` and `pragma`. A lone `#` is a null directive.
A continued directive with a space before each backslash is accepted when
the other format rules hold. One example is the macro in
`tensor_cuda/src/kernels.cu:744`. An ordinary include such as
`#include <sys/types.h>` is accepted.

## Placement and diff rules

The checker can credit an adjacent check, a check under a matching `if`
condition, or a check immediately before a recognized launch chain. A
preprocessor directive between the check and call blocks credit. A check
inside one preprocessor branch cannot cover a call after `#else` or
`#endif`. A check and call together in one branch use the usual placement
rules. This is R-HM3. A check that is the first statement after a directive
line, for example the first statement inside an `#if` branch, gets no credit:
its call reports `FAIL_no_adjacent_guard` (REV9 R9-03). This rejects, and
never passes, such a layout.

A check written inside a launch's argument list, after `>>>`, is rejected
with `FAIL_guard_in_argument_list` before any placement rule is tried (REV9
R9-04).

When two statements share a condition, a leading `else` blocks shared-condition
credit under R-HM6. R-HM7 requires equal conditions both with spacing removed
outside literals and with each interior whitespace run collapsed to one
space; whitespace next to the condition's opening and closing parentheses is
removed, since it cannot join two tokens (REV9 R9-02). It withholds credit
for increment, decrement or assignment operators. Equality and relational
operators may be used. These rules distinguish the cases in REV8
`edges/else_if` and `edges/op_gap`.

A changed file without a GNU unified diff hunk gives a file-level FAIL.
This includes binary diffs (R8-03, R-HM2). A lexical refusal on the changed
file also gives a file-level FAIL with its lexical reason.

## House-style assumptions

- Repeated conditions have stable values from check to call. A query such
  as `a.numel() > 0` has no side effects, and the guard and other evaluation
  leave the queried state unchanged. R-HM7 excludes visible writes in
  conditions. Side effects hidden in a function, conversion or overloaded
  operator are covered by this assumption.
- Macro expansion preserves the placement and statement shapes being
  checked. For example, a continued launch wrapper spells out its guard
  and call in its body. The checker scans those spellings. Splices that
  can join pieces of a token and macros named after literal prefixes are
  refused by the format rules above.
- House-style code uses the statement shapes, explicit storage expressions
  and computed-pointer mappings the checker recognizes. Examples are
  `a.data_ptr()`, `a->data_ptr()` and the mapped `blocks_ptr` in
  `kernels.cu`. Scope, aliases, and general control flow remain source
  assumptions. For example, the documented backward GEMM mapping relies
  on its guarded caller. The order exclusions and internal-buffer rows
  have the scope of their existing mappings.
