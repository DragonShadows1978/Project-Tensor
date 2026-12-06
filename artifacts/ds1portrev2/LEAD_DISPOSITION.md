# APA-DS1PORT-REV2: lead disposition

Review: confirm review (Claude Opus 5.5 Agent seat), order `orders/APA_DS1PORT_REV2_CONFIRM.md` (`2d0a91cf8`), report
filed verbatim as `REPORT.md`. Verdict: 0 blocking findings, 2 hardening findings. Per the review-loop rule (blocking =
a named producing path; hardening is fixed once; no re-review round for hardening), DS1's product code is accepted as
merged, and the two findings are handled as follows.

| ID | Severity | Disposition |
|---|---|---|
| DS1PR2-F01 | NIT | **Documented, no product change.** The surviving `packed_append_pitched` overload has a `tq` keyword (default true; `tq=False` is refused) and `valid_rows=-1` as its default (refused unless it equals S). Both refuse before any CUDA call. The DS1 entry in `tensor_cuda/CHANGELOG.md` and the promotion record list them as intended API at merge. A product edit now would change the engine that A15 re-measures and M1 checked. Closed at merge. |
| DS1PR2-F02 | MINOR | **One test round (DS1PORT-T1, Codex) after A15's staging seat** (one seat per lane). Tests only, no product change: (a) the two non-packed stubs join the R9 loop in `tensor_cuda/tests/test_apa_p1f1_cpu.py`; (b) the CPU refusal probes (`scripts/apa_ds1port_host.py:53`, `:92`) and A6.3's three refusals become production tests; (c) a GPU test of compact against pitched EB3/EB4, bitwise, in `tensor_cuda/tests` (the shape of witness w1). The new tests run on the merged tree's CPU suite comparison and in their own GPU line. The lead reads the test diff and its runs; there is no re-review round. |

**Witness w1** (pitched against compact on the merged packed build, and the A6.3 refusals on real CUDA operands): the
lead runs it as written in block T13, after M3's lines. Its result is filed beside this disposition.
