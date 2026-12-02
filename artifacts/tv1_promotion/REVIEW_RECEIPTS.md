# TV1 cross-model review receipts

TV1's test changes were written by Codex seats (round 2 runs 1-4, F2, F3) and Claude seats (F1 and its two amendments).
Each review below was by a model other than the round's author, blind to the author's account. Report files are on the
fork's review branches; sha256 of each report and findings file as committed:

| Review | Reviewer | Reviews | Branch and commit | Verdict | REPORT.md sha256 | findings.json sha256 |
|---|---|---|---|---|---|---|
| TV1-R2-REV1 | Claude Opus 5.5 | round 2 (Codex) | `tv1rev` `260c0c362` | RED, 5 BLOCKER | `94f9b9d3a9d96ec4` | `3707df848d0d03a5` |
| TV1-R2-REV2 | Codex (Astra, high) | F1 (Claude) | `tv1rev2` `7de63583b` | RED, 15 findings, 10 BLOCKER | `eb19c7edafa7f1c1` | `d9f47a01863a55ae` |
| TV1-R2-REV3 | Claude Opus 5.5 | F2 (Codex) | `tv1rev3` `028590839` | RED, 6 BLOCKER | `abba19683d967713` | `bfb9760dffd067f0` |
| TV1-R2-REV4 | Claude Opus 5.5 | F3 (Codex), confirm | `tv1rev4` `49cafe108` | GREEN, 0 blocking, 3 NITs | `0cf9d604528e2a49` | `e36a15db959c3412` |

Every blocking finding was fixed in the next round (F1 for REV1, F2 for REV2, F3 for REV3); REV4's three NITs
(TV1R4-F01 to F03) and REV3's non-blocking items are in the lead's register.
