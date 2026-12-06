# APA-DS1 port cross-model review receipts

Codex seats wrote DS1's port: Astra in rounds 3 and 5 and Sol in the A5/A6 round. Each review below is by Claude Opus, an
Agent seat. REV1 was blind to the author's account; REV2 was blind to the author's reports. The report files are on the
branches named below, with their sha256 as committed:

| Review | Scope | Commit | Verdict | REPORT.md sha256 |
|---|---|---|---|---|
| APA-DS1PORT-REV1 | the 7-file product diff `7a21f68e4..ad69c50db`, rulings C1 to C8 and amendments A1 to A4 (branch `ds1portrev`) | `cf8f7bdaf` | No product defect. DS1PR-F01, F02 and F04 are harness BLOCKERs, fixed in A5. F03 MINOR (the two-device line) is not runnable on one GPU (A5.4). F05 MINOR (compact timing) is measured by A6.1 to A14, passing in r14 and r15. F06 and F07 NITs are fixed in A6.2 and A6.3. | `eda71aecd9608122` |
| APA-DS1PORT-REV2 | confirm review: A6's product diff `ad69c50db..6bc3efc72`, plus DS1 merged onto production main (`2ae7d04ff..49f53e558` against DS1's own diff) (branch `ds1merge`) | `55f8db686` | 0 blocking. DS1PR2-F01 NIT is documented as intended API at merge. DS1PR2-F02 MINOR (no production test called DS1's entries) is closed by DS1PORT-T1 (`b9e67e514`, `7b0c33870`; GPU `dc8c5b805`, all of MD1 to MD5 killed). | `2c678711663f3c66` |

The lead's disposition of REV2 is `artifacts/ds1portrev2/LEAD_DISPOSITION.md`. Under the review-loop rule, the T1 tests
were read and run by the lead, with no re-review round.
