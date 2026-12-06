# Deviations

- L56 harness repair 1. The first structural-diff driver raised `KeyError: 'expected_live'` while formatting a carried unavailable row in the null self-diff. The driver produced no gate verdict or output files. The second driver preserves absent exits as empty TSV cells and compares complete JSON values. The candidate payload and gate criteria are identical across attempts.
