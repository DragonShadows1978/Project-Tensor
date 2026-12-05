"""main's apa_int4_fixed_partition_layout change: (S+pk-1)/pk vs S/pk+(S%pk!=0), over every S DS1's EB3/EB4 accept."""
import numpy as np
PK = 2048                      # TC_APA_SPLITK_PART_KEYS (kernels.cu define)
INT_MAX = 2**31 - 1
hi = INT_MAX - PK + 1          # apa_spo_require_key_range: S + 2047 must fit int (launcher.cuh:101-104)
mismatch = 0; checked = 0
for lo, top in [(1, 5_000_000), (hi - 5_000_000, hi)]:
    S = np.arange(lo, top + 1, dtype=np.int64)
    old = (S + PK - 1) // PK
    new = S // PK + (S % PK != 0)
    mismatch += int(np.count_nonzero(old != new)); checked += S.size
# strided sweep across the whole accepted range
S = np.arange(1, hi + 1, 997, dtype=np.int64)
mismatch += int(np.count_nonzero((S + PK - 1) // PK != S // PK + (S % PK != 0))); checked += S.size
print(f"checked={checked} mismatches={mismatch} range=[1,{hi}]")
