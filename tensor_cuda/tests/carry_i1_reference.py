"""Causal packed SP membership on a given FP32 bulk array [..., L, S]."""
# BLASST (2025, arXiv 2512.12087) threshold and Flash-Decoding (2023) split KV.
# Thinking Machines Lab (2025) batch invariance. External sources unverified — lead to check.
# Project-Tensor (2026) apa_sp1_reference.py:29-34, apa_sp1_1_reference.py:6-16,
# scripts/apa_pf2f1_reference.py:243-246,320-335. CARRY-I1 pairs three call shapes.
import numpy as np

from apa_sp1_reference import prefix_mask
from apa_sp1_1_reference import PART_KEYS, partition_mask


VISIBLE = (2047, 2048, 2049, 2050, 4096, 4097, 8192)
CHUNK = 7


def refine_mask(bulk, delta, rule):
    bulk = np.asarray(bulk, dtype=np.float32)
    length, keys = bulk.shape[-2:]
    if length < 1 or keys < length:
        raise ValueError("causal SP needs 1 <= L <= S")
    if rule not in ("split", "row", "partition"):
        raise ValueError("rule must be split, row or partition")
    if PART_KEYS != 2048:
        raise ValueError("partition width changed")
    lengths = np.arange(keys - length + 1, keys + 1)
    local = rule == "partition" or (rule == "split" and length == 1)
    scan = partition_mask if local else prefix_mask
    return scan(bulk, delta, lengths=lengths)
