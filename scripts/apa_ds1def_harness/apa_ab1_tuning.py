"""APA-AB1-T1 knobs (the only place harness constants live). Values are the order's (orders/APA_AB1_T1_QWEN3.md)
unless marked SEAT, which are seat choices recorded in the ledger and registered before G4.
Prior art: none (configuration only)."""
import numpy as np
from pathlib import Path

ARMS = ('FLASH', 'STD', '2P-TQ16', '2P-INT4', 'SP', 'SP-tk8')
APA_ARMS = ('2P-TQ16', '2P-INT4', 'SP', 'SP-tk8')
INSTRUMENT_ARMS = ('F32',)          # fp32-attention floor instrument (FLASH cache, attention in fp32)
MODELS = {
    'Qwen3-1.7B': str(Path.home() / '.cache/huggingface/hub/models--Qwen--Qwen3-1.7B/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'),
    'Qwen3-4B': str(Path.home() / '.cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c'),
}
WIKITEXT_TEST = str(Path.home() / '.cache/huggingface/hub/datasets--wikitext/snapshots/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet')
WIKITEXT_TEST_SHA256 = '5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91'

CHUNK = 2048                                   # identical chunked prefill for every arm and context
DELTA = float(np.float32(8.1))                 # SP / SP-tk8 row-carry delta (float32 as the kernels take it)
DELTA_INF = float(np.finfo(np.float32).max)    # G1.2 "delta = inf": largest finite fp32 (kernels reject inf; SPQ8 amendment 002)
REFINE_PERCENTILE = 0.15
ZTHR = 1.0364333894937898                      # Phi^-1(1 - 0.15), house-port default refine percentile
ZTHR_REFINE_ALL = -1e30                        # G1.2 two-pass refine-all (thr = mean - 1e30*std <= every |bulk|)
LAYER0_EXACT = True                            # every APA arm: layer 0 exact (FLASH path), the SPQ8 operating config

# SP-tk8 f_L: EB2b's registered values on captured layers; other layers >= 1 take the nearest captured layer's f
# (captured layers >= 5 on 1.7B, >= 7 on 4B), tie -> larger f. Layer 0 exact.
TK8_CAPTURED = {'Qwen3-1.7B': {5: 0.02, 11: 0.25, 16: 0.10, 22: 0.05, 27: 0.01},
                'Qwen3-4B': {7: 0.05, 14: 0.25, 21: 0.25, 28: 0.05, 35: 0.01}}

# Windows (wikitext-2 test, joined with '', no special tokens). SEAT: the 8K windows are SPQ7's ten 8192-stride
# indices; the 2K windows are the first 2,048 tokens of those; 32K windows are every disjoint 32,768 block.
WIN8K_INDICES = (0, 4, 8, 12, 16, 20, 24, 28, 32, 35)
WIN8K = 8192
WIN2K = 2048
WIN32K = 32768
DECODE_S0 = 7936                               # decode mode: prefill 7,936, then 256 teacher-forced steps
DECODE_STEPS = 256
FREE_PROMPT_INDICES = (0, 4, 8, 12, 16, 20, 24, 28)   # SEAT: SPQ8's free-run prompts (first 7,936 tokens)
FREE_TOKENS = 128

LADDER = (4096, 8192, 12288, 16384, 24576, 32768, 40960)
CEILING_DECODE_STEPS = 32
MAX_POSITIONS = 40960               # Qwen3 max_position_embeddings: the 40K rung prefills 40960-32 then decodes 32
SPEED_CTX = (2048, 8192, 32768)
SPEED_WARMUP_STEPS = 8
SPEED_TIMED_STEPS = 64              # SEAT: order asks >= 32 synced steps; 64 for CPU-contention robustness
NVML_DECODE_EVERY = 32

F32_SUB_ROWS = 256           # SEAT: query rows per fp32-floor SDPA call (row-wise identical math; memory only)
LOGIT_SUB = 512              # SEAT: positions per lm_head/metric sub-block (memory only)
REFINE_PREFILL_ROWS = 64     # SEAT: realized refine fraction sampled on the last 64 rows of every prefill chunk
REFINE_DECODE_EVERY = 16     # SEAT: realized refine fraction sampled every 16 decode steps
JOB_GUARD_S = 420            # SEAT: a job starts no new window after this many seconds (600 s hard bound)
BOOT_DRAWS = 10000
BOOT_SEED = 20261019
G1_REFINE_ALL_KL_FACTOR = 1.5      # SEAT (registered before G1): "within the fp32 floor"
G1_REFINE_ALL_TOP1_SLACK = 0.005   # SEAT (registered before G1)
G1_ALIGN_REL_TOL = 1e-2            # SEAT (registered before G1): bf16-output-class error relative to max|ref|
G2_SLOPE_TOL = 0.05                # order: NVML slope within 5% of layout arithmetic
G2_PID_TOL_MIB = 2                 # SEAT: sampler vs independent nvidia-smi own-PID reading
