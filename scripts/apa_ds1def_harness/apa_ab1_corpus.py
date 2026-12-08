"""APA-AB1-T1 corpus: wikitext-2 test joined with '' (SPQ7/SPQ8 convention), tokenized without special tokens by both
Qwen3 tokenizers (must agree); writes tokens_test.npy (int32) and windows.json, create-only. CPU only.
Prior art: standard wikitext-2 perplexity preparation (HF recipe); SPQ8 window registration (Project-Tensor 2026)."""
import json
import numpy as np
from apa_ab1_common import ART, TOKENS_NPY, build_corpus, sha, save_json, windows, window_hash
import apa_ab1_tuning as T

if __name__ == '__main__':
    if not TOKENS_NPY.exists():
        ids = build_corpus()
        with TOKENS_NPY.open('xb') as f:
            np.save(f, ids)
    ids = np.load(TOKENS_NPY)
    rec = dict(source=T.WIKITEXT_TEST, parquet_sha256=sha(T.WIKITEXT_TEST), join="''", special_tokens=False,
               tokenizers=list(T.MODELS), total_tokens=int(len(ids)), tokens_npy_sha256=sha(TOKENS_NPY),
               ids_int64_sha256=__import__('hashlib').sha256(ids.astype(np.int64).tobytes()).hexdigest())
    for ctx in (T.WIN2K, T.WIN8K, T.WIN32K):
        rec['ctx%d' % ctx] = [dict(window=w, start=s, length=ctx + (1 if ctx == T.WIN8K else 0), token_sha256=window_hash(ctx, w))
                              for w, s in windows(ctx)]
    rec['decode_mode'] = dict(windows='ctx8192', S0=T.DECODE_S0, steps=T.DECODE_STEPS,
                              targets='step j consumes window[S0+j] at position S0+j and scores window[S0+j+1]; the 8K windows carry one extra token for the last target')
    rec['free_run'] = dict(prompt_windows=list(T.FREE_PROMPT_INDICES), prompt_tokens=T.DECODE_S0, generated=T.FREE_TOKENS,
                           rule='first token = argmax of the prefill logits at position S0-1; greedy; no EOS stop')
    rec['n32k_windows_fitting'] = len(windows(T.WIN32K))
    save_json(ART / 'windows.json', rec)
    print(json.dumps({k: rec[k] for k in ('total_tokens', 'tokens_npy_sha256', 'n32k_windows_fitting')}))
