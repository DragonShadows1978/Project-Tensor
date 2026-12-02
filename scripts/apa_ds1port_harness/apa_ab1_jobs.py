"""APA-AB1-T1 jobs: quality (prefill/decode), free-run, speed, ceiling, cache accounting. One harness, one --arm flag.
Every unit writes a create-only JSON receipt (plus an .npz of per-position metrics for quality units); jobs are
resumable (existing receipts are skipped) and stop starting new units after JOB_GUARD_S seconds.

Prior art: perplexity/KL/top-1 next-token metrics (standard); CUDA-event timing (NVIDIA CUDA Runtime API);
ascending context ladder with first-OOM inference (SP4G A7 rule, Project-Tensor 2026); SPQ8 free-run divergence
protocol (Project-Tensor 2026). Taken: those protocols. Ours: plumbing only.
"""
import argparse, gc, json, os, sys, time, traceback, zlib
from pathlib import Path
import numpy as np
import torch
import apa_ab1_tuning as T
from apa_ab1_common import (ART, BUILD, ROOT, sha, save_json, save_npz, window_ids, window_hash, windows, corpus_ids,
                            token_metrics, OwnPidPeak, smi_own_mib, tk8_table)
from apa_ab1_runner import Runner, is_oom, rss_bytes
import apa_ab1_arms as A

T0 = time.time()
OUT = Path(os.environ.get('APA_AB1_OUT', str(ART)))   # receipts root (dev runs go elsewhere)
SCRIPTS = ['apa_ab1_tuning.py', 'apa_ab1_common.py', 'apa_ab1_arms.py', 'apa_ab1_runner.py', 'apa_ab1_jobs.py',
           'apa_ab1_interop.py', 'apa_ab1_interop.cpp']


def provenance():
    from port_runtime import build_record
    return dict(module=build_record()['module_sha256'],scripts={f:sha(Path(__file__).parent/f) for f in SCRIPTS})



class _PrefillObserved(Exception):
    pass


def sptk8_memory(model, size, job, run):
    from port_runtime import OUT, arm, build_record, put

    record = dict(model=model, S=size, job=job, arm='SP-tk8', build=arm(),
                  module=build_record()['module_sha256'], samples=[], failure=None)
    prefill = Runner.prefill

    # PyTorch CUDA caching allocator statistics (Paszke et al., 2019).
    # Project-Tensor A5.5 (2026) supplies the pre-slice device sample.
    def snapshot(br, phase, **fields):
        free, total = torch.cuda.mem_get_info()
        sample = dict(phase=phase, free_bytes=free, total_bytes=total,
                      torch_memory_allocated=torch.cuda.memory_allocated(),
                      torch_memory_reserved=torch.cuda.memory_reserved(),
                      torch_max_memory_allocated=torch.cuda.max_memory_allocated(),
                      torch_max_memory_reserved=torch.cuda.max_memory_reserved(),
                      engine_pool_reserved_bytes='not exposed', engine_pool_used_bytes='not exposed',
                      cache_nbytes=br.nbytes(), **fields)
        record['samples'].append(sample)
        return sample

    def observe_prefill(runner, br, *args, **kwargs):
        assert br.c.arm == 'SP-tk8'
        br.c.a9_memory_probe = True
        targets = {id(getattr(layer, name)): (layer.li, name)
                   for layer in br.layers if isinstance(layer, A.SPLayer)
                   for name in ('Kt', 'Vt')}
        tensor = type(next(layer.Kt for layer in br.layers if isinstance(layer, A.SPLayer)))
        slice_tensor = tensor.slice

        def observe_slice(t, dim, start, length):
            target = targets.get(id(t))
            if target is None:
                return slice_tensor(t, dim, start, length)
            layer, name = target
            call = f'{name}.slice({dim}, {start}, {length})'
            sample = snapshot(br, 'before_slice', layer=layer, position=br.pos,
                              call=call, requested_bytes=2 * br.c.KVH * length * br.c.D)
            try:
                return slice_tensor(t, dim, start, length)
            except Exception as error:
                record['failure'] = dict(sample=len(record['samples']) - 1, call=call,
                                         requested_bytes=sample['requested_bytes'],
                                         error=f'{type(error).__name__}: {error}')
                raise

        snapshot(br, 'arm_start')
        tensor.slice = observe_slice
        try:
            prefill(runner, br, *args, **kwargs)
            snapshot(br, 'end')
        finally:
            tensor.slice = slice_tensor
        raise _PrefillObserved

    Runner.prefill = observe_prefill
    try:
        run(model, size, job, 'SP-tk8')
        raise RuntimeError('SP-tk8 prefill was not observed')
    except _PrefillObserved:
        record['outcome'] = 'prefill_complete'
    except Exception as error:
        failure = record['failure']
        message = f'{type(error).__name__}: {error}'
        if failure and failure['error'] == message and is_oom(error):
            record['outcome'] = 'allocation_failed'
        else:
            record.update(outcome='diagnostic_error', error=message)
            traceback.print_exc()
    finally:
        Runner.prefill = prefill
    put(OUT / 'memory.json', record)


LAST_PROGRESS = {}
GUARD_S = float(os.environ.get('APA_AB1_GUARD_S', T.JOB_GUARD_S))   # per-invocation override (execution detail)


def guard_ok():
    return time.time() - T0 < GUARD_S


def gpu_ids(ids):
    return torch.from_numpy(np.ascontiguousarray(ids).astype(np.int64)).cuda()[None]


def crc_rows(host, a, b):
    return zlib.crc32(memoryview(host[a:b].view(torch.int16).numpy()).cast('B'))


# ------------------------------------------------------------------------------------------------ prefill mode
def prefill_pass(R, arm, ids, P, host_ref, acc=None, refine=False, **kw):
    """One arm's chunked prefill over ids. acc None -> reference pass filling host_ref [P,V]; else metrics vs it."""
    S = len(ids); g = gpu_ids(ids); tg = g[0]
    R.sampler = OwnPidPeak(R.mutant == 6)
    out = {}
    t0 = time.time()

    def on_chunk(p0, L, h):
        LAST_PROGRESS.update(pass_arm=arm, prefill_tokens=p0 + L)
        a1 = min(p0 + L, P)
        for a in range(p0, a1, T.LOGIT_SUB):
            b = min(a1, a + T.LOGIT_SUB)
            z = R.logits(h[0, a - p0:b - p0])
            if acc is None:
                host_ref[a:b].copy_(z)
            else:
                kl, na, nr, t1, am, ar = token_metrics(z, host_ref[a:b].to('cuda'), tg[a + 1:b + 1])
                acc['kl'][a:b] = kl; acc['nll_arm'][a:b] = na; acc['nll_ref'][a:b] = nr
                acc['top1'][a:b] = t1; acc['argmax_arm'][a:b] = am; acc['argmax_ref'][a:b] = ar

    with R.session(arm, S, chunk_plan=R.plan(S), refine_stats=refine, **kw) as br:
        R.sampler.sample('after_alloc')
        out['cache_nbytes'] = br.nbytes()
        R.prefill(br, g, S, on_chunk=on_chunk)
        out['refine'] = br.c.refine
    torch.cuda.synchronize()
    out['wall_s'] = time.time() - t0
    out['peak'] = R.sampler.result()
    return out


def quality_prefill(R, ctx, arms, wids):
    done = []
    for wid in wids:
        for arm in arms:
            if arm == 'SP-tk8':
                raise SystemExit('SP-tk8 prefill-mode rows are SP rows by construction (not run)')
            out = OUT / 'quality' / R.name / ('prefill%d' % ctx) / arm / ('w%d.json' % wid)
            if out.exists():
                continue
            if not guard_ok():
                print('GUARD stop before', arm, wid, flush=True); return done
            ids = window_ids(ctx, wid)[:ctx]
            S = len(ids); P = S - 1
            ref_arm = 'F32' if arm == 'FLASH' else 'FLASH'
            t0 = time.time()
            stage = 'ref'
            try:
                host = torch.empty((P, R.V), dtype=torch.bfloat16)
                ref = prefill_pass(R, ref_arm, ids, P, host)
                stage = 'arm'
                rec = _quality_prefill_unit(R, ctx, arm, wid, ids, P, ref_arm, host, ref, out, t0)
            except Exception as e:
                if not is_oom(e):
                    raise
                save_json(out, dict(kind='quality_prefill', model=R.name, arm=arm, ref_arm=ref_arm, ctx=ctx, window=wid,
                                    outcome='REF_OOM' if stage == 'ref' else 'OOM', failed_pass=stage,
                                    error='%s: %s' % (type(e).__name__, str(e)[:400]), progress=dict(LAST_PROGRESS),
                                    bulk_precision=A.BULK[arm], wall_s=time.time() - t0, provenance=provenance(), mutant=R.mutant))
                print('OOM prefill', R.name, ctx, arm, wid, stage, flush=True)
                host = None; gc.collect(); torch.cuda.empty_cache()
                import tensor_cuda as tc; tc.empty_cache()
                continue
            done.append(str(out))
            del host; gc.collect()
    return done


def _quality_prefill_unit(R, ctx, arm, wid, ids, P, ref_arm, host, ref, out, t0):
    if True:
        if True:
            crcs = [crc_rows(host, a, min(P, a + T.CHUNK)) for a in range(0, P, T.CHUNK)]
            acc = dict(kl=torch.empty(P, device='cuda'), nll_arm=torch.empty(P, device='cuda'),
                       nll_ref=torch.empty(P, device='cuda'), top1=torch.empty(P, dtype=torch.uint8, device='cuda'),
                       argmax_arm=torch.empty(P, dtype=torch.int32, device='cuda'),
                       argmax_ref=torch.empty(P, dtype=torch.int32, device='cuda'))
            res = prefill_pass(R, arm, ids, P, host, acc, refine=arm in T.APA_ARMS)
            arr = {k: v.cpu().numpy() for k, v in acc.items()}
            for k in ('kl', 'nll_arm', 'nll_ref'):
                assert np.isfinite(arr[k]).all(), (k, 'nonfinite')
            save_npz(out.with_suffix('.npz'), **arr)
            rec = dict(kind='quality_prefill', model=R.name, arm=arm, ref_arm=ref_arm, ctx=ctx, window=wid,
                       window_start=dict(windows(ctx))[wid], token_sha256=window_hash(ctx, wid), scored=P,
                       bulk_precision=A.BULK[arm], ref_bulk_precision=A.BULK[ref_arm],
                       sums=dict(nll_arm=float(arr['nll_arm'].astype(np.float64).sum()), nll_ref=float(arr['nll_ref'].astype(np.float64).sum()),
                                 kl=float(arr['kl'].astype(np.float64).sum()), top1=int(arr['top1'].sum())),
                       ref_logits_crc32_per_chunk=crcs, ref_pass=dict(wall_s=ref['wall_s'], peak=ref['peak']),
                       arm_pass=dict(wall_s=res['wall_s'], peak=res['peak'], cache_nbytes=res['cache_nbytes'], refine=res['refine']),
                       npz=str(out.with_suffix('.npz')), npz_sha256=sha(out.with_suffix('.npz')),
                       outcome='OK', wall_s=time.time() - t0, rss_max_bytes=rss_bytes(), provenance=provenance(), mutant=R.mutant)
            save_json(out, rec)
            print('DONE prefill', R.name, ctx, arm, wid, 'ppl_arm %.4f ppl_ref %.4f kl %.3e top1 %.4f wall %.1f' % (
                np.exp(rec['sums']['nll_arm'] / P), np.exp(rec['sums']['nll_ref'] / P), rec['sums']['kl'] / P,
                rec['sums']['top1'] / P, rec['wall_s']), flush=True)
            return rec


# ------------------------------------------------------------------------------------------------ decode mode
def decode_pass(R, arm, ids, ref=None, refine=False, S0=T.DECODE_S0, N=T.DECODE_STEPS, **kw):
    """Prefill S0 tokens, then N teacher-forced steps. ref None -> returns logits [N,V] (GPU)."""
    g = gpu_ids(ids); tg = g[0]
    R.sampler = OwnPidPeak(R.mutant == 6)
    t0 = time.time(); out = {}
    logits = torch.empty((N, R.V), dtype=torch.bfloat16, device='cuda') if ref is None else None
    acc = None if ref is None else {k: [] for k in ('kl', 'nll_arm', 'nll_ref', 'top1', 'argmax_arm', 'argmax_ref')}
    with R.session(arm, S0 + N, chunk_plan=R.plan(S0), refine_stats=refine, **kw) as br:
        R.sampler.sample('after_alloc')
        out['cache_nbytes'] = br.nbytes()
        pos = R.prefill(br, g, S0)
        hf = [None]
        for j in range(N):
            br.c.decode_sample = (j % T.REFINE_DECODE_EVERY == 0)
            h = R.forward(br, g, S0 + j, 1, pos, hf)
            z = R.logits(h[:, -1])
            if ref is None:
                logits[j] = z[0]
            else:
                m = token_metrics(z, ref[j:j + 1], tg[S0 + j + 1:S0 + j + 2])
                for k, v in zip(acc, m):
                    acc[k].append(v)
            if (j + 1) % T.NVML_DECODE_EVERY == 0:
                R.sampler.sample('decode_%d' % (j + 1))
        out['refine'] = br.c.refine
    R.sampler.sample('end')
    out['wall_s'] = time.time() - t0
    out['peak'] = R.sampler.result()
    if ref is None:
        return out, logits
    return out, {k: torch.cat(v).cpu().numpy() for k, v in acc.items()}


def quality_decode(R, arms, wids):
    for wid in wids:
        for arm in arms:
            out = OUT / 'quality' / R.name / 'decode' / arm / ('w%d.json' % wid)
            if out.exists():
                continue
            if not guard_ok():
                print('GUARD stop before', arm, wid, flush=True); return
            ids = window_ids(T.WIN8K, wid)
            ref_arm = 'F32' if arm == 'FLASH' else 'FLASH'
            t0 = time.time()
            stage = 'ref'
            try:
                ref, logits = decode_pass(R, ref_arm, ids)
                crc = zlib.crc32(memoryview(logits.cpu().view(torch.int16).numpy()).cast('B'))
                stage = 'arm'
                res, arr = decode_pass(R, arm, ids, ref=logits, refine=arm in T.APA_ARMS)
            except Exception as e:
                if not is_oom(e):
                    raise
                save_json(out, dict(kind='quality_decode', model=R.name, arm=arm, ref_arm=ref_arm, window=wid,
                                    outcome='REF_OOM' if stage == 'ref' else 'OOM', failed_pass=stage,
                                    error='%s: %s' % (type(e).__name__, str(e)[:400]), bulk_precision=A.BULK[arm],
                                    wall_s=time.time() - t0, provenance=provenance(), mutant=R.mutant))
                print('OOM decode', R.name, arm, wid, stage, flush=True)
                gc.collect(); torch.cuda.empty_cache()
                import tensor_cuda as tc; tc.empty_cache()
                continue
            del logits
            save_npz(out.with_suffix('.npz'), **arr)
            N = T.DECODE_STEPS
            rec = dict(kind='quality_decode', model=R.name, arm=arm, ref_arm=ref_arm, window=wid, S0=T.DECODE_S0, steps=N,
                       token_sha256=window_hash(T.WIN8K, wid), bulk_precision=A.BULK[arm], ref_bulk_precision=A.BULK[ref_arm],
                       sums=dict(nll_arm=float(arr['nll_arm'].astype(np.float64).sum()), nll_ref=float(arr['nll_ref'].astype(np.float64).sum()),
                                 kl=float(arr['kl'].astype(np.float64).sum()), top1=int(arr['top1'].sum())),
                       ref_decode_logits_crc32=crc, ref_pass=dict(wall_s=ref['wall_s'], peak=ref['peak']),
                       arm_pass=dict(wall_s=res['wall_s'], peak=res['peak'], cache_nbytes=res['cache_nbytes'], refine=res['refine']),
                       npz=str(out.with_suffix('.npz')), npz_sha256=sha(out.with_suffix('.npz')),
                       outcome='OK', wall_s=time.time() - t0, rss_max_bytes=rss_bytes(), provenance=provenance(), mutant=R.mutant)
            save_json(out, rec)
            print('DONE decode', R.name, arm, wid, 'kl %.3e top1 %.4f dnll %.3e wall %.1f' % (
                rec['sums']['kl'] / N, rec['sums']['top1'] / N, (rec['sums']['nll_arm'] - rec['sums']['nll_ref']) / N, rec['wall_s']), flush=True)


def g0(R):
    """G0 smoke: every arm end to end (prefill 1,983 + 64 teacher-forced decode steps) on 2K window 0 of Qwen3-1.7B."""
    out = OUT / 'g0' / ('%s_smoke.json' % R.name)
    if out.exists():
        return
    ids = window_ids(T.WIN2K, 0)
    N = 64; S0 = len(ids) - N - 1
    _, ref = decode_pass(R, 'FLASH', ids, S0=S0, N=N)
    res = dict(kind='g0_smoke', model=R.name, window='2K w0', S0=S0, steps=N, arms={})
    for arm in ('FLASH', 'STD', 'F32', '2P-TQ16', '2P-INT4', 'SP', 'SP-tk8'):
        r, arr = decode_pass(R, arm, ids, ref=ref, S0=S0, N=N)
        fin = all(np.isfinite(arr[k]).all() for k in ('kl', 'nll_arm', 'nll_ref'))
        res['arms'][arm] = dict(finite=bool(fin), mean_kl_vs_flash=float(arr['kl'].astype(np.float64).mean()),
                                top1_vs_flash=float(arr['top1'].mean()), mean_nll=float(arr['nll_arm'].astype(np.float64).mean()),
                                wall_s=r['wall_s'], peak_mib=r['peak']['peak_mib'], bulk_precision=A.BULK[arm])
        print('G0', arm, res['arms'][arm], flush=True)
    res['PASS'] = all(v['finite'] for v in res['arms'].values())
    res['provenance'] = provenance()
    save_json(out, res)
    print('G0', R.name, res['PASS'], flush=True)


# ------------------------------------------------------------------------------------------------ free run
def free_run(R, arms, pids):
    S0, N = T.DECODE_S0, T.FREE_TOKENS
    for p in pids:
        for arm in arms:
            out = OUT / 'free' / R.name / arm / ('p%d.json' % p)
            if out.exists():
                continue
            if arm != 'FLASH' and not (OUT / 'free' / R.name / 'FLASH' / ('p%d.json' % p)).exists():
                raise SystemExit('FLASH free-run receipt required first')
            if not guard_ok():
                print('GUARD stop'); return
            ids = window_ids(T.WIN8K, p)[:S0]
            g = gpu_ids(ids)
            R.sampler = OwnPidPeak(R.mutant == 6)
            t0 = time.time()
            try:
                toks = _free_one(R, arm, g, S0, N)
            except Exception as e:
                if not is_oom(e):
                    raise
                save_json(out, dict(kind='free_run', model=R.name, arm=arm, prompt_window=p, outcome='OOM',
                                    error='%s: %s' % (type(e).__name__, str(e)[:400]), wall_s=time.time() - t0, provenance=provenance()))
                print('OOM free', R.name, arm, p, flush=True)
                gc.collect(); torch.cuda.empty_cache()
                import tensor_cuda as tc; tc.empty_cache()
                continue
            rec = dict(kind='free_run', model=R.name, arm=arm, prompt_window=p, S0=S0, tokens=toks, outcome='OK',
                       token_sha256=window_hash(T.WIN8K, p), bulk_precision=A.BULK[arm], wall_s=time.time() - t0,
                       peak=R.sampler.result(), provenance=provenance(), mutant=R.mutant)
            if arm != 'FLASH':
                ref = json.loads((OUT / 'free' / R.name / 'FLASH' / ('p%d.json' % p)).read_text()).get('tokens')
                if ref is not None:
                    div = next((i for i, (a, b) in enumerate(zip(toks, ref)) if a != b), N)
                    rec.update(first_divergence_vs_flash=div, token_match_vs_flash=float(np.mean(np.array(toks) == np.array(ref))))
            save_json(out, rec)
            print('DONE free', R.name, arm, p, rec.get('first_divergence_vs_flash'), flush=True)


def _free_one(R, arm, g, S0, N):
    if True:
        if True:
            with R.session(arm, S0 + N, chunk_plan=R.plan(S0)) as br:
                pos = torch.arange(S0 + N, device='cuda')[None]
                last = {}
                R.prefill(br, g, S0, on_chunk=lambda p0, L, h: last.__setitem__('h', h[:, -1]))
                gen = torch.empty((1, N), dtype=torch.int64, device='cuda')
                gen[0, 0] = R.logits(last['h']).argmax(-1)[0]
                buf = torch.cat((g, torch.zeros((1, N), dtype=torch.int64, device='cuda')), 1)
                buf[0, S0] = gen[0, 0]
                for j in range(1, N):
                    h = R.forward(br, buf, S0 + j - 1, 1, pos)
                    nxt = R.logits(h[:, -1]).argmax(-1)
                    gen[0, j] = nxt[0]; buf[0, S0 + j] = nxt[0]
            return gen[0].cpu().tolist()


# ------------------------------------------------------------------------------------------------ speed
def _decode_loop(R, br, g, pos, start, n, events_attn=False):
    ms, host, attn, phases = [], [], [], []
    for j in range(n):
        if events_attn:
            br.c.events.clear(); br.c.detail = []
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
        h0 = time.perf_counter(); e0.record()
        h = R.forward(br, g, start + j, 1, pos)
        R.logits(h[:, -1]).argmax(-1)
        e1.record(); torch.cuda.synchronize(); host.append((time.perf_counter() - h0) * 1e3)
        ms.append(e0.elapsed_time(e1))
        if events_attn:
            attn.append(sum(a.elapsed_time(b) for a, b in br.c.events))
            ph = [0.0, 0.0, 0.0]
            for li, ea, eb, ec, ed in br.c.detail:
                ph[0] += ea.elapsed_time(eb); ph[1] += eb.elapsed_time(ec); ph[2] += ec.elapsed_time(ed)
            phases.append(ph)
    if events_attn:
        br.c.detail = None
    return ms, host, attn, phases


def _iqr(x):
    return [float(np.percentile(x, 25)), float(np.percentile(x, 75))]


def speed(R, arm, S, sp_entry='eb3'):
    tag = '' if sp_entry == 'eb3' else '_' + sp_entry
    out = OUT / 'speed' / R.name / ('%s_S%d%s.json' % (arm, S, tag))
    if out.exists():
        return
    W, N = T.SPEED_WARMUP_STEPS, T.SPEED_TIMED_STEPS
    NA = T.SPEED_TIMED_STEPS // 2
    total = S + W + N + NA
    ids = corpus_ids()[:total + 1]
    g = gpu_ids(ids)
    rec = dict(kind='speed', model=R.name, arm=arm, S=S, sp_entry=sp_entry, bulk_precision=A.BULK[arm],
               loadavg_start=list(os.getloadavg()))
    t0 = time.time()
    try:
        # warmup session: the same prefill shapes (Triton K1 specializes on L and S) and W decode steps; freed after
        with R.session(arm, S + W, chunk_plan=R.plan(S), sp_entry=sp_entry) as br:
            pos = R.prefill(br, g, S, sample=False)
            _decode_loop(R, br, g, pos, S, W)
        R.sampler = OwnPidPeak(R.mutant == 6)
        R.sampler.sample('before_alloc')
        with R.session(arm, total, chunk_plan=R.plan(S), sp_entry=sp_entry) as br:
            R.sampler.sample('after_alloc')
            rec['cache_nbytes'] = br.nbytes()
            ev = []
            h0 = time.perf_counter()
            pos = R.prefill(br, g, S, events=ev, on_chunk=lambda p0, L, h: R.logits(h[:, -1]) if p0 + L == S else None)
            torch.cuda.synchronize()
            rec['prefill'] = dict(ms_sum_chunk_events=sum(a.elapsed_time(b) for a, b in ev), chunk_ms=[a.elapsed_time(b) for a, b in ev],
                                  wall_ms_incl_sync_and_nvml=(time.perf_counter() - h0) * 1e3,
                                  note='per-chunk CUDA events around model.model (+ lm_head on the final position); NVML sampled with a sync at every chunk boundary, outside the chunk events')
            _decode_loop(R, br, g, pos, S, W)
            ms, host, _, _ = _decode_loop(R, br, g, pos, S + W, N)
            R.sampler.sample('decode_%d' % (W + N))
            br.c.timing = True
            ms2, host2, attn, phases = _decode_loop(R, br, g, pos, S + W + N, NA, events_attn=True)
            br.c.timing = False
            R.sampler.sample('end')
            ph = np.asarray(phases)
            rec['decode'] = dict(warmup_steps=W, timed_steps=N, step_ms_cuda_events=ms, step_ms_host_wall=host,
                                 median_step_ms=float(np.median(ms)), iqr_step_ms=_iqr(ms), median_host_ms=float(np.median(host)),
                                 attn_pass_steps=NA, attn_pass_step_ms=ms2, attn_pass_host_ms=host2, attn_ms_per_step=attn,
                                 median_attn_ms=float(np.median(attn)), iqr_attn_ms=_iqr(attn), median_step_ms_attn_pass=float(np.median(ms2)),
                                 phase_ms_median=dict(cache_write=float(np.median(ph[:, 0])), materialize_pack_stage=float(np.median(ph[:, 1])), kernel=float(np.median(ph[:, 2]))),
                                 phase_note='per-step sums over layers of CUDA events inside the hook: cache_write (row writes, int8-V quantize), materialize_pack_stage (contiguous prefix copies forced by the engine ABI, TQ4 append pack, q staging), kernel (the attention call); FLASH/STD have no materialize phase',
                                 note='steps synced; model step = model.model + lm_head(last) + argmax; attention time = sum of CUDA events around every attention-hook call (second pass with hook events on)')
        rec['outcome'] = 'OK'
    except Exception as e:
        rec['outcome'] = 'OOM' if is_oom(e) else 'ERROR'
        rec['error'] = '%s: %s' % (type(e).__name__, str(e)[:500])
        rec['traceback'] = traceback.format_exc()[-3000:]
    rec.update(peak=R.sampler.result(), wall_s=time.time() - t0, rss_max_bytes=rss_bytes(), provenance=provenance(), mutant=R.mutant,
               loadavg_end=list(os.getloadavg()))
    save_json(out, rec)
    print('DONE speed', R.name, arm, S, sp_entry, rec['outcome'], rec.get('decode', {}).get('median_step_ms'),
          rec.get('prefill', {}).get('ms_sum_chunk_events'), flush=True)


# ------------------------------------------------------------------------------------------------ ceiling
def ceiling(R, arm, S):
    out = OUT / 'ceiling' / R.name / ('%s_S%d.json' % (arm, S))
    if out.exists():
        return
    N = T.CEILING_DECODE_STEPS
    SP = min(S, T.MAX_POSITIONS - N)          # prefill tokens (40K rung: 40928 + 32 decode = 40960 positions)
    ids = corpus_ids()[:SP + N + 1]
    g = gpu_ids(ids)
    R.sampler = OwnPidPeak(R.mutant == 6)
    R.sampler.sample('before_alloc')
    rec = dict(kind='ceiling', model=R.name, arm=arm, S=S, prefill_tokens=SP, decode_steps=N, total_context=SP + N, bulk_precision=A.BULK[arm],
               loadavg_start=list(os.getloadavg()))
    prog = dict(prefill_tokens=0, decode_steps=0)
    t0 = time.time()
    try:
        with R.session(arm, SP + N, chunk_plan=R.plan(SP)) as br:
            R.sampler.sample('after_alloc')
            rec['cache_nbytes'] = br.nbytes()

            def oc(p0, L, h):
                prog['prefill_tokens'] = p0 + L
            pos = R.prefill(br, g, SP, on_chunk=oc)
            for j in range(N):
                h = R.forward(br, g, SP + j, 1, pos)
                R.logits(h[:, -1]).argmax(-1)
                prog['decode_steps'] = j + 1
                if (j + 1) % T.NVML_DECODE_EVERY == 0:
                    R.sampler.sample('decode_%d' % (j + 1))
            R.sampler.sample('end')
        rec['outcome'] = 'FIT'
    except Exception as e:
        rec['outcome'] = 'OOM' if is_oom(e) else 'ERROR'
        rec['error'] = '%s: %s' % (type(e).__name__, str(e)[:500])
        rec['traceback'] = traceback.format_exc()[-3000:]
        try:
            R.sampler.sample('after_failure')
        except Exception:
            pass
    rec.update(completed=prog, completed_tokens=prog['prefill_tokens'] + prog['decode_steps'],
               peak=R.sampler.result(), wall_s=time.time() - t0, rss_max_bytes=rss_bytes(), provenance=provenance(), mutant=R.mutant)
    save_json(out, rec)
    print('DONE ceiling', R.name, arm, S, rec['outcome'], rec['completed_tokens'], '%.0f MiB' % rec['peak']['peak_mib'], flush=True)


def ceiling_nonfit(model, arm, S, source):
    out = OUT / 'ceiling' / model / ('%s_S%d.json' % (arm, S))
    if out.exists():
        return
    save_json(out, dict(kind='ceiling', model=model, arm=arm, S=S, outcome='NON_FIT_AFTER_OOM', executed=False,
                        oom_source=source, reason='registered larger-rung non-fit inferred from the first OOM of the same arm (SP4G A7 rule); no measurement'))
    print('NONFIT', model, arm, S, flush=True)


# ------------------------------------------------------------------------------------------------ cache accounting (G2)
def g2_account(R, arm, S, tag='g2'):
    out = OUT / tag / R.name / ('%s_S%d.json' % (arm, S))
    if out.exists():
        return
    ids = corpus_ids()[:S]
    g = gpu_ids(ids)
    R.sampler = OwnPidPeak(R.mutant == 6)
    R.sampler.sample('before_alloc')
    rec = dict(kind='g2_account', model=R.name, arm=arm, S=S, cap=S)
    hf = [None]
    with R.session(arm, S, chunk_plan=R.plan(S)) as br:
        R.sampler.sample('after_alloc')
        rec['cache_nbytes'] = br.nbytes()
        rec['fixed_nbytes'] = dict(staging={'%s%s' % (k[0], list(k[1])): int(np.prod(k[1])) * 2 for k in br.c._stage},
                                   encoder=(None if br.c.enc is None else dict(codes=int(np.prod(br.c.enc.codes.shape)), norms=4 * int(np.prod(br.c.enc.scales.shape)))))
        R.prefill(br, g, S, hf_cache=hf)
        torch.cuda.synchronize(); torch.cuda.empty_cache()
        import tensor_cuda as tc
        tc.empty_cache(); torch.cuda.synchronize()
        v = R.sampler.sample('post_prefill_live')
        rec['post_prefill_own_bytes'] = v
        rec['hf_cache_alive'] = hf[0] is not None
        smi = smi_own_mib()
        used, total = R.sampler.device_used()
        rec['instrument_check'] = dict(sampler_mib=(v / 2 ** 20 if v is not None else None), nvidia_smi_own_mib=smi,
                                       device_used_mib=used / 2 ** 20, device_total_mib=total / 2 ** 20)
    rec['peak'] = R.sampler.result()
    rec['provenance'] = provenance(); rec['mutant'] = R.mutant
    save_json(out, rec)
    print('DONE g2', R.name, arm, S, rec['post_prefill_own_bytes'], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('job', choices=['quality-prefill', 'quality-decode', 'free', 'speed', 'ceiling', 'g2', 'g0'])
    ap.add_argument('--model', required=True)
    ap.add_argument('--arms', default='')
    ap.add_argument('--ctx', type=int, default=0)
    ap.add_argument('--windows', default='')
    ap.add_argument('--S', type=int, default=0)
    ap.add_argument('--sp-entry', default='eb3')
    ap.add_argument('--mutant', type=int, default=0)
    ap.add_argument('--tag', default='g2')
    a = ap.parse_args()
    arms = [x for x in a.arms.split(',') if x]
    wids = [int(x) for x in a.windows.split(',') if x]
    print('START', vars(a), 'pid', os.getpid(), flush=True)
    R = Runner(a.model, mutant=a.mutant)
    try:
      with torch.inference_mode():
        if a.job == 'quality-prefill':
            quality_prefill(R, a.ctx, arms, wids)
        elif a.job == 'quality-decode':
            quality_decode(R, arms, wids)
        elif a.job == 'free':
            free_run(R, arms, wids)
        elif a.job == 'speed':
            speed(R, arms[0], a.S, a.sp_entry)
        elif a.job == 'ceiling':
            ceiling(R, arms[0], a.S)
        elif a.job == 'g2':
            g2_account(R, arms[0], a.S, a.tag)
        elif a.job == 'g0':
            g0(R)
    except Exception as e:
        err = dict(error=str(e)[:2000], type=type(e).__name__, args=vars(a), traceback=traceback.format_exc()[-6000:],
                   oom=is_oom(e))
        save_json(OUT / 'errors' / ('%d_%s_%s.json' % (time.time_ns(), a.job, a.model)), err)
        raise
    print('END wall %.1f rss %.2f GB' % (time.time() - T0, rss_bytes() / 1e9), flush=True)


if __name__ == '__main__':
    main()
