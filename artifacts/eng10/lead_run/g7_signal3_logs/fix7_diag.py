import importlib.util, json, os, sys, time
tree, n, vis = sys.argv[1], int(sys.argv[2]), sys.argv[3]
sys.path[:0] = [tree + '/tc_signal', tree + '/tensor_cuda']
spec = importlib.util.spec_from_file_location('t7', tree + '/tc_signal/tests/test_fix7_findings.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
env = m._env(CUDA_VISIBLE_DEVICES=vis, PYTHONPATH=tree + '/tc_signal:' + tree + '/tensor_cuda')
keys = ('exit_hook_calls', 'exit_in_flight_at_close', 'exit_runner_closes', 'releases_in_flight')
for i in range(n):
    t0 = time.time()
    try: r, res = m._run(m._EXIT_SCRIPT, 'knob', 'zero', env=env)
    except ValueError as e: print(i, 'RESULT line unparsable (interleaved print)', flush=True); continue
    a = (res or {}).get('after', {})
    print(i, 'rc', r.returncode, 'before', (res or {}).get('before'), {k: a.get(k) for k in keys},
          'load', round(os.getloadavg()[0], 1), 'secs', round(time.time() - t0, 1), flush=True)
    if res is None: print(r.stderr[-800:])
