"""Score complete paired blocks in each sealed speed or compact timing cell."""
import argparse
import itertools
import json
from pathlib import Path
import sys
import numpy as np

from apa_ds1def_common import CELLS, speed_cell

def paired(data):
    # Efron and Tibshirani (1993), paired nonparametric bootstrap. The seal fixes the block unit, seed and quantile.
    n=len(data)
    assert n in (12,36) and np.isfinite(data).all() and (data>0).all()
    sample=np.random.default_rng(20261130).integers(0,n,(50000,n))
    means=data.mean(axis=0)
    resampled=data[sample].mean(axis=1)
    ratios=means[1:]/means[0]
    upper=np.quantile(resampled[:,1:]/resampled[:,:1],.95,axis=0,method='higher')
    return means,ratios,upper


def score(gpu, suffix='', roles=('FLASH', 'SESSION', 'SP'), *, consumer_cells=(), check_capacity=False):
    cells={}
    for model,length,capacity in [(*cell,None) for cell in CELLS] + list(consumer_cells):
        key=speed_cell(model,length,capacity)
        blocks=[];missing=[]
        for idx in range(12):
            d=gpu/f"speed-{key.replace('/', '-')}-{idx+1:02d}{suffix}"
            if not (d/'exit.json').exists() or json.loads((d/'exit.json').read_text())['exit']!=0:
                missing.append(d.name)
                continue
            expected=list(itertools.permutations(roles))[idx%6]
            actual=json.loads((d/'exit.json').read_text())['arms']
            assert [r for _,r in actual]==list(expected)
            records=[json.loads((d/(role+'-block.json')).read_text()) for role in roles]
            assert all(r['steps']==64 and r['warmup']==8 and len(r['attention_ms'])==32 for r in records)
            if check_capacity or capacity is not None:
                assert {r['cache_capacity'] for r in records}=={capacity or length+104}
            assert len({(r['token_sha256'],r['device']) for r in records})==1
            blocks.append(records)
        if missing:
            cells[key]=dict(status='unscored',missing=missing)
            continue
        data=np.asarray([[r['ms_per_token'] for r in block] for block in blocks])
        means,ratios,upper=paired(data)
        cells[key]=dict(status='pass' if upper[0]<2 else 'fail',mean_ms=means.tolist(),roles=roles,
            attention_ms=np.mean([[np.mean(r['attention_ms']) for r in block] for block in blocks],axis=0).tolist(),
            ratios=ratios.tolist(),upper95=upper.tolist(),point_at_most_1p10=(ratios<=1.10).tolist())
    return cells

def compact_score(gpu, *, null=False):
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from apa_ds1def_step import check_seal

    manifest=check_seal()
    registration=manifest['compact_timing']
    assert registration['blocks']==12 and manifest['seed']==20261130 and manifest['bootstrap_draws']==50000
    assert registration['upper95_max']==1.05
    assert registration['null_upper95_max']==1.05 and registration['warmup_min_ms']==1000
    prefix='compact-null' if null else 'compact-timing'
    roles=('A1','A2') if null else ('B','P')
    arm_orders=registration['null_arm_orders' if null else 'arm_orders']
    def arm(role):
        return ('B',role) if null else (role,'')
    builds=json.loads((gpu.parent/'G0_SOURCES.json').read_text())['builds']
    results={}
    for entry in registration['entries']:
        for model,lengths in registration['cells'].items():
            for length in lengths:
                cell=f'{entry}/{model}/{length}'
                blocks=[];missing=[];population=set()
                repeats=registration['repeats'][cell]
                for idx in range(12):
                    label=f'{prefix}-{entry}-{model}-{length}-{idx+1:02d}'
                    line=manifest['lines'][label]
                    folder=gpu/Path(line['out']).name
                    if not (folder/'exit.json').is_file():
                        missing.append(label)
                        continue
                    dispatch=json.loads((folder/'exit.json').read_text())
                    if dispatch['exit']!=line['expected_live']:
                        missing.append(label)
                        continue
                    assert dispatch['line']==label
                    assert dispatch['arms']==[list(arm(role)) for role in arm_orders[idx%2]]
                    pair=[];pids=[]
                    for role in roles:
                        build, worker_role=arm(role)
                        name='-'.join(filter(None, (build,worker_role,'compact-block.json')))
                        record=json.loads((folder/name).read_text())
                        assert (record['entry'],record['model'],record['length'],record['block'])==(entry,model,length,idx+1)
                        assert record['module']==builds[build]['module'] and '4070 SUPER' in record['device']
                        assert record['steps']==repeats, f"{label}/{role}: steps {record['steps']} != {repeats}"
                        assert record['warmup_ms']>=registration['warmup_min_ms'], (
                            f"{label}/{role}: warmup_ms {record['warmup_ms']} < {registration['warmup_min_ms']}")
                        assert record['role']==worker_role, f"{label}/{role}: unexpected role {record['role']!r}"
                        if null:
                            pids.append(record['pid'])
                        population.add((record['input_sha256'],record['device'],tuple(record['geometry'].items())))
                        pair.append(record['ms_per_call'])
                    if null:
                        assert pids[0]!=pids[1], f"{label}: A1 and A2 share pid {pids[0]}"
                    blocks.append(pair)
                if missing:
                    results[cell]=dict(status='unscored',missing_or_failed=missing)
                    continue
                assert len(population)==1, (cell,population)
                data=np.asarray(blocks)
                means,ratios,upper=paired(data)
                result=dict(mean_ms=dict(zip(roles,means.tolist())),blocks=blocks,
                            median_block_ratio=float(np.median(data[:,1]/data[:,0])),
                            second_slower_blocks=int(np.count_nonzero(data[:,1]>data[:,0])))
                if null:
                    # Schuirmann (1987), equivalence via both one-sided bounds. A14 uses reciprocal ratios and A6.1's bootstrap.
                    _,_,reverse_upper=paired(data[:,::-1])
                    bar=registration['null_upper95_max']
                    result.update(status='pass' if upper[0]<=bar and reverse_upper[0]<=bar else 'fail',
                                  ratio_A2_A1=float(ratios[0]),upper95_A2_A1=float(upper[0]),
                                  upper95_A1_A2=float(reverse_upper[0]))
                else:
                    result.update(status='pass' if upper[0]<=registration['upper95_max'] else 'fail',
                                  ratio_P_B=float(ratios[0]),upper95=float(upper[0]))
                results[cell]=result
    return results


def tri_record(folder, cell, block, arm, registration, builds):
    build, role = arm
    name = '-'.join(filter(None, (build, role, 'compact-block.json')))
    record = json.loads((folder/name).read_text())
    entry, model, length = cell.split('/')
    label = f'{folder.name}/{name}'
    assert (record['entry'], record['model'], record['length'], record['block']) == (entry, model, int(length), block), label
    assert record['module'] == builds[build]['module'] and '4070 SUPER' in record['device'], label
    repeats = registration['repeats'][cell]
    assert record['steps'] == repeats, f"{label}: steps {record['steps']} != {repeats}"
    warmup = registration['warmup_min_ms']
    assert record['warmup_ms'] >= warmup, f"{label}: warmup_ms {record['warmup_ms']} < {warmup}"
    assert record['role'] == role, f"{label}: unexpected role {record['role']!r}"
    return record


def tri_population(blocks):
    return {(r['input_sha256'], r['device'], tuple(sorted(r['geometry'].items())))
            for block in blocks for r in block}


def tri_report(data, roles, blocks):
    ranges = {}
    for when in ('start', 'end'):
        keys = ('cpu', 'gpu_sm_mhz', 'gpu_mem_mhz', 'loadavg_1m', 'loadavg_5m', 'loadavg_15m')
        values = {key: [] for key in keys}
        for block in blocks:
            for record in block:
                diagnostics = record.get('diagnostics')
                snapshot = diagnostics.get(when) if isinstance(diagnostics, dict) else None
                if not isinstance(snapshot, dict):
                    continue
                for key in keys[:3]:
                    value = snapshot.get(key)
                    if isinstance(value, (int, float)) and np.isfinite(value):
                        values[key].append(value)
                try:
                    loads = [float(value) for value in str(snapshot.get('loadavg')).split()[:3]]
                except ValueError:
                    continue
                for key, value in zip(keys[3:], loads):
                    if np.isfinite(value):
                        values[key].append(value)
        ranges[when] = {key: [min(v), max(v)] if v else None for key, v in values.items()}
    return dict(block_roles=roles, diagnostics_ranges=ranges,
                median_block_ratio=float(np.median(data[:,1]/data[:,0])),
                second_slower_blocks=int(np.count_nonzero(data[:,1]>data[:,0])))


def compact_tri_score(gpu, *, null=False):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from apa_ds1def_step import check_seal

    manifest = check_seal()
    registration = manifest['compact_timing']
    n = registration['tri_blocks']
    assert n == 36 and manifest['seed'] == 20261130 and manifest['bootstrap_draws'] == 50000
    assert registration['upper95_max'] == registration['null_upper95_max'] == 1.05
    assert registration['warmup_min_ms'] == 1000
    orders = registration['tri_arm_orders']
    builds = json.loads((gpu.parent/'G0_SOURCES.json').read_text())['builds']
    results = {}
    complete = {}
    for cell in registration['repeats']:
        missing = []
        folders = []
        pairs = []
        for idx in range(n):
            block = idx + 1
            label = f"cost-{cell.replace('/', '-')}-{block:02d}"
            line = manifest['lines'][label]
            folder = gpu/Path(line['out']).name
            exit_path = folder/'exit.json'
            if not exit_path.is_file():
                missing.append(label)
                continue
            dispatch = json.loads(exit_path.read_text())
            assert line['expected_live'] == 0
            if dispatch['exit'] != 0:
                missing.append(label)
                continue
            assert dispatch['line'] == label and dispatch['arms'] == orders[idx % len(orders)], label
            a1, a2 = (tri_record(folder, cell, block, ('B', role), registration, builds) for role in ('A1', 'A2'))
            assert a1['pid'] != a2['pid'], f"{label}: A1 and A2 share pid {a1['pid']}"
            folders.append(folder)
            pairs.append((a1, a2))
        if missing:
            results[cell] = dict(status='unscored', missing_or_failed=missing)
            continue
        population = tri_population(pairs)
        assert len(population) == 1, (cell, population)
        data = np.asarray([[a1['ms_per_call'], a2['ms_per_call']] for a1, a2 in pairs])
        # Schuirmann (1987), two one-sided equivalence bounds as adapted by DS1PORT A14 (2026).
        means, ratios, upper = paired(data)
        _, _, reverse = paired(data[:,::-1])
        bar = registration['null_upper95_max']
        results[cell] = dict(
            status='pass' if upper[0] <= bar and reverse[0] <= bar else 'fail',
            mean_ms=dict(zip(('A1', 'A2'), means.tolist())), blocks=data.tolist(),
            ratio_A2_A1=float(ratios[0]), upper95_A2_A1=float(upper[0]), upper95_A1_A2=float(reverse[0]),
            **tri_report(data, ('A1', 'A2'), pairs),
        )
        complete[cell] = (folders, pairs)
    if null:
        return results

    invalid = [cell for cell, result in results.items() if result['status'] != 'pass']
    if invalid:
        raise ValueError(f"tri P/B refused: invalid or incomplete null in {', '.join(invalid)}")
    for cell, (folders, pairs) in complete.items():
        triples = [(*pair, tri_record(folder, cell, block, ('P', ''), registration, builds))
                   for block, (folder, pair) in enumerate(zip(folders, pairs), 1)]
        population = tri_population(triples)
        assert len(population) == 1, (cell, population)
        data = np.asarray([[record['ms_per_call'] for record in triple] for triple in triples])
        # DS1PORT A6.1's arithmetic means (2026), with A14r2.2's average of the two B arms per block.
        paired_data = np.column_stack((data[:,:2].mean(axis=1), data[:,2]))
        means, ratios, upper = paired(paired_data)
        results[cell] = dict(
            status='pass' if upper[0] <= registration['upper95_max'] else 'fail',
            mean_ms=dict(zip(('B', 'P'), means.tolist())), blocks=data.tolist(),
            ratio_P_B=float(ratios[0]), upper95=float(upper[0]),
            **tri_report(paired_data, ('A1', 'A2', 'P'), triples),
        )
    return results


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('gpu',type=Path)
    cli.add_argument('out',type=Path)
    mode=cli.add_mutually_exclusive_group()
    mode.add_argument('--compact',action='store_true')
    mode.add_argument('--compact-null',action='store_true')
    mode.add_argument('--compact-tri',action='store_true')
    mode.add_argument('--compact-tri-null',action='store_true')
    cli.add_argument('--round6',action='store_true')
    args=cli.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    if args.compact_tri or args.compact_tri_null:
        result=compact_tri_score(args.gpu,null=args.compact_tri_null)
        name='compact-tri-null.json' if args.compact_tri_null else 'compact-tri.json'
    elif args.compact or args.compact_null:
        result=compact_score(args.gpu,null=args.compact_null)
        name='compact-null.json' if args.compact_null else 'compact-timing.json'
    else:
        result=score(args.gpu,suffix='-r6' if args.round6 else '')
        name='speed.json'
    (args.out/name).write_text(json.dumps(result,indent=2)+'\n')
    sys.exit(0 if all(cell['status']=='pass' for cell in result.values()) else 1)
