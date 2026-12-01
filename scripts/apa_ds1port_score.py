"""Score the twelve complete paired whole-model blocks in each sealed cell."""
import argparse
import itertools
import json
from pathlib import Path
import sys
import numpy as np

def paired(data):
    # Efron and Tibshirani (1993), paired nonparametric bootstrap. The seal fixes the block unit, seed and quantile.
    assert len(data)==12 and np.isfinite(data).all() and (data>0).all()
    sample=np.random.default_rng(20261130).integers(0,12,(50000,12))
    means=data.mean(axis=0)
    resampled=data[sample].mean(axis=1)
    ratios=means[1:]/means[0]
    upper=np.quantile(resampled[:,1:]/resampled[:,:1],.95,axis=0,method='higher')
    return means,ratios,upper


def score(gpu, suffix=''):
    cells={}
    for model,length in [('q17',2048),('q17',8192),('q17',32768),('q4',2048),('q4',8192)]:
        blocks=[];missing=[]
        for idx in range(12):
            d=gpu/f'speed-{model}-{length}-{idx+1:02d}{suffix}'
            if not (d/'exit.json').exists() or json.loads((d/'exit.json').read_text())['exit']!=0:
                missing.append(d.name)
                continue
            roles=('FLASH','SP','SP-tk8')
            expected=list(itertools.permutations(roles))[idx%6]
            actual=json.loads((d/'exit.json').read_text())['arms']
            assert [r for _,r in actual]==list(expected)
            records=[json.loads((d/(role+'-block.json')).read_text()) for role in roles]
            assert all(r['steps']==64 and r['warmup']==8 and len(r['attention_ms'])==32 for r in records)
            assert len({(r['token_sha256'],r['device']) for r in records})==1
            blocks.append(records)
        key=f'{model}/{length}'
        if missing:
            cells[key]=dict(status='unscored',missing=missing)
            continue
        data=np.asarray([[r['ms_per_token'] for r in block] for block in blocks])
        means,ratios,upper=paired(data)
        cells[key]=dict(status='pass' if upper[0]<2 else 'fail',mean_ms=means.tolist(),roles=roles,
            attention_ms=np.mean([[np.mean(r['attention_ms']) for r in block] for block in blocks],axis=0).tolist(),
            ratios=ratios.tolist(),upper95=upper.tolist(),point_at_most_1p10=(ratios<=1.10).tolist())
    return cells

def compact_score(gpu):
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from apa_ds1port_step import check_seal

    manifest=check_seal()
    registration=manifest['compact_timing']
    assert registration['blocks']==12 and manifest['seed']==20261130 and manifest['bootstrap_draws']==50000
    assert registration['upper95_max']==1.05
    builds=json.loads((gpu.parent/'G0_SOURCES.json').read_text())['builds']
    results={}
    for entry in registration['entries']:
        for model,lengths in registration['cells'].items():
            for length in lengths:
                cell=f'{entry}/{model}/{length}'
                blocks=[];missing=[];population=set()
                for idx in range(12):
                    label=f'compact-timing-{entry}-{model}-{length}-{idx+1:02d}'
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
                    assert dispatch['arms']==[[a,''] for a in registration['arm_orders'][idx%2]]
                    pair=[]
                    for arm in ('B','P'):
                        record=json.loads((folder/f'{arm}-compact-block.json').read_text())
                        assert (record['entry'],record['model'],record['length'],record['block'])==(entry,model,length,idx+1)
                        assert record['module']==builds[arm]['module'] and '4070 SUPER' in record['device']
                        assert (record['steps'],record['warmup'])==(64,8)
                        population.add((record['input_sha256'],record['device'],tuple(record['geometry'].items())))
                        pair.append(record['ms_per_call'])
                    blocks.append(pair)
                if missing:
                    results[cell]=dict(status='unscored',missing_or_failed=missing)
                    continue
                assert len(population)==1, (cell,population)
                means,ratios,upper=paired(np.asarray(blocks))
                results[cell]=dict(status='pass' if upper[0]<=registration['upper95_max'] else 'fail',
                                   mean_ms=dict(zip(('B','P'),means.tolist())),
                                   ratio_P_B=float(ratios[0]),upper95=float(upper[0]),blocks=blocks)
    return results

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('gpu',type=Path)
    cli.add_argument('out',type=Path)
    cli.add_argument('--compact',action='store_true')
    cli.add_argument('--round6',action='store_true')
    args=cli.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    result=compact_score(args.gpu) if args.compact else score(args.gpu,suffix='-r6' if args.round6 else '')
    name='compact-timing.json' if args.compact else 'speed.json'
    (args.out/name).write_text(json.dumps(result,indent=2)+'\n')
    sys.exit(0 if all(cell['status']=='pass' for cell in result.values()) else 1)
