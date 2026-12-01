"""Score the twelve complete paired whole-model blocks in each sealed cell."""
import itertools
import json
from pathlib import Path
import sys
import numpy as np

def score(gpu):
    # Efron and Tibshirani (1993), paired nonparametric bootstrap. The seal fixes the block unit, seed and quantile.
    cells={}
    for model,length in [('q17',2048),('q17',8192),('q17',32768),('q4',2048),('q4',8192)]:
        blocks=[];missing=[]
        for idx in range(12):
            d=gpu/f'speed-{model}-{length}-{idx+1:02d}'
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
        assert np.isfinite(data).all() and (data>0).all()
        sample=np.random.default_rng(20261130).integers(0,12,(50000,12))
        means=data.mean(axis=0)
        resampled=data[sample].mean(axis=1)
        ratios=means[1:]/means[0]
        upper=np.quantile(resampled[:,1:]/resampled[:,:1],.95,axis=0,method='higher')
        cells[key]=dict(status='pass' if upper[0]<2 else 'fail',mean_ms=means.tolist(),roles=roles,
            attention_ms=np.mean([[np.mean(r['attention_ms']) for r in block] for block in blocks],axis=0).tolist(),
            ratios=ratios.tolist(),upper95=upper.tolist(),point_at_most_1p10=(ratios<=1.10).tolist())
    return cells

if __name__=='__main__':
    dest=Path(sys.argv[2]);dest.mkdir(parents=True,exist_ok=False)
    result=score(Path(sys.argv[1]))
    (dest/'speed.json').write_text(json.dumps(result,indent=2)+'\n')
    sys.exit(0 if all(cell['status']=='pass' for cell in result.values()) else 1)
