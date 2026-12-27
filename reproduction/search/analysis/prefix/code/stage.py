"""Build a GPU work directory from a locally authorized archive. No target arrays."""
from pathlib import Path
import json
import hashlib
import shutil
import argparse
import numpy as np

B=Path('results/benchmark')
SRC=B/'sigir_followup/audit_locked_20261227/private_inputs'
CODE=Path(__file__).resolve().parent
LOCK=CODE.parents[1]/'locked'
if not LOCK.exists():
    LOCK=Path('paper/sigir2027/analysis/locked')

def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def stage(stage_dir):
    stage_dir.mkdir(exist_ok=False,parents=True)
    stage_dir.chmod(0o700)
    for fn in ['prefix_cache.py','prefix_select.py','finite.py','finite_summary.py']:
        shutil.copyfile(CODE/fn,stage_dir/fn)
    for fn in ['experiments/benchmark/search.py','experiments/benchmark/common.py',
               'genrec/genrec/modules/t5.py']:
        dest=stage_dir/fn
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(fn,dest)
    inp=stage_dir/'input'
    inp.mkdir()
    for fn in ['validation.csv','provenance.json']:
        shutil.copyfile(LOCK/fn,inp/fn)
    for name,manifest in json.loads((LOCK/'provenance.json').read_text()).items():
        dest=inp/name
        dest.mkdir()
        src=SRC/name
        for fn,k in [('checkpoint.pt','checkpoint'),('references.npz','references')]:
            assert sha(src/fn)==manifest[k]
            shutil.copyfile(src/fn,dest/fn)
        bundle=B/'data'/(name.split('_')[0]+'.npz')
        assert sha(bundle)==manifest['bundle']
        with np.load(bundle) as d, np.load(src/'indices.npz') as ix:
            inputs={'item_tokens':d['item_tokens']}
            for split,subset in [('train','reference'),('valid','valid'),('test','test')]:
                idx=ix[subset].astype('<i8')
                check=manifest['indices'][subset]
                assert len(idx)==check['n']
                assert hashlib.sha256(idx.tobytes()).hexdigest()==check['sha256_little_endian_int64']
                inputs[split]=d[split+'_history'][idx]
            np.savez_compressed(dest/'inputs.npz',**inputs)
        print(name,'verified')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path,help='New, private GPU work directory')
    stage(parser.parse_args().out)
