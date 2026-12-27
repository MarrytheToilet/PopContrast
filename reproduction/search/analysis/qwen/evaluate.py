"""Compare exhaustive and finite top-ten sets, reusing the paper's TIGER replay logic."""
import argparse
import csv
import json
import hashlib
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'prefix'/'code'))
from prefix_select import structure, forecasts, surviving_prefixes
from replay import prep, complete_list, beam, tally


def write(f,rows):
    with f.open('w',newline='') as h:
        w = csv.DictWriter(h,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def cache_rows(folder, count):
    buf = []
    for j in range(count):
        with np.load(folder/f'row_{j:04}.npz') as row:
            buf.append(dict(row))
    return {key:np.stack([r[key] for r in buf]) for key in buf[0]}


def compare(args):
    src=args.run/'evaluation'
    cfg=json.loads((args.cache/'config.json').read_text())
    assert cfg['data_sha256']==hashlib.sha256(args.data.read_bytes()).hexdigest()
    assert cfg['adapter_sha256']==json.loads((src/'config.json').read_text())['adapter_sha256']
    n=cfg['users']
    data=dict(np.load(args.data))
    ids=data['legacy_test_idx'][:n]
    sid=data['item_tokens']
    tree=structure(sid)
    prepared=prep(sid)
    parent=tree[0][1][tree[1][2][tree[1][3]]]
    bank=dict(np.load(args.cache/'training.npz'))
    sampled=dict(np.load(src/'sampled_history_scores.npz'))
    assert np.array_equal(sampled['indices'],data['legacy_marginal_idx'][:32])
    bank['ref']=sampled['scores']
    scores=cache_rows(args.cache,n)
    priors=dict(np.load(src/'priors.npz'))
    assert np.allclose(bank['ref'].mean(0),priors['geometric'],rtol=0,atol=1e-5)
    chosen=json.loads((src/'validation_selection.json').read_text())
    archived=dict(np.load(src/'test_top10.npz'))
    assert np.array_equal(ids,archived['indices'][:n])
    history=np.full((n,1),-1,dtype=np.int64)  # repeat recommendations allowed
    y=data['test_target'][ids]
    tail=~data['head_mask'][y].astype(bool)
    audit={**cfg, 'stored_score_max_error':float(scores['audit_max'].max()),
           'stored_score_mean_error':float(scores['audit_mean'].mean()),
           'test_index_sha256':hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest(),
           'histories':len(sampled['indices']), 'catalog_size':len(sid)}
    results=[]
    paired=[]
    for key,ref in [('geometric','Raw'), ('geometric','G'), ('arithmetic','A'), ('null','Empty')]:
        choice='raw' if ref=='Raw' else chosen[key]['budget_5pct']
        beta=0. if choice=='raw' else float(choice.split(':')[1])
        prior=priors[key].astype('d')
        adjust=-beta*(prior-prior.mean())/prior.std(ddof=1)
        offsets=forecasts(tree,bank,prior,beta)
        catalog=complete_list(scores['items'],adjust,history)
        modes=['rerank'] if ref=='Raw' else ['rerank','terminal','forecast']
        if ref=='G':
            modes+=['direct','best_mean']
        for mode in modes:
            bonus=offsets['raw' if mode in ('rerank','terminal') else mode]
            first,second=surviving_prefixes(scores['one'],scores['two'],parent,bonus)
            top,paths=beam(prepared,second,scores['items'],history,adjust,mode!='rerank')
            if mode=='rerank':
                base=top
                prior_top=archived[choice][:n]
                audit[ref+'_archived_overlap']=int((top[:,:,None]==prior_top[:,None,:]).any(2).sum())
            r,_=tally('Qwen1.5B',ref,beta,mode,prepared,catalog,first,second,paths,top,y,tail,base)
            results.append(r)
            matches=(catalog[:,:,None]==top[:,None,:]).any(2).sum(1)
            hit=(top==y[:,None]).any(1)
            for j in range(n):
                paired.append(dict(row=j,ref=ref,method=mode,overlap=int(matches[j]),
                                   group='tail' if tail[j] else 'head',hit=int(hit[j]),
                                   full_hit=int(y[j] in catalog[j])))
            print(ref,mode,r['overlap'],round(r['overlap']*10/n,3),r['tail'],r['head'])
    args.out.mkdir(exist_ok=True,parents=True)
    write(args.out/'results.csv',results)
    write(args.out/'paired.csv',paired)
    (args.out/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(audit)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run',type=Path,default=Path('runs/lcrec_qwen1p5b_beauty_s1_compact'))
    p.add_argument('--data',type=Path,default=Path('results/benchmark/data/beauty.npz'))
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    compare(p.parse_args())
