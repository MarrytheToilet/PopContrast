"""Summarize the three original datasets. Additional Beauty runs stay separate."""
import csv, json, math
from collections import defaultdict
from pathlib import Path
D=Path(__file__).resolve().parent.parent
E=Path('results/benchmark/sigir_followup/prefix_20261227')
DATA=['beauty','sports','toys','beauty_11','beauty_12']
def read(file):
    with file.open() as f:return list(csv.DictReader(f))
def dump(filename,rows):
    with (D/filename).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def combine(records):
    items=defaultdict(list)
    for r in records:
        if r['name'] in DATA[:3]:items[r['ref'],r['method']].append(r)
    out=[]
    for (ref,method),rows in items.items():
        assert len(rows)==3
        agg=dict(ref=ref,method=method)
        for k in rows[0]:
            if k not in ('beta','name','ref','method'):
                agg[k]=sum((float if k=='dcg' else int)(r[k]) for r in rows)
        agg['agreement_pct']=round(10*agg['overlap']/agg['n'],3)
        agg['ndcg_pct']=round(100*agg['dcg']/agg['n'],4)
        out.append(agg)
    return out
def verify():
    raw=read(D/'results.csv')
    assert len(raw)==95
    for r in raw:
        x={key:int(r[key]) for key in r if key not in ('ref','method','beta','name','dcg')}
        assert x['n']==7000 and x['tail']+x['head']==x['total']
        assert x['tail']==x['full_tail']-x['full_only']+x['beam_only']
        assert x['overlap']+sum(x['pruned'+str(i)] for i in range(1,4))==10*x['n']
        assert sum(x['missing'+str(i)] for i in range(1,4))==x['full_only']
        baseline=next(q for q in raw if q['name']==r['name'] and q['ref']==r['ref'] and q['method']=='rerank')
        assert int(baseline['tail'])+x['gains']-x['losses']==x['tail']
    out=combine(raw)
    assert [{k:str(v) for k,v in row.items()} for row in out]==read(D/'total.csv')
    audit=read(D/'parity.csv')
    assert len(audit)==5
    server={json.loads(line)[0]:json.loads(line)[1:] for line in (D/'finite.jsonl').read_text().splitlines()}
    for r in audit:
        fp,n,diff,*ms=server[r['name']]
        assert fp==r['local_digest'] and not diff
        assert n+10==int(r['finite_examples'])
    print('Verified 95 results and all five direct beam fingerprints.')
def show(out):
    print('ref  mode        first/second/final cap    missing T   agreement  tail  head all  ndcg   exact    +/-')
    for q in out:
        print(q['ref'].ljust(6),q['method'].ljust(10),*[q[k] for k in
             'pruned1 pruned2 pruned3 missing1 missing2 missing3 agreement_pct tail head total ndcg_pct identical gains losses'.split()])
if __name__=='__main__':
    import sys
    if '--collect' in sys.argv:
        raw=[q for n in DATA for q in read(E/(n+'_summary.csv'))]
        dump('results.csv',raw)
        dump('parity.csv',[q for n in DATA for q in read(E/(n+'_audit.csv'))])
        dump('total.csv',combine(raw))
    if '--preview' in sys.argv:
        show(combine([q for n in DATA[:3] for q in read(E/(n+'_summary.csv'))]))
    else:
        verify()
        show(read(D/'total.csv'))
