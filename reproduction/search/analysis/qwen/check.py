"""Recompute Table 5 and the 15 paired TIGER comparisons with the standard library."""
from pathlib import Path
import argparse
import csv
import json

D=Path(__file__).resolve().parent
T=D.parent/'prefix'
REFS=['G','A','Empty']
POLICIES=['rerank','terminal','forecast']


def read(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def verify_tiger():
    records=read(T/'results.csv')
    x={(v['name'],v['ref'],v['method']):v for v in records}
    names=sorted(set(r[0] for r in x))
    assert len(names)==5 and len(x)==len(records)==95
    for control in ['rerank','terminal','best_mean','direct']:
        pairs=[]
        for run in names:
            for ref in (['G'] if control=='direct' else REFS):
                f=x[run,ref,'forecast']
                b=x[run,ref,control]
                assert f['n']==b['n']=='7000' and f['beta']==b['beta']
                pairs.append((10*(int(f['overlap'])-int(b['overlap']))/int(f['n']),
                              int(f['tail'])-int(b['tail'])))
        overlap,tail=zip(*pairs)
        assert min(overlap)>0
        wtl=[sum(v>0 for v in tail),sum(v==0 for v in tail),sum(v<0 for v in tail)]
        print(control,len(pairs),f'overlap +{min(overlap):.2f} to +{max(overlap):.2f} pp, tail W/T/L',wtl)
        assert wtl==dict(rerank=[15,0,0],terminal=[5,3,7],best_mean=[5,6,4],direct=[2,1,2])[control]


def verify_rows(folder,n):
    records=read(folder/'results.csv')
    audit=json.loads((folder/'audit.json').read_text())
    assert audit['users']==n and audit['histories']==32 and audit['catalog_size']==12101
    paired=read(folder/'paired.csv')
    out={(r['ref'],r['method']):r for r in records}
    assert len(out)==len(records)==12 and len(paired)==n*len(records)
    assert len({r['row'] for r in paired})==n
    for (ref,mode),r in out.items():
        assert float(r['beta'])=={'Raw':0.,'G':.5,'A':1.,'Empty':1.}[ref]
        assert int(r['n'])==n
        vals=[q for q in paired if q['ref']==ref and q['method']==mode]
        assert [int(v['row']) for v in vals]==list(range(n))
        overlap=[int(q['overlap']) for q in vals]
        assert all(0<=v<=10 for v in overlap)
        assert sum(overlap)==int(r['overlap'])==10*n-sum(int(r['pruned'+str(i)]) for i in (1,2,3))
        assert overlap.count(10)==int(r['identical'])
        for g in ('tail','head'):
            assert sum(int(q['hit']) for q in vals if q['group']==g)==int(r[g])
        tail=[v for v in vals if v['group']=='tail']
        assert len(tail)==int(r['n_tail'])
        assert sum(int(v['full_hit']) for v in tail)==int(r['full_tail'])
        assert sum(v['hit']=='0' and v['full_hit']=='1' for v in tail)==int(r['full_only'])
        assert sum(v['hit']=='1' and v['full_hit']=='0' for v in tail)==int(r['beam_only'])
        assert int(r['total'])==int(r['head'])+int(r['tail'])
    return out


def cross_table(qwen):
    tiger={(r['ref'],r['method']):r for r in read(T/'total.csv')}
    lines=[]
    for model,group in [('TIGER',tiger),('Qwen',qwen)]:
        if lines: lines.append(r'\midrule')
        for k,ref in enumerate(REFS):
            rows=[group[ref,m] for m in POLICIES]
            overlaps=[int(r['overlap'])*10/int(r['n']) for r in rows]
            val=[model if k==0 else '',ref if ref!='Empty' else 'E']
            val+=[(r'\textbf{'+f'{v:.2f}'+'}') if v==max(overlaps) else f'{v:.2f}' for v in overlaps]
            val+=[r['tail'] for r in rows]
            lines.append(' & '.join(val)+r' \\')
    return '\n'.join(lines)+'\n'


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--write',action='store_true')
    args=parser.parse_args()
    verify_tiger()
    q=verify_rows(D,512)
    alt=verify_rows(D/'ieee',32)
    main=read(D/'paired.csv')
    subset=read(D/'ieee'/'paired.csv')
    assert q['G','rerank']['pruned1']=='138'
    assert int(q['G','rerank']['pruned2'])+int(q['G','rerank']['pruned3'])==248
    assert [int(q['G',k]['identical']) for k in POLICIES]==[281,308,398]
    assert [int(q['G',k]['tail']) for k in POLICIES]==[5,5,5]
    assert int(q['Raw','rerank']['pruned1'])==180
    counts={(r['ref'],r['method'],r['row']):int(r['overlap']) for r in main}
    for item in subset:
        if item['method'] in POLICIES and item['ref'] in REFS:
            assert counts[item['ref'],item['method'],item['row']]==int(item['overlap'])
    gains=[counts['G','forecast',str(i)]-counts['G','terminal',str(i)] for i in range(512)]
    assert (sum(x>0 for x in gains),sum(x<0 for x in gains))==(149,24)
    assert len({(r['row'],r['hit']) for r in main if r['ref']=='G' and r['method'] in POLICIES and r['group']=='tail'})==276
    for ref in REFS:
        assert int(q[ref,'forecast']['overlap'])>int(q[ref,'terminal']['overlap'])>int(q[ref,'rerank']['overlap'])
        for meth in POLICIES:
            def matched(pool):
                return sum(int(r['overlap']) for r in pool if r['ref']==ref and r['method']==meth and int(r['row'])<32)
            print(ref,meth,'first 32 overlap counts',matched(main),matched(subset))
    tex=D.parents[1]/'tables'/'transfer.tex'
    result=cross_table(q)
    if args.write: tex.write_text(result)
    assert tex.read_text()==result
    print('Verified both Qwen passes, 15 TIGER comparisons and Table 5.')
