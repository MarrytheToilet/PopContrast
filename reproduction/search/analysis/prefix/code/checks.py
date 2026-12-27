"""Check the counterexample, fixed budgets and effective denominators using the archive."""
import math
from collections import Counter
from pathlib import Path
import sys
from report import verify,read,D,DATA
from display import table
from retention import aggregate

def example():
    # Rows are histories. Each column has the same marginal in the two arrays.
    a=[4,3,2,1]
    b=[4,4,1,1]
    c=[3,3,2,2]
    x=[a[i:]+a[:i] for i in range(4)]
    y=[b,c,b[::-1],c[::-1]]
    assert all(sum(r)==10 for r in x+y)
    for u,v in zip(zip(*x),zip(*y)):
        assert sorted(u)==sorted(v)==[1,2,3,4]
    def best(rows):
        return sum(math.log(max(r)/10) for r in rows)/4
    delta=best(x)-best(y)
    assert math.isclose(delta,math.log(4/3)/2)
    print('Matched marginals, forecast difference',round(delta,6))

def check():
    verify()
    groups=aggregate()
    g=[groups["G",m] for m in ("rerank","terminal","direct","forecast")]
    assert all((s["tail"],s["head"])==(54782,155218) for s in g)
    assert [(s["kt"],s["kh"]) for s in g]==[(48262,142670),(50440,143570),
                                            (52221,145313),(51762,150331)]
    post,last,direct,forecast=g
    assert (forecast["kt"]-post["kt"],forecast["kh"]-post["kh"])==(3500,7661)
    assert (forecast["kt"]-direct["kt"],forecast["kh"]-direct["kh"],
            forecast["exact"]-direct["exact"])==(-459,5018,1881)
    print("Verified all 95 histograms and the retention breakdown for Table 4.")
    base={(r['name'],r['ref'],r['method']):r for r in read(D/'results.csv')}
    assert len(base)==95
    res={(r['ref'],r['method']):r for r in read(D/'total.csv')}
    assert len(res)==19
    counts=Counter()
    allocated=read(D/'allocations.csv')
    assert len(allocated)==45
    for r in allocated:
        f=int(r['first'])
        assert f+int(r['second'])==40
        k=(r['name'],r['ref'],r['method'])
        assert k in base and k[0] in DATA[:3]
        assert r['beta']==base[k]['beta'] and r['full_tail']==base[k]['full_tail']
        if f==20:assert all(r[j]==base[k][j] for j in r if j in base[k])
        assert int(r['overlap'])+sum(int(r['pruned'+str(i)]) for i in (1,2,3))==70000
        assert int(r['tail'])==int(r['full_tail'])-int(r['full_only'])+int(r['beam_only'])
        assert int(r['total'])==int(r['tail'])+int(r['head'])
        counts[k+(f,)]+=1
    assert len(counts)==45
    for f in (10,15,20,25,30):
        print(f,40-f,end='   ')
        for ref,mode in [('Raw','rerank'),('G','rerank'),('G','terminal')]:
            z=[r for r in allocated if int(r['first'])==f and r['ref']==ref and r['method']==mode]
            assert len(z)==3
            q={k:sum(int(r[k]) for r in z) for k in ('overlap','tail','head')}
            print(ref,mode,f"{q['overlap']/2100:.2f}%",q['tail'],q['head'],end='   ')
        print()
    audit=read(D/'parity.csv')
    assert sum(int(r['finite_examples']) for r in audit)==498
    assert all(not int(r['raw_list_discrepancies']) for r in audit)
    for c in ['G_terminal','G_direct','G_best_raw']:
        def summed(k):return sum(int(r[c+'_'+k]) for r in audit if r['name'] in DATA[:3])
        assert summed('gain')-summed('loss')==int(res['G','forecast']['tail'])-int(res['G',c[2:]]['tail'])
    assert sum(int(r['wide_agreement']) for r in audit if r['name'] in DATA[:3])==206213
    for name in DATA:
        assert int(base[name,'G','forecast']['overlap'])>max(int(base[name,'G',m]['overlap']) for m in ['rerank','direct','terminal','best_mean','best_raw'])
    fresh=read(D/'sensitivity.csv')
    assert len(fresh)==9
    for name in DATA[:3]:
        for method in ('rerank','terminal','forecast'):
            q,=[x for x in fresh if x['name']==name and x['method']==method]
            a=base[name,'G',method]
            assert q['tail']==a['tail'] and q['beta']==a['beta']
            assert abs(int(q['overlap'])-int(a['overlap']))<=10
    for method in ('rerank','terminal','forecast'):
        assert sum(int(r['head']) for r in fresh if r['method']==method)==int(res['G',method]['head'])
    print('All nine recomputed-reference tail counts and three pooled head counts match.')
    if len(sys.argv)>1:
        assert table()==Path(sys.argv[1]).read_text()
        print('Table 4 upper panel matches the stored aggregates.')
    example()
if __name__=='__main__':check()
