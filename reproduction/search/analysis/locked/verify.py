"""Standard-library coherence checks. No checkpoint or user-level outcome is required."""
from collections import Counter
from itertools import product
from pathlib import Path
import csv, math, json

HERE=Path(__file__).resolve().parent
def grab(file):
    with (HERE/(file+'.csv')).open() as f:return list(csv.DictReader(f))
def calc():
    names=['beauty','sports','toys','beauty_11','beauty_12']
    weights=grab("validation")
    records=grab("joint_outcomes")
    locked=grab("locked")
    spans=grab('interaction')
    assert len(locked)==6*5*3*3
    assert len(weights)==5*3*8
    assert len(spans)==6*4*3
    chosen={}
    for n,r in product(names,['G','Empty','A']):
        options=[q for q in weights if q['ref']==r and q['name']==n]
        assert len(options)==8 and options[0]['beta']=='0.0'
        w=max([x for x in options if int(x['all_hits'])*100>=95*int(options[0]['all_hits'])],
              key=lambda x:(int(x['tail']),int(x['all_hits']),-float(x['beta'])))
        assert sum(int(z['chosen']) for z in options)==1 and w['chosen']=='1'
        chosen[n,r]=w['beta']
    for row in locked:
        name,r,group=row['name'],row['ref'],row['group']
        ns=names[:3] if name=='original_3' else [name]
        if r in ('Empty','G','A'):assert row['beta']=='/'.join(chosen[k,r] for k in ns)
        i,j=[['full','20','50'].index(row[m]) for m in ['A','B']]
        count=Counter()
        for q in records:
            if q['name'] in ns and q['ref']==r and group in ('all',q['group']):
                b=q['current_f_20_50']
                count[b[i]+b[j]]+=int(q['count'])
        assert count['01']==int(row['only_after']) and count['10']==int(row['only_before'])
        assert count['11']==int(row['both']) and sum(count.values())==int(row['n'])
        assert count['01']+count['11']==int(row['after']) and count['10']+count['11']==int(row['before'])
        assert count['01']-count['10']==int(row['net'])
        assert int(row['lo'])<=int(row['net'])<=int(row['hi'])
        if group=='all':assert int(row['n'])==7000*len(ns)
    for row in spans:
        name,r,group=row['name'],row['ref'],row['group']
        ns=names[:3] if name=='original_3' else [name]
        agg=[]
        for policy in ('raw_f_20_50','current_f_20_50'):
            a=sum((int(q[policy][2])-int(q[policy][1]))*int(q['count']) for q in records if q['name'] in ns and q['ref']==r and group in ('all',q['group']))
            agg.append(a)
        assert [int(row['raw_delta']),int(row['adjusted_delta'])]==agg
        assert agg[1]-agg[0]==int(row['interaction'])
    checks=grab('parity_groups')
    for row in grab('parity'):
        item,=[q for q in checks if all(q[k]==row[k] for k in ['name','width','ref'])]
        assert int(item['tail_changes'])==0
        assert int(item['head_changes'])==int(row['native_hit_disagreements'])
        assert int(item['head_changes'])==int(row['name']=='toys' and row['ref']=='Empty')
        assert int(item['full_scores_minus_native'])==int(item['head_changes'])
        assert float(row['max_logscore_error'])<1e-4
        assert sum(int(row[k]) for k in ('below10','equal10','above10'))==7000
    for row in grab('refill'):
        assert int(row['after'])-int(row['before'])==int(row['net'])
        if row['fill']=='display10':assert int(row['only_before'])==0
    for row in grab('isd_pairs'):
        assert int(row['after'])-int(row['before'])==int(row['only_after'])-int(row['only_before'])==int(row['net'])
        assert int(row['both'])+int(row['only_after'])==int(row['after'])
    for row in grab('tuning'):
        assert int(row['test_tail'])==int(row['hits50'])-int(row['hits20'])
        if row['mode']=='lock_full':
            assert row['b20']==row['b50']==chosen[row['name'],row['ref']]
            for group,key in [('tail','test_tail'),('all','test_all')]:
                c,=[a for a in locked if a['name']==row['name'] and a['ref']==row['ref'] and a['A']=='20' and a['B']=='50' and a['group']==group]
                assert c['net']==row[key]
    assert all(len(t)==128 for d in json.loads((HERE/'timing.json').read_text())['data'].values() for t in d.values())
    print('PASS. Five checkpoint runs. Full-catalog selection and all 270 comparisons verified from hit-pattern counts. Interaction, refill, rank fusion, tuning and latency checks passed.')
if __name__=='__main__':calc()
