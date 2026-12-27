"""Produce the first panel of Table 4 from the checked counts."""
from pathlib import Path
import sys
from report import read,D
from retention import aggregate

def table():
    rows={(q['ref'],q['method']):q for q in read(D/'total.csv')}
    groups=aggregate()
    lines=[]
    for ref,key,rule,last in [
        ('Raw','rerank','Generator','Raw'),
        ('G','rerank','Generator','Raw'),
        ('G','terminal','Generator','G'),
        ('G','direct','Prefix normalization','G'),
        ('G','best_raw','Raw forecast','G'),
        ('G','best_mean','Max of means','G'),
        ('G','forecast','Forecast (ours)','G')]:
        r=rows[ref,key]
        vals=['Original' if ref=='Raw' else ref,rule,last]
        vals.extend(f"{int(r['pruned'+str(k)]):,}" for k in (1,2,3))
        s=groups[ref,key]
        vals.extend([f"{100*s['kt']/s['tail']:.2f}",f"{100*s['kh']/s['head']:.2f}",
                     f"{100*int(r['overlap'])/(10*int(r['n'])):.2f}",f"{int(r['identical']):,}"])
        vals.extend(r[k] for k in ['full_only','beam_only','tail','head','total'])
        if key=='direct':
            vals[6]=r'\textbf{'+vals[6]+'}'
        if key=='forecast':
            for i in (1,7,8,9):
                vals[i]=r'\textbf{'+vals[i]+'}'
        lines.append(' & '.join(vals)+r' \\')
    return '\n'.join(lines)+'\n'
if __name__=='__main__':
    if len(sys.argv)>1:Path(sys.argv[1]).write_text(table())
    else:print(table(),end='')
