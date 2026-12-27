"""Export just timing and list fingerprints, without the individual recommendation lists."""
from pathlib import Path
import json,hashlib,statistics,sys
import numpy as np
d=Path(__file__).resolve().parent
for name in sys.argv[1:] or ['beauty','sports','toys','beauty_11','beauty_12']:
    doc=json.loads((d/(name+'_finite.json')).read_text())
    fp=hashlib.sha256(json.dumps(doc['top'],sort_keys=True).encode()).hexdigest()
    ms=doc['ms']
    print(json.dumps([name,fp,len(ms['rerank']),sum(sum(a) for a in doc['disagreements'].values()),
          *[round(statistics.median(ms[m]),3) for m in ('rerank','terminal','forecast')]]))
