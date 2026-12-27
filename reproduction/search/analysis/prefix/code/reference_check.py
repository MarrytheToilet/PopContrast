"""Record reconstruction differences from the saved prefix banks."""
from pathlib import Path
import sys
import numpy as np
from report import dump,DATA

def compare(base,name):
    d=np.load(base/'cache'/(name+'.npz'))
    v=d['ref'].astype('d')
    a=np.load(base/'input'/name/'references.npz')
    return dict(name=name,G_max_abs=float(np.abs(v.mean(0)-a['G']).max()),
                A_max_abs=float(np.abs(np.log(np.exp(v).mean(0))-a['A']).max()))

if __name__=='__main__':
    dump('reference_check.csv',[compare(Path(sys.argv[1]),name) for name in DATA])
