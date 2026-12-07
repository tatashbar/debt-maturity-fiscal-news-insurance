"""Rerun of the financing-set, timing and reversal checks, compared with the saved outputs."""
from pathlib import Path
import json, os, subprocess, sys
p=Path(__file__).resolve().parent
env=os.environ|{"OPENBLAS_NUM_THREADS":"1"}
def run(f):
    return subprocess.check_output([sys.executable,f],cwd=p,env=env).replace(bytes([13,10]),bytes([10]))
def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):compare(x,y)
    elif isinstance(a,(int,float)):
        assert abs(a-b)<=2e-7,(a,b)
    else:
        try:x,y=float(a),float(b)
        except (ValueError,TypeError):
            assert a==b,(a,b)
        else:assert abs(x-y)<2e-7,(a,b)
print(run('verify_certificates.py').decode().strip())
blob=run('vertices_check.py')
assert blob==(p/'vertices_check.json').read_bytes().replace(bytes([13,10]),bytes([10]))
print("Rational vertices and the directed objective bounds reproduce.")
for f in ('timing','binding_witness','reversal','equal_pv'):
    compare(json.loads(run(f+'.py')),json.loads((p/(f+'.json')).read_bytes().replace(bytes([13,10]),bytes([10]))))
    print(f+': archived checks reproduce.')
