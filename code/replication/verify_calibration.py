from pathlib import Path
import json, os, subprocess, sys
p=Path(__file__).resolve().parent
env=os.environ|{"OPENBLAS_NUM_THREADS":"1"}
def run(f):return subprocess.check_output([sys.executable,f],cwd=p,env=env).replace(bytes([13,10]),bytes([10]))
def near(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x:near(x[k],y[k])
    elif isinstance(x,list):
        assert len(x)==len(y)
        for a,b in zip(x,y):near(a,b)
    elif isinstance(x,(int,float)):assert abs(x-y)<1e-7
    else:assert x==y
print(run('fetch_rz.py').decode().strip())
print(run('verify_checks.py').decode().strip())
r=run('exact_reversal.py');assert r==(p/'exact_reversal.json').read_bytes().replace(bytes([13,10]),bytes([10]))
print("Exact financial reversal certificate: byte-for-byte match.")
near(json.loads(run('empirical.py')),json.loads((p/'empirical.json').read_text()))
print("Historical calibration, joint block draws and absolute welfare table: verified.")
