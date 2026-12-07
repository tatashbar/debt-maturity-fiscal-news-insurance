"""Run the empirical calibrations, bootstrap, episode screens and finite certificates."""
from pathlib import Path
import os,subprocess,sys,json,math
p=Path(__file__).resolve().parent
env=os.environ|{'OPENBLAS_NUM_THREADS':'1'}
def run(n):return subprocess.check_output([sys.executable,n+'.py'],cwd=p,env=env).replace(bytes([13,10]),bytes([10]))
def match(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:match(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):match(x,y)
    elif isinstance(a,(float,int)) and not isinstance(a,bool):
        assert math.isclose(a,b,rel_tol=2e-6,abs_tol=1e-8),(a,b)
    else:assert a==b,(a,b)
print(run('verify_calibration').decode().strip(),flush=True)
for script in ('pairs_bootstrap','episodes','episode_checks'):
    match(json.loads(run(script)),json.loads((p/(script+'.json')).read_text()))
    print(script+': reproduced',flush=True)
result=run('certify_estimated_path')
assert result==(p/'finite_estimated.json').read_bytes().replace(bytes([13,10]),bytes([10]))
print('Both fitted-history finite certificates and 60 maturity checks reproduced byte-for-byte.',flush=True)
cfg=json.loads((p/'estimated_path.json').read_text())
r=json.loads((p/'empirical.json').read_bytes().replace(bytes([13,10]),bytes([10])))['rows'][0]
assert abs(float(cfg['rho'])-r['rho'])<1e-14 and len(cfg['relative_profile'])==40
assert abs(float(cfg['peak_news_point'])-r['annual'][r['peak']])<1e-14
for t,amp in enumerate(cfg['relative_profile']):
    peak=r['peak']; expected=r['annual'][t]/r['annual'][peak] if t<peak else r['rho']**(t-peak)
    assert abs(float(amp)-expected)<2e-15
print('Canonical zero-tail finite profile matches the estimated full-precision path.')
