"""Independent defense-share validation, plus the dated-news identification check."""
import csv,json
from timing import basis
C=.0; D=.0
n,c,H,ng,z=basis(); C=2*z*ng; D=2*H*(1-ng); beta=.97
def calc(x):
    S=sum(beta**j*a for j,a in enumerate(x))
    A=[C*S+D*a for a in x]
    return {'discounted_cost':S,'first':x[0],'scores':A,'strict_span':min(A)<0<max(A)}
d={int(r['observation_date'][:4]):float(r['A824RE1A156NBEA'])
    for r in csv.DictReader(open('BEA_Defense_Share.csv')) if r['A824RE1A156NBEA'] not in ('','.')}
s=[calc([1.,0,0]),calc([1.,-3,3/beta])]
assert s[0]['discounted_cost']==s[1]['discounted_cost'] and not s[0]['strict_span'] and s[1]['strict_span']
raw=json.load(open('episodes.json'))
assert len(raw)==36 and not any(x['span'] for x in raw)
rf=dict(wwii=[d[1939],d[1944],min(d[q] for q in range(1946,1950))],
        korea=[d[1949],d[1953],min(d[q] for q in range(1954,1959))])
assert rf['wwii'][2]>rf['wwii'][0] and rf['korea'][2]>rf['korea'][0]
print(json.dumps(dict(timing_identification=s,BEA_anchor_peak_trough=rf,verified_episode_screens=len(raw)),indent=2))
