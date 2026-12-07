"""Re-normalize the two news paths to the same discounted expenditure."""
from certify import certify,V
from solve import solve
import json
A=[(.03,False,j,".007") for j in range(30)]+[(.0009,True,j,".004") for j in range(30)]
ans={}
for d,p,_,_ in (A[0],A[-1]):
    rows=[certify(solve(size,j,mode),u) for size,mode,j,u in A if p==mode and size==d]
    j=min(rows,key=lambda q:q['lower'])
    assert j['j']==29 and j['face']<1.5 and j['audits']['0.25']['min_D']>0
    assert j['audits']['0.25']['max_post_par']<1.5
    assert j['indexed_loss'][0]<0<j['indexed_loss'][1]
    gain=V(min(x['lower'] for x in rows),j['upper'])
    bill=V(rows[0]['lower'], rows[0]['upper'])
    ans[str(p)]={'impact_Y':d,'gain_bp':gain.tr(),'recoverable_share':(1-gain/bill).tr()}
ans['ratio_permanent_to_pulse']=(V(*ans['True']['gain_bp'])/V(*ans['False']['gain_bp'])).tr()
print(json.dumps(ans,indent=2))
