"""Strictly sign the effect of offset capacity for arbitrary original books."""
from certify import setup, V, g, Y, H0, W, w, mag, d
from decimal import Decimal
import json,os
rs=json.load(open('raw.json')); cs=json.load(open('certificates.json'))
i=int(os.environ.get('LAST_DELAY',29))
r=next(r for r in rs if r['j']==i and r['permanent'] and r['d']==.03)
crows=[s for s in cs if s['permanent'] and s['d']==.03 and s['j']<=i]
z=crows[-1]
_,_,_,_,gs,k,ss,_=setup(r)
a=[[V(x) for x in row] for row in r['ordinary']]
mu,nu=map(V,r['multipliers'])
wt=w[:i+1]+[W*w[i+1]]; sg=[1,-1]
a=[[a[s][0] if j==i else a[s][1] for j in range(i+2)] for s in range(2)]
ca=[[x-gs[s][0] for x in a[s]] for s in range(2)]
Ha=[sum(v*(1-x.sq()) for v,x in zip(wt,row)) for row in a]
def loss():
    return sum(wt[j]*(((ss[s][0]-gs[s][0])/ca[s][j]).ln()+k/2*(a[s][j].sq()-ss[s][0].sq())) for s in range(2) for j in range(i+2))/2
La=loss();Ga=ca[0][i]*Ha[0]-ca[1][i]*Ha[1]
dual=La+mu*Ga+nu*((Ha[0]+Ha[1])/2-H0)
U=V('4.13')/300
R=(4*U/k).sqrt()
margin=V('.50')
grads=[]
for s in range(2):
    upp=[ss[s][0]+R/v.sqrt() for v in wt]
    cmax=[x-gs[s][0] for x in upp]
    dd=[(k+1/q.sq())/2-2*mu*cmax[i]-mag(nu)-margin for q in cmax]
    dd[i]-=8*mu*upp[i]
    assert all(x.a>0 for x in dd)
    sch=dd[i]-sum((2*mu*upp[j]*(wt[j]/wt[i]).sqrt()).sq()/dd[j] for j in range(i+2) if j!=i)
    assert sch.a>0,sch.tr()
    for j in range(i+2):
        grad=wt[j]*(k*a[s][j]-1/ca[s][j])/2-nu*wt[j]*a[s][j]
        grad+=mu*sg[s]*(-2*a[s][j]*wt[j]*ca[s][i]+(Ha[s] if j==i else 0))
        grads.append(grad/wt[j].sqrt())
gg=sum(x.sq() for x in grads).sqrt()
# h perturbation uses both branch budgets: h_- = H0 - (h_+-H0).
# This makes the actual cross-branch spread direction explicit.
def exclude(test,cap,eta='.92'):
    L=V(test)/300
    if any(V(q['lower']).a<=V(test).b for q in crows[:-1]): return
    eps=((gg+(gg.sq()+2*margin*(L-dual)).sqrt())/margin)
    # an upper bound on each H_s displacement (also valid with only
    # the physical market constraint, since the far-end welfare group is exact)
    span=[2*(sum(wt[j]*a[s][j].sq() for j in range(i+2))).sqrt()*eps+eps.sq() for s in range(2)]
    dh=min(x.b for x in span)
    Hb=[x+V(-dh,dh) for x in Ha]
    cbr=[[ca[s][j]+V(-(eps/wt[j].sqrt()).b,(eps/wt[j].sqrt()).b) for j in range(i+2)] for s in range(2)]
    H29=[sum(wt[j]*(1-a[s][j].sq()) for j in (i,i+1)) for s in range(2)]
    S29=[(2*(sum(wt[j]*a[s][j].sq() for j in (i,i+1))).sqrt()*eps+eps.sq()) for s in range(2)]
    paymax=[(cbr[s][i]*(h+V(-e.b,e.b))/w[i]+V(cap)*Y)/V(eta) for s,(h,e) in enumerate(zip(H29,S29))]
    fmax=max(d(0),min(x.b for x in paymax))
    share=(V(fmax)*w[i]/(cbr[1][i]*Hb[1]))
    # Book-weighted sum of G_j/c_{-,j} vanishes by both funding equations.
    geo=[Hb[0]-Hb[1]*cbr[1][j]/cbr[0][j] for j in range(i+1)]
    duals=[V(row['lower'])/300 for row in crows]
    ms=[V(x['multipliers'][0]) for x in rs if x['permanent'] and x['d']==.03]
    apart=[max(geo[j].a,(((duals[j]-L)/ms[j])/cbr[0][j]).a) for j in range(i+1)]
    head=min(apart[:-1]); late=apart[-1]
    share0=V(min(d(1),share.b))
    mix=min(head,(V(head)+(V(late)-V(head))*share0).a)
    # Use safe margins for the comparison and output the directed endpoints.
    return dict(cutoff_bp=str(test),asset_cap_Y=str(cap),radius=str(eps.b),
               head=str(head),far=str(late),max_far_share=str(share.b),
               contradiction=str(mix),excluded=mix>0)
if __name__=='__main__':
 if i==3:
    lo,hi,cut='.003404','.006807','4.1170125'
 elif i==29:
    lo,hi,cut='.006807','.76','4.0794'
 else:
    raise ValueError("Run for LAST_DELAY=3 or 29")
 ans=exclude(cut,lo)
 assert ans and ans['excluded']
 assert z['audits']['0.92']['min_D']>-float(hi)
 assert max(z['audits']['0.92']['max_post_par'],z['face'])<1.5
 small=next(x for x in crows if x['j']==(2 if i==3 else 3))
 assert small['audits']['0.92']['min_D']>-float(lo)
 positive_benefit=(V(cut)-V(z['upper'])).a
 max_benefit=(V(small['upper'])-V(z['lower'])).b
 assert positive_benefit>0
 ans.update(periods=i+1,high_cap=hi,minimum_gain_bp=str(positive_benefit),maximum_gain_bp=str(max_benefit),
        slack_min_bill_Y=z['audits']['0.92']['min_D'],earlier_witness_delay=small['j'])
 print(json.dumps(ans,indent=2))
