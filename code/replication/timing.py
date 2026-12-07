"""Cash timing, financing-polytope corners, and robustness results."""
import itertools,json,math
import numpy as np
from scipy.optimize import brentq
from decimal_intervals import V
def basis(beta=.97,g=.2,debt=.6,nu=1):
    b=1+nu
    n=brentq(lambda n:(n-g)*(1-n**b)/((1-beta)*n)-debt,g+.3,1)
    c=n-g; H=(1-n**b)/(1-beta)
    ng=n/(n+nu*c); z=b*c*n**nu
    return n,c,H,ng,z
def rule(a,p,beta=.97,g=.2,debt=.6,nu=1):
    n,c,H,ng,z=basis(beta,g,debt,nu)
    S=sum(beta**j*v for j,v in enumerate(a)) if not callable(a) else a("sum")
    av=lambda j:a(j) if callable(a) else (a[j] if j<len(a) else 0)
    Ap=2*z*ng*S+2*H*(1-ng)*sum(x*av(j) for j,x in enumerate(p) if x)
    T=z*z/(1-beta)-2*z*H+H*H*sum(x*x/beta**j for j,x in enumerate(p) if x)
    return Ap,T
def recover(a,p,**kw):
    A,T=rule(a,p,**kw); A0,T0=rule(a,[1],**kw)
    return 1-(A/A0)**2*(T0/T)
def vertices(J,eta,M,f,**kw):
    """Small horizons: enumerate every active-set corner. No local optimizer."""
    beta=kw.get('beta',.97)
    n,c,H,_,_=basis(**kw)
    rows=[(-np.eye(J+1)[i],0) for i in range(J+1)]
    rows+=[(np.array([beta**(-j) for j in range(J+1)]),f)]
    if eta:
        for j in range(1,J+1):
            rows.append((np.r_[np.zeros(j),np.ones(J+1-j)],beta**j*(1+M/(c*H))/eta))
    R=np.array([x[0] for x in rows]);b=np.array([x[1] for x in rows])
    for subset in itertools.combinations(range(len(rows)),J):
        try:p=np.linalg.solve(np.vstack([np.ones(J+1),R[list(subset)]]),np.r_[1,b[list(subset)]])
        except np.linalg.LinAlgError:continue
        if (R@p-b).max()<1e-10:yield p
def exact_slack_finite():
    c=json.load(open('certificates.json')); out={}
    for permanent in (False,True):
      for d in (.01,.03,.06):
        a=[x for x in c if x['permanent']==permanent and x['d']==d]
        loss={}
        for J in (0,1,29):
            q=sorted(a,key=lambda x:x['j'])[J]
            if J:
                assert all(x['lower']>q['upper'] for x in a if x['j']<J)
            assert q['face']<1.5 and q['audits']['0.25']['min_D']>0 and q['audits']['0.25']['max_post_par']<1.5
            i=V(*q['indexed_loss'])
            if i.a<0<i.b:i=V(0)
            loss[J]=V(q['lower'],q['upper'])-i
        out[str((permanent,d))]={str(J):(1-loss[J]/loss[0]).tr() for J in (1,29)}
    return out
if __name__=='__main__':
    B=.97
    profiles={f'box_{h}':[1]*h for h in (1,2,4,8,15,30)}
    profiles['delayed_pulse']=[0,1]
    profiles['anticipated_reversal']=[1,-.5]
    profiles['permanent']=lambda j:1/(1-B) if j=="sum" else 1
    P={s:{str(j):recover(a,[0]*j+[1]) for j in (1,2,3,4,7,8,14,15,29)} for s,a in profiles.items()}
    p0=[1]; p1=[0,1]
    robust={str(nu):[recover(profiles['box_1'],p1,nu=nu),recover(profiles['permanent'],[0]*29+[1],nu=nu)] for nu in (.1,.5,1,2,4)}
    assert P['box_1']['1']>.478 and P['box_1']['29']-P['box_1']['1']<.006
    assert P['delayed_pulse']['1']<0<P['delayed_pulse']['2']
    assert P['anticipated_reversal']['1']>P['anticipated_reversal']['29']
    C={}
    for eta in (.25,.92,1):
     for f in (1.001,1.01,1.25,2.5):
      for J,h in ((1,1),(3,1),(3,3),(6,6)):
        vs=list(vertices(J,eta,0,f))
        y=max((recover(profiles.get(f'box_{h}',[1]*h),p),p.tolist()) for p in vs)
        C[str((eta,f,J,h))]={'opt':y[0],'p':y[1],'checked_vertices':len(vs)}
    comp={}
    for q in (.02,.04,.08):
        cash=np.full(30,q);cash[-1]+=1
        p=cash*B**np.arange(30);p/=p.sum()
        comp[str(q)]={'p0':float(p[0]),'recovery':recover(profiles['box_1'],p)}
    out=dict(timing=P,curvature=robust,constrained_vertices=C,regular_coupon=comp,finite=exact_slack_finite())
    print(json.dumps(out,indent=2))
