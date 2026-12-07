"""Annual response from quarterly Ramey-Zubairy author data; model mapping."""
import numpy as np, json
from scipy.optimize import minimize_scalar
from timing import basis
v=np.genfromtxt('rzdatnew.csv',delimiter=',',names=True)
t=v['quarter']; pot=v['rgdp_pott6']
g=v['ngov']/v['pgdp']/pot
y=v['rgdp']/pot
z=np.r_[np.nan,(v['news'][1:]/(v['pgdp'][:-1]*pot[:-1]))]
B=.97
def lp(start=1890,end=2015.75,hor=40,lags=4,exclude=None,spec='level',quiet=False):
    ix=np.arange(lags+2,len(t)-hor+1)
    ix=ix[(t[ix]>=start)&(t[ix+hor-1]<=end)]
    if exclude is not None:
        lo,hi=exclude
        # No estimation row whose outcome/control window intersects omitted dates.
        ix=ix[(t[ix+hor-1]<lo)|(t[ix-lags]>hi)]
    base=np.column_stack([np.ones(len(ix)),z[ix]]+[a[ix-j] for j in range(1,lags+1) for a in (z,g,y)])
    jx=ix[:,None]+np.arange(hor)
    if spec=='level': yy=g[jx]
    elif spec=='change': yy=(v['ngov'][jx]/v['pgdp'][jx]-(v['ngov'][ix-1]/v['pgdp'][ix-1])[:,None])/pot[ix-1,None]
    else: raise ValueError(spec)
    ok=np.isfinite(base).all(axis=1)&np.isfinite(yy).all(axis=1)
    ix,base,yy=ix[ok],base[ok],yy[ok]
    assert len(ix)>70
    xs=np.linalg.pinv(base)
    sols=xs@yy
    # Multiplier-block sensitivity preserving the full horizon covariance.
    contrib=xs[1,:,None]*(yy-base@sols)
    return sols[1],contrib,t[ix]
def annual(q):return q.reshape(-1,4).mean(axis=-1)
def fit(ann,flen=5):
    peak=int(np.argmax(ann[:4]))
    vals=ann[peak:peak+flen]/ann[peak]
    times=np.arange(len(vals))
    f=minimize_scalar(lambda r:np.sum((vals-r**times)**2),bounds=(.00001,.99999),method='bounded')
    return peak,float(f.x)
def model(a,normal=True,last=29,force_positive=False,nu=1,return_closure=False):
    n,c,H,ng,z=basis(nu=nu)
    h=c**-2+nu/(c*n)
    aa=np.array(a,dtype=float)
    if force_positive:aa=np.maximum(aa,0)
    if normal:aa/=np.max(abs(aa))
    tots=sum(B**j*v for j,v in enumerate(aa))
    a0=2*z*ng*tots
    rates=[a0+2*H*(1-ng)*(aa[j] if j<len(aa) else 0) for j in range(last+1)]
    norm=[z*z/(1-B)-2*z*H+H*H/B**j for j in range(last+1)]
    l=[h*x*x/(8*y)*(.01*n)**2*300 for x,y in zip(rates,norm)]
    if min(rates)<0<max(rates):val=0
    else:val=min(l)
    return dict(bill=l[0],gain30=l[0]-val,recovery=(1-val/l[0]),best=int(np.argmin(l)),rate_min=min(rates),rate_max=max(rates))
def fitted_path(a,peak,r):
    out=list(a[:peak])+[a[peak]*r**h for h in range(180)]
    return out
def block_band(q,contrib,dates,block=24):
    rng=np.random.default_rng(713+block)
    tick=np.round(dates*4).astype(int)
    sims=[]
    for _ in range(650):
        off=int(rng.integers(0,block))
        _,ix=np.unique((tick+off)//block,return_inverse=True)
        mult=rng.choice([-1.,1.],int(ix.max()+1))[ix]
        ann=annual(q+mult@contrib)
        if max(ann[:4])<=0:continue
        peak,r=fit(ann)
        sims.append([r,model(fitted_path(ann,peak,r),force_positive=True)['recovery']])
    return {'kept':len(sims),'q10_q90':np.quantile(sims,[.1,.9],axis=0).tolist()}
def example(name='baseline',**kw):
    q,c,dates=lp(**kw)
    a=annual(q)
    peak,r=fit(a)
    fp=fitted_path(a,peak,r)
    ans=dict(spec=name,quarterly=q.tolist(),annual=a.tolist(),peak=peak,rho=r,estim_start=float(dates[0]),estim_end=float(dates[-1]),n=len(dates),
        fitted=model(fp,force_positive=True),raw=model(a),raw_nonnegative=model(a,force_positive=True),
        fitted_undelayed=model([r**h for h in range(180)]),fitted_short_fit=model(fitted_path(a,*fit(a,4)),force_positive=True))
    if name=='baseline':ans['blocks']={str(k):block_band(q,c,dates,k) for k in (24,40)}
    return ans
def table():
    profiles={f'{h}-year pulse':[1.]*h for h in (1,2,4,8)}
    profiles['permanent']=[1.]*1000
    rows={}
    for label,a in profiles.items():
        main=model(a)
        if label!='permanent':
            h=len(a)
            fo=model(a,last=h)
            main['first_after_share']=fo['recovery'];main['first_after_recovered_bp']=fo['gain30']
            ins=model(a,last=h-1)
            main['last_inside_share']=ins['recovery'];main['last_inside_recovered_bp']=ins['gain30']
        rows[label]=main
    return rows
if __name__=='__main__':
    y=[example(),example('postwar',start=1947),example('drop_wwii_windows',exclude=(1939,1946.75)),example('eight_lags',lags=8),
       example('change',spec='change'),example('shorter_common',hor=32)]
    print(json.dumps(dict(rows=y,table=table()),indent=2))
