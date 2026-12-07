"""Refit all reduced-form LPs in moving blocks of dated design/outcome rows."""
import numpy as np,json
from empirical import t,g,y,z,annual,fit,fitted_path,model,lp
def design():
    ix=np.arange(6,len(t)-39)
    ix=ix[(t[ix]>=1890)&(t[ix+39]<=2015.75)]
    X=np.column_stack([np.ones(len(ix)),z[ix]]+[a[ix-j] for j in range(1,5) for a in (z,g,y)])
    Y=g[ix[:,None]+np.arange(40)]
    a=np.isfinite(X).all(axis=1)&np.isfinite(Y).all(axis=1)
    return X[a],Y[a]
def go(b,draws=1999):
    X,Y=design(); n,d=X.shape
    ref=np.linalg.lstsq(X,Y,rcond=None)[0][1]
    assert np.max(abs(lp()[0]-ref))<1e-10
    rng=np.random.default_rng(84822+b)
    rr=[]; irfs=[]; dropped=0
    for _ in range(draws):
        blocks=rng.integers(0,n-b+1,int(np.ceil(n/b)))
        idx=(blocks[:,None]+np.arange(b)).ravel()[:n]
        a,_,rank,_=np.linalg.lstsq(X[idx,:],Y[idx,:],rcond=None)
        if rank<d or np.max(annual(a[1])[:4])<=0:
            dropped+=1; continue
        q=annual(a[1]); i,r=fit(q); f=fitted_path(q,i,r)
        m=model(f,force_positive=True)
        bb=m['gain30']*q[i]**2
        p=(r,m['recovery'],bb,q[i])
        if not np.all(np.isfinite(p)):
            dropped+=1;continue
        rr.append(p);irfs.append(q)
    def quants(a):return np.quantile(a,[.025,.10,.5,.9,.975],axis=0).tolist()
    return dict(length=b,n=n,draws=draws,dropped=dropped,rows='rho,recovery,gain_bp_per_one_pct_of_lagged_potential_gdp_news,peak_purchases_pp',
        quantiles=quants(rr),annual_lp_quantiles=quants(irfs))
if __name__=='__main__':print(json.dumps([go(b) for b in (24,40)],indent=2))
