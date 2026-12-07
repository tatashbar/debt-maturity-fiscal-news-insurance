"""Exact-budget near-boundary paths independently check the local formula."""
import numpy as np, math, json
from scipy.optimize import root,brentq
from timing import basis,recover
b=.97;g=.2
n,c,H,ng,z=basis()
ws=np.array([1,b,b*b/(1-b)])
def witness(d,smax,eta,face):
    s=smax*(1-.001)
    pp=np.array([1-s,s])
    pbar=np.r_[pp,0.]
    wantface=c*H*np.array([1-s,s/b])
    sp=g+np.array([-1,1])[:,None]*np.array([d,0,0])
    ns=lambda k:(sp+np.sqrt(sp**2+4/k))/2
    k=brentq(lambda k:np.mean((1-ns(k)**2)@ws)-H,1.1,1.6,xtol=1e-15)
    star=ns(k)
    grad=-z+H*pbar/ws
    coeff=2*z*ng+2*H*(1-ng)*pp[0]
    T=float(ws@(grad**2)); grad*=coeff/(2*T)
    def terms(y):
        lab=star+d*(y[0]*np.array([-grad,grad])+y[1])
        cc=lab-sp
        hv=(1-lab**2)@ws
        q=np.array([1,b])/cc[:,:2]
        f=wantface*(1+d*y[2])
        return lab,cc,hv,q,f
    def eq(y):
        _,_,hv,q,f=terms(y)
        return np.r_[(hv-q@f)/d,(hv.mean()-H)/d]
    rr=root(eq,[1,0,0],tol=1e-9)
    assert np.linalg.norm(eq(rr.x),np.inf)<1e-8
    lab,cc,h,q,f=terms(rr.x)
    assert sum(f)<face*c*H
    h1=1-lab[:,1]**2+b*(1-lab[:,2]**2)/(1-b)
    r1=cc[:,1]*h1-eta*f[1]
    assert r1.min()>0
    assert np.max(cc[:,1]*h1)<1.5*n
    # Stable evaluation of log(1+q)-q around the supported optimum.
    v=(lab-star)/(star-sp)
    logloss=np.array([[-sum((-1)**(j+1)*x**j/j for j in range(2,6)) for x in r] for r in v])
    L=float(((logloss+k/2*(lab-star)**2)@ws).mean())
    ell=(1/c**2+k)*coeff**2/(8*T)
    assert abs(L/d**2/ell-1)<.001
    return dict(shock=d,reference_late_share=s,loss_coefficient=L/d**2,analytical_coefficient=ell,retention=eta,face_debt=face,offset_slack=float(r1.min()/n))
if __name__=='__main__':
    out=[witness(x,s,e,f) for x in (.000025,.0001,.00025)
         for s,e,f in [(b*(1.001-1)/(1-b),.92,1.001),(.97,1,2.5)]]
    print(json.dumps(out,indent=2))
