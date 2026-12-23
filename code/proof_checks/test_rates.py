# Tests of Appendix E (nu=1).  A: pointwise inequalities.  B: the explicit upper-bound plans, checked exactly
# (both budgets, mean, every limit at every date), loss / rate bounded.  C: numerical optimum over all plans and
# all positive books, loss / rate bounded above AND below.
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import brentq, minimize
from econ import Econ
lp=lambda x:np.maximum(np.log(x),0)
def rateJ(d,eta,th,M,e): BB=1/(1-e.beta)+M/e.c; return min(d*d,eta*d/BB+(th*(1+lp(d/th)) if th>0 else 0))
def rateZ(d,eta,m): return min(d*d,eta*d*(1+np.log(1/max(eta,m))))
def pointwise():
    rng=np.random.default_rng(2)
    for nu in (.3,.5,1,2,4):
        e=Econ(nu); g=e.g+rng.uniform(-.02,.02,200000); k=e.k0*rng.uniform(.98,1.02); ns=e.lab(k,g); cs=ns-g
        n=np.where(rng.random(g.size)<.5,g+cs*10**rng.uniform(-12,0,g.size),ns*10**rng.uniform(0,4,g.size))
        l=e.ell(k,n,ns,g); r=e.c/4; mu1=4/(9*e.c**2); far=abs(n-ns)>r
        near=~far; assert np.all(l[near]>=mu1/2*(n-ns)[near]**2-1e-14)
        assert np.all(l[far]>=mu1*r/2*abs(n-ns)[far]*(1-1e-12))
        C=np.max(abs(n**(1+nu)-ns**(1+nu))[far]/l[far]); print(f"  nu={nu}: sup over far cells of |n^(1+nu)-n*^(1+nu)|/loss = {C:.2f} (finite)"); assert C<1e3
        if nu==1:
            bad=n-g<cs/2; b1=k*(cs/2)**2/2; C0=k*ns**2/2; b2=b1/(1+b1+C0)
            assert np.all(l[bad]>=(b2*(1+np.log(cs/(n-g))))[bad]); print("  bad cells: loss >= b2[1+log(c*/c)] with b2=b1/(1+b1+C0): ok")
def plan(e,a,d,eta,M,N,F,Mshave,full=False):
    """bill + zero at N; returns loss, min slack, residuals. Mshave: use the reduced path at dates >=K"""
    T=N+600; be=e.beta; t=np.arange(T); w=be**t; w[-1]/=(1-be); aa=np.array([a(i) for i in t],float)
    G=np.vstack([e.g-d*aa,e.g+d*aa]); k,ns=e.indexed(G,w); cs=ns-G; q=1/cs
    Hs=(w*(1-ns**2)).sum(1); Lam=Hs[0]-Hs[1]; cH=e.c*e.H
    phi=min((F-cH)/2,e.c/4); th=be**N; qb=q[:,0].mean(); Dq=q[1,0]-q[0,0]
    hmin=.5*e.H
    def low(x):
        tau=th*phi/cs[1,N]+x; c=cs[0].copy()
        if Mshave:
            idx=np.arange(2,N); hot=eta*tau/be**idx>hmin        # dates from K on
            idx=idx[hot]; c[idx]=np.minimum(cs[0,idx],M*be**idx/(2*eta*tau))
        c[N]=th*phi/tau; return c,tau
    def P(x): c,_=low(x); n=c+G[0]; return np.sum(w*(ns[0]**2-n**2))
    b=lambda x:(e.H-th*phi/cs[1,N]-x/2)/qb
    f=lambda x:Lam+P(x)+b(x)*Dq-x
    x=brentq(f,Lam*(1-1e-12),200*d,xtol=1e-18,rtol=1e-14)
    c,tau=low(x); y=P(x)/(2*be); n=ns.copy(); n[0]=c+G[0]; n[:,1]=np.sqrt(ns[:,1]**2+y); C=n-G; keep=C[0,1]; C[0]=c; C[0,1]=keep
    H=(w*(1-n**2)).sum(1); faces=np.zeros(T); faces[0]=b(x); faces[N]=phi
    B=(w*faces/C)[:,:N+1].sum(1); res=max(abs(H-B).max(),abs(H.mean()-e.H))
    tail=np.cumsum((w*(1-n**2))[:,::-1],1)[:,::-1]; tt=np.arange(1,N+1)
    Rm=tail[:,tt]/be**tt; Sm=eta*th*phi/C[:,[N]]/be**tt; D=C[:,tt]*(Rm-Sm)
    slack=min((D+M).min(),F-faces.sum(),1/(1-be)+F-(np.maximum(D,0)+eta*phi).max(),(1-n).min()+0, C.min())
    # pointwise loss from consumption itself, so that very small consumption is not lost in rounding
    dC=C-cs; ll=-np.log(C/cs)+k*(ns*dC+dC**2/2); small=abs(dC)<1e-3; ll[small]=e.ell(k,ns+dC,ns,G)[small]
    bills=e.h/8*e.AT(np.array([1.]),aa,np.sum(w*aa))[0]**2/e.AT(np.array([1.]),aa,0)[1]*d*d   # Theorem 1 at a book of bills
    if full: return .5*np.sum(w*ll),slack,np.log(C/cs),faces
    return min(.5*np.sum(w*ll),1.1*bills),slack,res/d
def upper():
    prof={'pulse':lambda i:float(i==0),'permanent':lambda i:1.,'geometric .8':lambda i:.8**i,'delayed':lambda i:float(i==1)}
    for be in (.97,.6):
        e=Econ(1,be); F=1.5*e.c*e.H
        for nm,a in prof.items():
            tot=[]
            for d in (1e-3,1e-4,1e-5,1e-6):
              rat=[];rz=[];sl=1;rs=0
              for eta in d*np.array([.3,1e-2,1e-4]):
                for M in (.1*e.c,1.*e.c):
                    for th in d*d*np.array([.5,1e-2,1e-4,1e-7]):
                        N=int(np.ceil(np.log(th)/np.log(be))); L,s,r=plan(e,a,d,eta,M,N,F,True)
                        rat.append(L/rateJ(d,eta,be**N,M,e)); sl=min(sl,s); rs=max(rs,r)
                for m in (0,eta/3,eta,30*eta,np.sqrt(eta),1.):
                    if m<=eta:
                        N=int(np.floor(np.log(12*eta*d)/np.log(be))) if be<.9 else int(np.floor(np.log(4*eta*d)/np.log(be)))
                        ok=False
                        while not ok:                       # K0: smallest that keeps residual bills nonnegative
                            L,s,r=plan(e,a,d,eta,m*e.c,N,F,False); ok=s>=0; N-=0 if ok else 1
                    else:
                        N=int(np.ceil(2*np.log(eta*d)/np.log(be))); L,s,r=plan(e,a,d,eta,m*e.c,N,F,True)
                    rz.append(L/rateZ(d,eta,m)); sl=min(sl,s); rs=max(rs,r)
              print(f"  beta={be} {nm:13s} d={d:.0e} joint: loss/rate in [{min(rat):.3g},{max(rat):.3g}]  zero-asset: [{min(rz):.3g},{max(rz):.3g}]  min slack {sl:.2e}  max residual/d {rs:.1e}")
              assert sl>=0 and rs<1e-6; tot.append((max(rat),max(rz)))
            assert tot[-1][0]<1.5*tot[0][0] and tot[-1][1]<1.5*tot[0][1]     # no growth as d falls by a factor 1000
def optimum(e,a,d,eta,M,J,F):
    """best exact plan over ALL positive books on dates 0..J; unknowns (n-n*)*sqrt(w)/d for near, log consumption in low state"""
    be=e.beta; T=J+3; w=be**np.arange(T); w[-1]/=(1-be); aa=np.array([a(i) for i in range(T)],float)
    G=np.vstack([e.g-d*aa,e.g+d*aa]); k,ns=e.indexed(G,w); cs=ns-G; wj=be**np.arange(J+1); s=np.minimum(1,d/np.sqrt(w))
    sc=rateJ(d,eta,be**J,M,e)
    def un(v):
        c=cs*np.exp(v[:2*T].reshape(2,T)*s); return c+G,c,v[2*T:]
    def obj(v):
        n,c,f=un(v); dC=c-cs; ll=-np.log(c/cs)+k*(ns*dC+dC**2/2); sm=abs(dC)<1e-3; ll[sm]=e.ell(k,ns+dC,ns,G)[sm]
        return .5*np.sum(w*ll)/sc
    def gobj(v):
        n,c,f=un(v); g=.5*w*(k*n-1/c)*c*s/sc; return np.append(g.ravel(),np.zeros(J+1))
    def eq(v):
        n,c,f=un(v); H=(w*(1-n**2)).sum(1); B=(wj*f/c[:,:J+1]).sum(1); r=H-B
        return np.array([(r[1]-r[0])/d,r.mean()/d,(H.mean()-e.H)/d])
    def ineq(v):
        n,c,f=un(v); psi=np.cumsum((w*(1-n**2))[:,::-1],1)[:,::-1]; v2=np.cumsum((wj*f/c[:,:J+1])[:,::-1],1)[:,::-1]
        D=(psi[:,1:J+1]-eta*v2[:,1:J+1])*np.minimum(1/c[:,1:J+1]*0+1,1)      # scaled by w_t/c_t
        return np.append(((D+M*wj[1:]/c[:,1:J+1])/wj[1:]*np.minimum(1,c[:,1:J+1]/e.c)).ravel(),F-f.sum())
    best=np.inf; cH=e.c*e.H; phi=min((F-cH)/2,e.c/4); starts=[np.append(np.zeros(2*T),np.eye(J+1)[0]*cH)]
    cand=[]                                     # the explicit plans of Appendix E as further starting points
    for N in range(3,J+1):
        for shave in ((False,True) if M>0 else (False,)):
            try: l0,sl,lc,fc=plan(e,a,d,eta,M,N,F,shave,True)
            except ValueError: continue
            if sl>=0: cand.append((l0,np.append((lc[:,:T]/s).ravel(),fc[:J+1])))
    cand.sort(key=lambda z:z[0]); starts+=[z[1] for z in cand[:1]]; built=cand[0][0] if cand else np.inf
    for v0 in starts:
        for rep in range(2):
            r=minimize(obj,v0,jac=gobj,method='SLSQP',bounds=[(-400,60)]*(2*T)+[(0,F)]*(J+1),constraints=[dict(type='eq',fun=eq),dict(type='ineq',fun=ineq)],options=dict(maxiter=300,ftol=1e-10))
            v0=r.x
            if r.success: break
        if np.max(abs(eq(r.x)))<1e-6 and ineq(r.x).min()>-1e-7: best=min(best,r.fun*sc)
    return min(best,built)
def one(z):
    d,eta,m,J=z; e=Econ(1,.5,debt=.6); return z,optimum(e,lambda i:float(i==0),d,eta,m*e.c,J,1.5*e.c*e.H)
def optimal():
    from multiprocessing import Pool
    e=Econ(1,.5,debt=.6); R=[];Z=[];G=[];Zu=[];bad=0
    grid=[(d,eta,m,J) for d in (.03,.01) for eta in (.1*d,1e-3*d) for m in (0.,.01,1.) for J in (14,18,22)]
    with Pool() as p:
        for (d,eta,m,J),L in p.imap(one,grid):
            reg='bills' if rateJ(d,eta,.5**J,m*e.c,e)==d*d else 'long'; jr=L/rateJ(d,eta,.5**J,m*e.c,e); zr=L/rateZ(d,eta,m)
            print(f"   d={d} eta={eta:.0e} M/c={m} J={J}: loss {L:.3e}  loss/d^2 {L/d**2:.3g} ({reg})  loss/joint {jr:.3g}  loss/zero-asset {zr:.3g}")
            if not np.isfinite(L): bad+=1; continue
            if m>0: R.append(jr); G.append((reg,jr))
            Z.append(zr)
            if J==22: Zu.append(zr)
    print(f"  joint rate (M/c in .01, 1): loss/rate in [{min(R):.3g},{max(R):.3g}];  zero-asset rate as a lower bound at every horizon: min {min(Z):.3g};  points {len(R)}, {len(Z)}; not converged {bad}")
    lg=[x for g,x in G if g=='long']; print(f"  of these in the range where bills are not of the best order: {len(lg)} points, loss/rate in [{min(lg):.3g},{max(lg):.3g}];  zero-asset rate at J=22: [{min(Zu):.3g},{max(Zu):.3g}]")
    assert max(Zu)<1e2
    assert min(R)>1e-2 and max(R)<1e2 and min(Z)>1e-2
if __name__=="__main__":
    print("A. pointwise inequalities"); pointwise()
    print("B. explicit upper-bound plans"); (None if "C" in sys.argv[1:] else upper())
    print("C. numerical optimum over all positive books, beta=.5"); optimal(); print("ALL PASSED")
