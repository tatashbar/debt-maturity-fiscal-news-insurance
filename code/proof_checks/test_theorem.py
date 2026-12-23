# Test 1: joint numerical optimum of the EXACT problem (labour in every cell and all faces, limits imposed)
#         against the formula h d^2/8 min A^2/T of Theorem 1.  Test 2: the explicit plan of Step 4.
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, itertools
from scipy.optimize import minimize, root
from econ import Econ
def setup(e,prof,tail,D):
    a=np.array(list(prof)+[tail]*(D-len(prof))+[tail],float)
    w=np.append(e.beta**np.arange(D),e.beta**D/(1-e.beta)); return a,w
def polytope(e,J,F,eta,M):
    w=e.beta**np.arange(J+1); cH=e.c*e.H
    A=[-np.eye(J+1)[j] for j in range(J+1)]; b=[0.]*(J+1)
    A.append(1/w); b.append(F/cH)
    for t in range(1,J+1): A.append(eta*(np.arange(J+1)>=t)*1.); b.append(w[t]*(1+M/cH))
    return np.array(A),np.array(b)
def vertices(A,b,J):
    V=[]
    for I in itertools.combinations(range(len(b)),J):
        m=np.vstack([np.ones(J+1),A[list(I)]]); r=np.append(1.,b[list(I)])
        if abs(np.linalg.det(m))<1e-10: continue
        p=np.linalg.solve(m,r)
        if np.all(A@p<=b+1e-10): V.append(p)
    return V
def formula(e,a,w,J,F,eta,M):
    A,b=polytope(e,J,F,eta,M); wa=np.dot(w,a); best=(1e9,None); signs=set()
    for p in vertices(A,b,J):
        Ap,T=e.AT(p,a,wa); signs.add(np.sign(Ap)); v=e.h/8*Ap**2/T
        if v<best[0]: best=(v,p)
    assert len(signs)==1,"A changes sign"
    return best
def exact(e,a,w,J,F,eta,M,d,starts):
    N=len(w); G=np.vstack([e.g-d*a,e.g+d*a]); k,ns=e.indexed(G,w); cH=e.c*e.H; wj=e.beta**np.arange(J+1)
    def un(v): return ns+d*v[:2*N].reshape(2,N), v[2*N:]*cH/wj
    obj=lambda v: .5*np.sum(w*e.ell(k,un(v)[0],ns,G))/d**2
    def eq(v):
        n,f=un(v); c=n-G; Hs=(w*(1-n**(1+e.nu))).sum(1); B=(wj*f/c[:,:J+1]).sum(1)
        r=Hs-B; return np.array([(r[1]-r[0])/d,(r[0]+r[1])/2/d,((Hs[0]+Hs[1])/2-e.H)/d])
    def ineq(v):
        n,f=un(v); c=n-G; out=[F-f.sum()]
        psi=w*(1-n**(1+e.nu))
        for t in range(1,J+1):
            R=c[:,t]*psi[:,t:].sum(1)/wj[t]; S=eta*c[:,t]*(wj[t:]*f[t:]/c[:,t:J+1]).sum(1)/wj[t]
            out+=list(R-S+M)
        return np.array(out)
    best=1e9
    for p in starts:
        v0=np.concatenate([np.zeros(2*N),p])
        r=minimize(obj,v0,method='SLSQP',bounds=[(-60,60)]*(2*N)+[(0,None)]*(J+1),
            constraints=[dict(type='eq',fun=eq),dict(type='ineq',fun=ineq)],options=dict(maxiter=800,ftol=1e-13))
        if np.max(abs(eq(r.x)))<1e-7 and np.min(ineq(r.x))>-1e-8: best=min(best,r.fun)
    return best
if __name__=="__main__":
    rng=np.random.default_rng(1); worst=0
    print("Test 1: exact optimum / formula at decreasing size of the news (points of output)")
    cases=[(1,.97,[1],0,2,1.5,.25,0),(.5,.97,[1],0,2,1.5,.25,0),(2,.97,[1],0,2,1.5,.25,0),
      (1,.97,[1],0,1,.6015,.25,0),          # face limit binds
      (1,.97,[1,1],0,3,1.5,1.,0),           # asset limit binds
      (2,.97,[1,1],0,3,.62,1.,.01),         # both
      (1,.97,[],1,2,1.5,.25,0),             # permanent
      (.5,.97,[0,1,.5],0,3,1.5,.92,0),(1,.97,[1,-.5],0,2,1.5,.92,0),(1,.8,[1,.6,.3],0,3,1.5,.5,.02)]
    for nu,be,pr,tl,J,F,eta,M in cases:
        e=Econ(nu,be); Fg,Mg=F*e.n,M*e.n; a,w=setup(e,pr,tl,max(J+1,len(pr))+1)
        v,p=formula(e,a,w,J,Fg,eta,Mg); row=[]
        st=[p,np.eye(J+1)[0],.5*p+.5*np.eye(J+1)[0]]
        for pt in (1.,.3,.1): row.append(exact(e,a,w,J,Fg,eta,Mg,pt*.01*e.n,st)/v)
        print(f" nu={nu} beta={be} a={pr}+tail{tl} J={J} F={F} eta={eta} M={M} p*={np.round(p,4)} ratios",*[f"{x:.5f}" for x in row])
        worst=max(worst,abs(row[-1]-1))
    print(" largest |ratio-1| at 0.1 point:",f"{worst:.2e}"); assert worst<2e-2
    print("Test 2: explicit plan n=n*+s*alpha*d_t+gamma, faces (1+sigma)cHp_j/w_j")
    W=0
    for it in range(40):
        nu=rng.choice([.5,1,2.]); e=Econ(nu); J=rng.integers(1,5); pr=list(rng.uniform(-1,1,3)); tl=rng.choice([0,.5])
        a,w=setup(e,pr,tl,max(J+1,3)+1); N=len(w); p=rng.dirichlet(np.ones(J+1)); wj=e.beta**np.arange(J+1)
        A,T=e.AT(p,a,np.dot(w,a)); pp=np.zeros(N); pp[:J+1]=p/wj; dt=e.H*pp-e.z
        assert abs(np.sum(w*dt**2)-T)<1e-9*T
        for dlt in (1e-3,1e-4):
            G=np.vstack([e.g-dlt*a,e.g+dlt*a]); k,ns=e.indexed(G,w); sg=np.array([[-1.],[1.]])
            def fun(u):
                n=ns+sg*u[0]*dlt*dt+u[1]*dlt; f=(1+u[2]*dlt)*e.c*e.H*p/wj; c=n-G
                Hs=(w*(1-n**(1+nu))).sum(1); B=(wj*f/c[:,:J+1]).sum(1); r=Hs-B
                return [(r[1]-r[0])/dlt,(r[0]+r[1])/2/dlt,(Hs.mean()-e.H)/dlt]
            s=root(fun,[A/(2*T),0,0],tol=1e-12); assert np.max(np.abs(fun(s.x)))<1e-8,(fun(s.x),s.message)
            n=ns+sg*s.x[0]*dlt*dt+s.x[1]*dlt; L=.5*np.sum(w*e.ell(k,n,ns,G)); err=abs(L/dlt**2-e.h*A**2/8/T)/(e.h*A**2/8/T+1e-6)
        W=max(W,err); assert abs(s.x[0]-A/(2*T))<50*dlt and abs(s.x[1])<50*dlt and abs(s.x[2])<50*dlt
    print(" 40 random (nu, profile, p): largest relative error of loss/d^2 at d=1e-4:",f"{W:.2e}"); assert W<2e-2
    print("Test 3: a par limit that is slack for bills but not on all of P (why the hypothesis was changed)")
    e=Econ(); cH=e.c*e.H; a,w=setup(e,[1,1],0,4); eta=.9; J=2; wj=e.beta**np.arange(3); F=1.5*e.n
    # par at t: (cH-eta cH sum_{j>=t}p/w_t)^+ + eta cH sum_{j>=t} p_j/w_j
    par=lambda p:max(max(cH*(1-eta*p[t:].sum()/wj[t]),0)+eta*cH*(p[t:]/wj[t:]).sum() for t in (1,2))
    free=min((e.h/8*e.AT(np.array([1-x-y,x,y]),a,np.dot(w,a))[0]**2/e.AT(np.array([1-x-y,x,y]),a,np.dot(w,a))[1],x,y) for x in np.linspace(0,1,201) for y in np.linspace(0,1-x,201))
    B=1.002*cH
    lim=min((e.h/8*e.AT(np.array([1-x-y,x,y]),a,np.dot(w,a))[0]**2/e.AT(np.array([1-x-y,x,y]),a,np.dot(w,a))[1],x,y) for x in np.linspace(0,1,201) for y in np.linspace(0,1-x,201) if par(np.array([1-x-y,x,y]))<=B)
    print(f" par limit 1.002 cH; bills par {par(np.eye(3)[0])/cH:.4f} cH; coefficient over P {free[0]:.6f} at p2={free[2]:.3f}; with the par limit {lim[0]:.6f} at p2={lim[2]:.3f}")
    print("ALL PASSED")
