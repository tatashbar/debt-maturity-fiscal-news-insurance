# Economy without news and the indexed plan, for any nu. Written from the text of the paper only.
import numpy as np
from scipy.optimize import brentq
class Econ:
    def __init__(s, nu=1.0, beta=.97, g=.2, debt=.6):
        s.nu,s.beta,s.g=nu,beta,g
        # debt cH = debt*nbar with H=(1-nbar^(1+nu))/(1-beta)
        f=lambda n:(n-g)*(1-n**(1+nu))/(1-beta)-debt*n
        s.n=brentq(f,.6 if beta>.9 else .4,1-1e-12); s.c=s.n-g; s.H=(1-s.n**(1+nu))/(1-beta)
        s.k0=1/(s.c*s.n**nu); s.ng=s.n/(s.n+nu*s.c); s.z=(1+nu)*s.c*s.n**nu
        s.h=1/s.c**2+nu/(s.c*s.n); s.kr=2*s.z*s.ng; s.kv=2*s.H*(1-s.ng)
    def lab(s,k,g):
        n=np.full_like(np.asarray(g,float),s.n)
        for _ in range(60):
            F=1/(n-g)-k*n**s.nu; dF=-1/(n-g)**2-k*s.nu*n**(s.nu-1)
            step=F/dF; n=np.where(n-step>g,n-step,(n+g)/2)
            if np.max(abs(step))<1e-16: break
        return n
    def indexed(s,G,w):          # G: (2,cells) purchases, w weights
        f=lambda k:.5*np.sum(w*(1-s.lab(k,G)**(1+s.nu)))-s.H
        k=brentq(f,s.k0*.5,s.k0*2,xtol=1e-15,rtol=1e-15); return k,s.lab(k,G)
    def ell(s,k,n,ns,G):         # pointwise loss, stable for small differences
        d=n-ns
        return -np.log1p(d/(ns-G))+k/(1+s.nu)*ns**(1+s.nu)*np.expm1((1+s.nu)*np.log1p(d/ns))
    def AT(s,p,a,wa):            # wa = sum w_t a_t ; p,a on dates 0..J
        w=s.beta**np.arange(len(p))
        return s.kr*wa+s.kv*np.dot(p,a[:len(p)]), s.z**2/(1-s.beta)-2*s.z*s.H+s.H**2*np.sum(np.asarray(p)**2/w)
