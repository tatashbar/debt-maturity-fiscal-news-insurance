"""Floating point anchors; exact finance and global optimality use separate verifier."""
from solve import B,n0,Y,W,H0
import numpy as np,json
from scipy.optimize import brentq,root
from pathlib import Path
cfg=json.load(open('estimated_path.json'))
aa=np.array([float(x) for x in cfg['relative_profile']]+[0])
disc=B**np.arange(len(aa)); wt=disc.copy();wt[-1]*=W
def run(d,j):
    sp=.2+np.array([-1,1])[:,None]*d*Y*aa
    xs=lambda k:(sp+np.sqrt(sp**2+4/k))/2
    k=brentq(lambda k:np.mean((1-xs(k)**2)@wt)-H0,1.1,1.6,xtol=8e-16)
    star=xs(k);sg=np.array([1,-1])
    def equations(y):
        n=y[:-2].reshape(star.shape); cc=n-sp
        H=(1-n*n)@wt; G=cc[:,j]*H
        gradG=-2*n*cc[:,j,None]*wt;gradG[:,j]+=H
        gradL=(k*n-1/cc)*wt/2
        return np.r_[(gradL+y[-2]*sg[:,None]*gradG-y[-1]*n*wt).flatten(),sg@G,H.mean()-H0]
    ans=root(equations,np.r_[star.ravel(),0,0],tol=1e-11)
    assert np.linalg.norm(equations(ans.x),np.inf)<2e-10
    return dict(d=d,j=j,permanent=False,ordinary=ans.x[:-2].reshape(star.shape).tolist(),multipliers=ans.x[-2:].tolist())
if __name__=='__main__':
    print(json.dumps([run(s,j) for s in (.01*float(cfg['peak_news_point']),.01) for j in range(30)],indent=2))
