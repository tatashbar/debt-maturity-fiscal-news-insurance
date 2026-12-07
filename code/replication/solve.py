import numpy as np
from scipy.optimize import brentq,root
import json
B=.97; g=.2
n0=brentq(lambda n:(n-g)*(1-n*n)/((1-B)*n)-.6,.98,.999)
H0=(1-n0*n0)/(1-B); Y=n0
C0=n0-g; W=1/(1-B)
F=1.5*Y
def model(d,perm):
    spend=np.array([g-d*Y,g+d*Y])
    def k_sol(k):
        nn=(spend+np.sqrt(spend**2+4/k))/2
        nt=(g+(g*g+4/k)**.5)/2
        return (1-nn@nn/2)*(W if perm else 1)+(0 if perm else (W-1)*(1-nt*nt))-H0
    k=brentq(k_sol,1.01,2)
    alloc=lambda gs:(gs+np.sqrt(gs**2+4/k))/2
    return k,spend,alloc
def solve(d,j,perm):
    k,ss,alloc=model(d,perm)
    if perm: weights=np.array([B**j,W-B**j]); spend=np.repeat(ss[:,None],2,axis=1); i=0
    elif j==0: weights=np.array([1,W-1]);spend=np.column_stack([ss,np.full(2,g)]); i=0
    else:
        weights=np.array([1,B**j,W-1-B**j]); spend=np.column_stack([ss,np.full((2,2),g)]); i=1
    star=alloc(spend)
    sg=np.array([1,-1])
    def calc(x):
        x=x.reshape(star.shape); c=x-spend
        H=(1-x*x)@weights
        h=c[:,i]*H
        hh=-2*x*c[:,i,None]*weights
        hh[:,i]+=H
        loss=(np.log((star-spend)/c)+k/2*(x*x-star*star))@weights/2
        jac=(k*x-1/c)*weights/2
        return H,sg@h,sg[:,None]*hh,loss.sum(),jac,c
    def eq(y):
        H,G,dG,L,dL,_=calc(y[:-2]); x=y[:-2].reshape(star.shape)
        return np.r_[(dL+y[-2]*dG-y[-1]*x*weights).flatten(),G,H.mean()-H0]
    ans=root(eq,np.r_[star.flatten(),0,0],tol=1e-11)
    H,G,dG,L,dL,c=calc(ans.x[:-2]); assert np.linalg.norm(eq(ans.x),np.inf)<1e-9
    n=ans.x[:-2].reshape(star.shape); f=np.mean(c[:,i]*H)/B**j
    return dict(d=d,j=j,permanent=perm,k=k,spending=spend.tolist(),weights=weights.tolist(),indexed=star.tolist(),ordinary=n.tolist(),multipliers=ans.x[-2:].tolist(),loss_bp=L*(1-B)*10000,face=f/Y)
def audit(r,eta,M):
    j=r['j']; perm=r['permanent']; ss=np.array(r['spending']); n=np.array(r['ordinary']); f=r['face']*Y
    T=j+2
    idx=[(0 if t==j else 1) if perm else (0 if t==0 else (1 if j==0 or t==j else 2)) for t in range(T+1)]
    labor=n[:,idx]; cons=labor-ss[:,idx]
    h=np.zeros_like(labor); h[:,-1]=(1-labor[:,-1]**2)*W
    for t in reversed(range(T)):h[:,t]=1-labor[:,t]**2+B*h[:,t+1]
    face_prot=eta*f
    S=np.zeros_like(cons)
    if j>0:
        S[:,:j+1]=face_prot*(cons[:,:j+1]/cons[:,[j]])*B**np.arange(j,-1,-1)
    D=cons*h-S
    cap=(D[:,1:]+face_prot*(np.arange(T)<j)).max()/Y
    if j>0: assert np.max(abs((D[:,0]+S[:,0])-B**j*f*cons[:,0]/cons[:,j]))<3e-8
    assert np.max(abs(D[:,:-1]+S[:,:-1]-cons[:,:-1]*(1-labor[:,:-1]**2)-B*cons[:,:-1]/cons[:,1:]*(D[:,1:]+S[:,1:])))<1e-12
    return dict(eta=eta,M_Y=M,min_residual_bill_Y=float(D.min()/Y),max_ongoing_par_Y=float(cap),feasible=bool(min(D.min()/Y+M,1.5-max(r['face'],cap))>=0),min_consumption=float(cons.min()))
if __name__=='__main__':
    rows=[]
    for perm in True,False:
      for d in .01,.03,.06:
        for j in range(30):
          row=solve(d,j,perm); row['audits']=[audit(row,e,M) for e,M in ((0,0),(.25,0),(.92,0),(1,0),(1,.003404),(1,.006807),(1,.03))]
          rows.append(row)
        print(perm,d,[(r['j'],round(r['loss_bp'],5),round(r['face'],4),r['audits'][3]['feasible'],round(r['audits'][3]['min_residual_bill_Y'],4)) for r in rows[-30:] if r['j'] in (0,9,19,29)])
    with open('raw.json','w') as f: json.dump(rows,f,indent=2)
