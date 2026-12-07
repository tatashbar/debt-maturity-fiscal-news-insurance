"""A spending reversal spans exactly with a positive two-date ordinary book."""
import numpy as np,json
from scipy.optimize import brentq
from timing import basis
B=.97;g=.2
n,c,H0,ng,z=basis()
def witness(d,eta,a1=-.9):
    a=np.array([1.,a1,0.])
    s=np.array([-1.,1.])
    gs=g+s[:,None]*a*d*n
    w=np.array([1,B,B**2/(1-B)])
    ns=lambda k:(gs+np.sqrt(gs*gs+4/k))/2
    k=brentq(lambda k:((1-ns(k)**2)@w).mean()-H0,1,2,xtol=8e-16)
    nn=ns(k); cc=nn-gs
    HH=(1-nn**2)@w
    q=w[None,:2]/cc[:,:2]
    faces=np.linalg.solve(q,HH)
    h1=1-nn[:,1]**2+B*(1-nn[:,2]**2)/(1-B)
    f1=h1*cc[:,1]; debt1=f1-eta*faces[1]
    debt2=cc[:,2]*(1-nn[:,2]**2)/(1-B)
    assert min(*faces,*debt1,*debt2)>0
    assert max(sum(faces),*f1,*debt2)<1.5*n
    assert max(abs(q@faces-HH))<1e-13
    return dict(delta=d,retention=eta,current_face_Y=faces[0]/n,later_face_Y=faces[1]/n,min_bill_Y=min(*debt1,*debt2)/n,max_par_Y=max(sum(faces),*f1,*debt2)/n)
if __name__=='__main__':
    print(json.dumps([witness(d,q) for d in (.005,.01,.02,.04) for q in (.25,.92)],indent=2))
