"""Outward interval verification of the reversal result at finite shocks."""
from certify import Y, W, g, H0, beta, V, d
import json
def calc(shock,r,eta):
    delta=V(shock)*Y; ratio=V(r); eta=V(eta)
    paths=[[g+s*delta,g-s*ratio*delta,g] for s in (-1,1)]
    wt=[V(1),beta,beta.sq()*W]
    def xs(k):return [[(a+(a.sq()+4/k).sqrt())/2 for a in x] for x in paths]
    def levels(xs):return [sum(w*(1-x.sq()) for w,x in zip(wt,s)) for s in xs]
    def f(k):return sum(levels(xs(k)))/2-H0
    l,h=d('1.1'),d('1.6')
    assert f(V(l)).b<0<f(V(h)).a
    for _ in range(46):
        m=(l+h)/2; q=f(V(m))
        if q.a>0:h=m
        elif q.b<0:l=m
        else:break
    xx=xs(V(l,h)); H=levels(xx)
    cc=[[a-b for a,b in zip(x,p)] for x,p in zip(xx,paths)]
    price=[[1/v[0],beta/v[1]] for v in cc]
    rr=[price[0][j]/price[1][j] for j in (0,1)]
    target=H[0]/H[1]
    assert (rr[1]-target).a>0 and (target-rr[0]).a>0
    late=(target-rr[0])/(rr[1]-rr[0])
    f1=late*H[1]/price[1][1]; f0=(1-late)*H[1]/price[1][0]
    assert f0.a>0 and f1.a>0 and ((f0+f1)/Y).b<d("1.5")
    sl=[]
    for i in range(2):
       now=cc[i][1]*(1-xx[i][1].sq()+beta*(1-xx[i][2].sq())*W)
       later=cc[i][2]*(1-xx[i][2].sq())*W
       posted=now-eta*f1
       assert posted.a>0 and later.a>0
       assert (now/Y).b<d("1.5") and (later/Y).b<d("1.5")
       sl.append((posted/Y).tr())
    return dict(shock=shock,eta=eta.tr(),late_weight=late.tr(),f0_Y=(f0/Y).tr(),f1_Y=(f1/Y).tr(),residual_bills_Y=sl)
def threshold(s):
    n=Y;c=n-g; j=n/(2*n-g); z=2*c*n
    C=2*z*j;D=2*H0*(1-j); p=V(s)
    return ((C+D*(1-p))/(beta*C+D*p)).tr()
if __name__=='__main__':
    results=[calc(x,'.9',f) for x in ('.005','.01','.02','.04') for f in ('.25','.92')]
    print(json.dumps(dict(results=results,threshold={p:threshold(p) for p in ('1','.97','.03233333333333333333333')}),indent=2))
