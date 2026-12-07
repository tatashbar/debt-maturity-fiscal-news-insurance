"""Certificate using only the Python standard library; raw.json provides numerical seeds."""
from decimal_intervals import V,d,intv
import json,math
cfg=json.load(open("estimated_path.json"))
beta=V(".97"); g=V(".2"); W=1/(1-beta)
w=[V(1)]
for i in range(42):w.append(beta*w[-1])
Y,_=intv(".9886532538075445",".9886532538075455",lambda n:(n-g)*(1-n.sq())/((1-beta)*n)-V(".6"))
H0=(1-Y.sq())/(1-beta)
CAP=V("1.5")
def mag(a):return V(max(abs(a.a),abs(a.b)))
def setup(r):
    delay=r['j']; perm=False; shock=V(r['d'])*Y
    path=[V(x) for x in cfg['relative_profile']]+[V(0)]
    i=delay
    weights=w[:len(path)-1]+[w[len(path)-1]*W]
    spend=[[g+sg*shock*a for a in path] for sg in (-1,1)]
    p=len(weights)
    def labor(g,k):return (g+(g.sq()+4/k).sqrt())/2
    z=lambda k: sum(weights[t]*(1-labor(spend[s][t],k).sq()) for s in range(2) for t in range(p))/2-H0
    lo,hi=d('1.1'),d('1.5')
    assert z(V(lo)).b<0<z(V(hi)).a
    for _ in range(42):
        mid=(lo+hi)/2
        q=z(V(mid))
        if q.a>0: hi=mid
        elif q.b<0: lo=mid
        else: break
    k=V(lo,hi)
    star=[[labor(gs,k) for gs in row] for row in spend]
    def calc(n):
        c=[[n[s][t]-spend[s][t] for t in range(p)] for s in range(2)]
        H=[sum(weights[t]*(1-n[s][t].sq()) for t in range(p)) for s in range(2)]
        L=sum(weights[t]*(((star[s][t]-spend[s][t])/c[s][t]).ln()+k/2*(n[s][t].sq()-star[s][t].sq())) for s in range(2) for t in range(p))/2
        return c,H,L
    return delay,perm,i,weights,spend,k,star,calc

def certify(r,U):
    delay,perm,i,weights,spend,k,star,calc=setup(r)
    p=len(weights)
    anchor=[[V(x) for x in row] for row in r['ordinary']]
    U=V(U)/300
    # Strong concavity rules out lower loss outside this box. Convexity
    # on the box gives an affine lower bound for the (relaxed) problem.
    radius=[(4*U/(k*wt)).sqrt() for wt in weights]
    lb,ub=([[star[s][t].a-radius[t].b for t in range(p)] for s in range(2)],
           [[star[s][t].b+radius[t].b for t in range(p)] for s in range(2)])
    lam,mu=map(V,r['multipliers'])
    assert lam.a>=0
    for s in range(2):
        assert all(spend[s][t].b<lb[s][t]<anchor[s][t].a<ub[s][t] for t in range(p))
        cx=[V(ub[s][t])-spend[s][t] for t in range(p)]
        diag=[(k+1/cx[t].sq())/2-2*lam*cx[i]-mag(mu) for t in range(p)]
        diag[i]-=8*lam*V(ub[s][i])
        assert all(di.a>0 for di in diag)
        schur=diag[i]-sum((2*lam*V(ub[s][t])*(weights[t]/weights[i]).sqrt()).sq()/diag[t] for t in range(p) if t!=i)
        assert schur.a>0, (r['d'],perm,delay,schur.tr())
    ca,Ha,La=calc(anchor); G=ca[0][i]*Ha[0]-ca[1][i]*Ha[1]
    base=La+lam*G+mu*((Ha[0]+Ha[1])/2-H0)
    for s in range(2):
        sign=1-2*s
        for t in range(p):
            grad=weights[t]*(k*anchor[s][t]-1/ca[s][t])/2-mu*weights[t]*anchor[s][t]
            grad+=lam*sign*(-2*anchor[s][t]*weights[t]*ca[s][i]+(Ha[s] if t==i else 0))
            base+=grad*V(lb[s][t]-anchor[s][t].b,ub[s][t]-anchor[s][t].a)
    # Feasible exact primal: eliminate the two remaining-budget equations.
    adjust=max((t for t in range(p) if t!=i),key=lambda t:weights[t].a)
    Ht=[2*H0*ca[1-s][i]/(ca[0][i]+ca[1][i]) for s in range(2)]
    for s in range(2):
        anchor[s][adjust]=(1-(Ht[s]-sum(weights[t]*(1-anchor[s][t].sq()) for t in range(p) if t!=adjust))/weights[adjust]).sqrt()
    c,H,L=calc(anchor)
    f=(c[0][i]*Ht[0])/w[delay]
    def settle(n,c,eta,f,idx=False):
        T=p
        ix=list(range(p))+[p-1,p-1]
        worst=0; minimum=1
        faces=[]
        for s in range(2):
            cc=[c[s][i] for i in ix]; nn=[n[s][i] for i in ix]
            h=[W*(1-nn[-1].sq())]*(T+2)
            for t in reversed(range(T+1)):h[t]=1-nn[t].sq()+beta*h[t+1]
            faces.append((cc[0]*h[0])/Y)
            for t in range(1,T+2):
                S=eta*f*w[delay-t]*cc[t]/cc[delay] if t<=delay else V(0)
                D=cc[t]*h[t]-S
                post=(D+(eta*f if t<=delay else 0))/Y
                assert nn[t].a>0 and cc[t].a>0
                minimum=min(minimum,(D/Y).a); worst=max(worst,post.b)
        return dict(min_D=float(minimum),max_post_par=float(worst),indexed_origin_face_sum=float((faces[0]+faces[1]).b) if idx else None)
    # Indexed claims at origination pay nonnegative cash in either state.
    # Hence each H_s >= 0 even if later negative bills are permissible.
    ns=star
    _,hs,_=calc(star)
    if hs[1].b<0:
        assert perm
        nn=(1-2*H0/W).sqrt()
        ns=[[nn]*p,[V(1)]*p]
    else:
        assert hs[1].a>0
    cs,hs,ls=calc(ns)
    imp=settle(ns,cs,V(0),V(0),True)
    assert imp['min_D']>=-1e-10 and imp['max_post_par']<1.5 and imp['indexed_origin_face_sum']<1.5
    aa={}
    for q in (0,.25,.4,.92,1):
        ax=settle(anchor,c,V(q),f)
        aa[str(q)]=ax
    assert (U-L).a>0 or delay!=0
    return dict(d=r['d'],permanent=perm,j=delay,lower=math.nextafter(float((base*300).a),-math.inf),upper=math.nextafter(float((L*300).b),math.inf),face=float((f/Y).b),indexed_loss=[math.nextafter(float((ls*300).a),-math.inf),math.nextafter(float((ls*300).b),math.inf)], indexed_audit=imp,audits=aa)

if __name__=='__main__':
    seeds=json.load(open('path_seeds.json'))
    groups=[]
    for size in sorted({s['d'] for s in seeds}):
        U='.00062' if size<.004 else '.00490'
        out=[certify(row,U) for row in seeds if row['d']==size]
        lo=min(out,key=lambda row:row['lower'])
        assert lo['j']==29
        feasible=[x for x in out if x['face']<1.5 and x['audits']['0.25']['min_D']>0 and x['audits']['0.25']['max_post_par']<1.5]
        hi=min(feasible,key=lambda row:row['upper'])
        assert hi['j']==29
        ob=V(lo['lower'],hi['upper'])
        bill=V(out[0]['lower'],out[0]['upper'])
        groups.append(dict(shock=size,bill_loss=bill.tr(),best_ordinary_loss=ob.tr(),
                          ordinary_welfare_gain=(bill-ob).tr(),recovery=(1-ob/bill).tr(),
                          indexed=hi['indexed_audit'],best=hi['j'],max_ordinary_par=hi['audits']['0.25']['max_post_par'],
                          ordinary_min_bill=hi['audits']['0.25']['min_D'],audit_rows=out))
    print(json.dumps(groups,indent=2))
