"""Independent rational vertex checker for selected finance-polytopes."""
from decimal_intervals import V
from certify import Y,H0,beta,g
import fractions,itertools,json
Q=fractions.Fraction
b=Q("0.97")
n=Y;c=n-g;H=H0;ng=n/(2*n-g);z=2*c*n; A=2*z*ng;D=2*H*(1-ng)
def num(q):return V(q.numerator)/q.denominator
def lin(A,b):
 a=[list(r)+[v] for r,v in zip(A,b)];n=len(a)
 for j in range(n):
  i=next((i for i in range(j,n) if a[i][j]),None)
  if i is None:return
  a[j],a[i]=a[i],a[j]
  pivot=a[j][j];a[j]=[v/pivot for v in a[j]]
  for i in range(n):
   if i!=j and a[i][j]:
    d=a[i][j];a[i]=[v-d*w for v,w in zip(a[i],a[j])]
 return tuple(r[-1] for r in a)
def check(J,h,f,eta,m="0"):
 F=Q(f); e=Q(eta);m=Q(m)
 R=[(tuple(Q(-int(i==j)) for j in range(J+1)),Q(0)) for i in range(J+1)]
 R.append((tuple(b**(-j) for j in range(J+1)),F))
 R.extend((tuple(Q(int(j>=i)) for j in range(J+1)),b**i*(1+m)/e) for i in range(1,J+1))
 ps=set()
 for sub in itertools.combinations(R,J):
  p=lin([[Q(1)]*(J+1)]+[r for r,y in sub],[Q(1)]+[y for r,y in sub])
  if p is not None and all(sum(a*d for a,d in zip(r,p)) <= y for r,y in R):ps.add(p)
 S=sum(b**j for j in range(h))
 def row(p):
  T=z.sq()/(1-beta)-2*z*H+H.sq()*num(sum(x*x/b**j for j,x in enumerate(p)))
  T0=z.sq()/(1-beta)-2*z*H+H.sq()
  aj=A*num(S)+D*num(sum(p[:h]));a0=A*num(S)+D
  return 1-(aj/a0).sq()*T0/T
 rs=[(row(p),p) for p in sorted(ps)]
 val,p=max(rs,key=lambda x:x[0].a)
 return dict(horizon=J+1,spending_duration=h,face=f,retention=eta,assets_ratio_of_initial_debt=str(m),vertices=len(ps),
             recovery=(str(val.a),str(max(v.b for v,p in rs))),portfolio=[str(x) for x in p])
if __name__=='__main__':
 specs=[(1,1,'1.001','.92'),(1,1,'2.5','.92'),(1,1,'2.5','1'),(6,6,'2.5','.25'),(6,6,'2.5','.92'),(6,6,'2.5','1'),(6,6,'2.5','1','.01')]
 print(json.dumps([check(*s) for s in specs],indent=2))
