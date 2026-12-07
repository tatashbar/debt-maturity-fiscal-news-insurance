#!/usr/bin/env python3
"""Directed decimal interval certificate for the constrained indexed optimum."""
from decimal import Decimal as D, getcontext
import json

getcontext().prec = 65
def d(x): return D(str(x))
def down(x): return x.next_minus()
def up(x): return x.next_plus()
class V:
    def __init__(self,x,y=None): self.a,self.b=d(x),d(x if y is None else y)
    def __add__(x,y): 
        y=wrap(y);return V(down(x.a+y.a),up(x.b+y.b))
    __radd__=__add__
    def __neg__(x):return V(x.b.copy_negate(),x.a.copy_negate())
    def __sub__(x,y):return x+-wrap(y)
    def __rsub__(x,y):return wrap(y)+-x
    def __mul__(x,y):
        y=wrap(y);v=[x.a*y.a,x.a*y.b,x.b*y.a,x.b*y.b];return V(down(min(v)),up(max(v)))
    __rmul__=__mul__
    def inv(x):
        assert x.a*x.b>0
        return V(down(1/x.b),up(1/x.a))
    def __truediv__(x,y):return x*wrap(y).inv()
    def __rtruediv__(x,y):return wrap(y)*x.inv()
    def sqrt(x):
        assert x.a>=0
        return V(down(x.a.sqrt()),up(x.b.sqrt()))
    def ln(x):
        assert x.a>0
        return V(down(x.a.ln()),up(x.b.ln()))
    def sq(x):
        lo=d(0) if x.a<=0<=x.b else min(x.a*x.a,x.b*x.b)
        return V(down(lo),up(max(x.a*x.a,x.b*x.b)))
    def tr(x): return (str(x.a),str(x.b))
    def pretty(x):return (str(x.a.quantize(d("1e-10"))),str(x.b.quantize(d("1e-10"))))
def wrap(x):return x if isinstance(x,V) else V(x)
def intv(lo,hi,f):
    l,r=V(lo),V(hi);a,b=f(l),f(r)
    assert (a.a>0 and b.b<0) or (a.b<0 and b.a>0), (lo,hi,a.tr(),b.tr())
    return V(lo,hi),(a.tr(),b.tr())
