"""Finite exact tests of the directed boundary construction. No dependencies."""
from fractions import Fraction as F
from itertools import product
from random import Random

def edges(n):
    for x,y in product(range(n+1),repeat=2):
        if x<n:
            yield (x,y),(x+1,y),0
        if y<n:
            yield (x,y),(x,y+1),1

def check(h, g, n, slope, low, high, exhaustive=False):
    vertices=list(h)
    boundary=[x for x in vertices if min(x)==0 or max(x)==n]
    def plane(x):
        return sum(s*v for s,v in zip(slope,x))
    directed = []
    for x,y,i in edges(n):
        dh, dg=h[y]-h[x],g[y]-g[x]
        directed.extend([(x,y,max(dh,dg,high[i])),(y,x,max(-dh,-dg,-low[i]))])
    # Repeated relaxation works with negative edges; positive reduced costs
    # guarantee that a shortest path is simple.
    upper={x:(h[x] if x in boundary else float('inf')) for x in vertices}
    lower={x:(h[x] if x in boundary else float('-inf')) for x in vertices}
    for _ in vertices:
        old=(dict(upper),dict(lower))
        for x,y,c in directed:
            upper[y]=min(upper[y],upper[x]+c)
            lower[x]=max(lower[x],lower[y]-c)
        if old==(upper,lower):
            break
    f={x:max(lower[x],min(upper[x],g[x])) for x in vertices}
    M=max(abs(h[x]-plane(x)) for x in boundary)
    kappa=min(min(u-s,s-l) for s,l,u in zip(slope,low,high))
    for x in vertices:
        assert lower[x]<=h[x]<=upper[x]
        d=min(*x,n-x[0],n-x[1])
        assert upper[x]>=plane(x)-M+kappa*d
        assert lower[x]<=plane(x)+M-kappa*d
        if abs(g[x]-plane(x))+M <= kappa*d:
            assert f[x]==g[x]
    assert all(f[x]==h[x] for x in boundary)
    for x,y,c in directed:
        assert f[y]-f[x]<=c
    # Scaled nonnegative convex integer costs of very different growth rates.
    costs=[lambda k: abs(k-2), lambda k: 2**(k*k)]
    C=max(max(cost(l),cost(u)) for cost,l,u in zip(costs,low,high))
    for x,y,i in edges(n):
        a,b,z=h[y]-h[x],g[y]-g[x],f[y]-f[x]
        V=costs[i]
        assert V(z)<=max(V(a),V(b),C)
        for K in [0,1,7,1000]:
            assert V(z)-V(a)<=V(b)-min(V(a),K)+(C+K)*(z!=b)
    if exhaustive:
        # Single unfixed site: enumerate the feasible values using every edge.
        center=(1,1)
        feasible=[]
        for v in range(min(h.values())-30,max(h.values())+31):
            candidate=dict(h)
            candidate[center]=v
            if all(candidate[y]-candidate[x]<=c for x,y,c in directed):
                feasible.append(v)
        assert feasible==list(range(lower[center],upper[center]+1))

if __name__=='__main__':
    rng=Random(170632)
    for n,loops in [(2,420),(4,300),(7,120)]:
        vertices=list(product(range(n+1),repeat=2))
        for _ in range(loops):
            slope=[F(rng.randrange(-8,9),3),F(rng.randrange(-8,9),4)]
            low=[s.__floor__()-rng.randrange(1,4) for s in slope]
            high=[s.__ceil__()+rng.randrange(1,4) for s in slope]
            def heights():
                return {x:sum(v*s for s,v in zip(slope,x)).__floor__()
                        +rng.randrange(-9,10) for x in vertices}
            check(heights(),heights(),n,slope,low,high,exhaustive=n==2)
    print("840 boxes passed the cone, interpolation, feasibility and truncated-energy tests.")
    print("All feasible interior values independently enumerated in 420 single-site boxes.")
    # Real hard slopes in [0,1] in the first direction, [-2,0] in the second.
    for j in range(20):
        n=6
        vertices=list(product(range(n+1),repeat=2))
        slope=[F(1,4),F(-5,4)]
        h={x:(sum(s*v for s,v in zip(slope,x))+F(j,20)).__floor__() for x in vertices}
        g={x:(sum(s*v for s,v in zip(slope,x))+F(19-j,20)).__floor__() for x in vertices}
        check(h,g,n,slope,[0,-2],[1,0])
    print("20 constrained tilted examples passed at fractional slopes.")
