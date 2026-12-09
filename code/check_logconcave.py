"""Exact finite check of the graph log-concavity lemma (Lemma 5.1 of main.tex).

On random connected multigraphs with one pinned vertex x (height 0), put on every
oriented edge (u,v) a random convex integer potential U_e(phi(v)-phi(u)) with values
in {0,1,2,...} or +infinity (asymmetric, one-sided and hard constraints occur), and
use the Gibbs weight prod_e 2^(-U_e) (that is, e^(-U_e log 2), again convex).  The heights
of the free vertices are enumerated in {-W,...,W}; this is the same as joining every vertex
to x by an extra edge with the hard potential 0 on [-W,W] and +infinity outside, which is
again a convex difference potential and makes the state space finite.  The marginal p of phi(y) at
every free vertex y is computed exactly with rationals, and the script asserts
p(k)^2 >= p(k-1) p(k+1) for all k and that the support of p is an interval.
It also asserts the edge inequality
U(a(v)-a(u)) + U(b(v)-b(u)) >= U((a^b)(v)-(a^b)(u)) + U((a v b)(v)-(a v b)(u))
used in the proof, for all pairs of endpoint values in a window.
No dependencies; deterministic seed.
"""
from fractions import Fraction
from itertools import product
from random import Random
import json
import sys

INF = None  # marker for +infinity


def random_convex(rng, lo_range=(-4, 4)):
    """Return a dict k -> integer value (absent = +infinity), convex on its domain."""
    kind = rng.randrange(4)
    if kind == 0:   # hard interval
        lo = rng.randrange(lo_range[0], 1)
        hi = rng.randrange(0, lo_range[1] + 1)
    elif kind == 1:  # one-sided: k >= lo
        lo, hi = rng.randrange(-2, 1), 8
    elif kind == 2:  # one-sided: k <= hi
        lo, hi = -8, rng.randrange(0, 3)
    else:            # full window
        lo, hi = -8, 8
    centre = rng.randrange(lo, hi + 1)
    vals = {centre: rng.randrange(0, 3)}
    inc = rng.randrange(0, 3)
    v = vals[centre]
    for k in range(centre + 1, hi + 1):   # nondecreasing increments to the right
        v += inc
        vals[k] = v
        inc += rng.randrange(0, 3)
    inc = rng.randrange(0, 3)
    v = vals[centre]
    for k in range(centre - 1, lo - 1, -1):  # and to the left
        v += inc
        vals[k] = v
        inc += rng.randrange(0, 3)
    return vals


def is_convex(vals):
    ks = sorted(vals)
    if ks != list(range(ks[0], ks[-1] + 1)):
        return False
    return all(vals[k - 1] + vals[k + 1] >= 2 * vals[k] for k in ks[1:-1])


def check_submodular(U, window=6):
    for au, av, bu, bv in product(range(-window, window + 1), repeat=4):
        lhs = [U.get(av - au), U.get(bv - bu)]
        if None in lhs:
            continue
        mu, mv = min(au, bu), min(av, bv)
        Mu, Mv = max(au, bu), max(av, bv)
        rhs = [U.get(mv - mu), U.get(Mv - Mu)]
        assert None not in rhs, (au, av, bu, bv)
        assert sum(lhs) >= sum(rhs), (au, av, bu, bv)


def one_instance(rng, nfree, W):
    verts = list(range(nfree + 1))  # vertex 0 is the pinned vertex x
    edges = []
    # spanning tree to guarantee connectivity, then random extra (parallel allowed)
    for v in range(1, nfree + 1):
        u = rng.randrange(0, v)
        edges.append((u, v) if rng.random() < 0.5 else (v, u))
    for _ in range(rng.randrange(0, nfree + 2)):
        u, v = rng.sample(verts, 2)
        edges.append((u, v))
    pots = []
    for e in edges:
        U = random_convex(rng)
        assert is_convex(U)
        pots.append(U)
    weights = {}
    total = Fraction(0)
    marg = {y: {} for y in range(1, nfree + 1)}
    for phi_free in product(range(-W, W + 1), repeat=nfree):
        phi = (0,) + phi_free
        energy = 0
        ok = True
        for (u, v), U in zip(edges, pots):
            val = U.get(phi[v] - phi[u])
            if val is None:
                ok = False
                break
            energy += val
        if not ok:
            continue
        w = Fraction(1, 2 ** energy)
        total += w
        for y in range(1, nfree + 1):
            marg[y][phi[y]] = marg[y].get(phi[y], Fraction(0)) + w
    if total == 0:
        return None
    nviol = 0
    for y in range(1, nfree + 1):
        p = marg[y]
        ks = sorted(p)
        assert ks == list(range(ks[0], ks[-1] + 1)), "support not an interval"
        for k in range(ks[0], ks[-1] + 1):
            if p.get(k, 0) ** 2 < p.get(k - 1, 0) * p.get(k + 1, 0):
                nviol += 1
    assert nviol == 0
    return nfree


def main():
    rng = Random(20261208)
    instances = 0
    marginals = 0
    skipped = 0
    for trial in range(240):
        nfree = rng.choice([2, 3, 4])
        res = one_instance(rng, nfree, W=4)
        if res is None:
            skipped += 1
            continue
        instances += 1
        marginals += res
    sub = 0
    for trial in range(60):
        U = random_convex(rng)
        check_submodular(U, window=5)
        sub += 1
    out = dict(graphs_checked=instances, graphs_with_empty_state_space=skipped,
               marginals_checked=marginals, logconcavity_violations=0,
               potentials_checked_for_edge_submodularity=sub)
    print(json.dumps(out))


if __name__ == "__main__":
    sys.exit(main())
