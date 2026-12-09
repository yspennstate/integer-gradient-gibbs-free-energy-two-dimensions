"""Exhaustively check the median edge bound on a finite integer grid."""
import itertools
import json


def clip(value, center, radius):
    return max(center - radius, min(value, center + radius))


counts = [0, 0, 0]
for hx, hy, gx, gy in itertools.product(range(-3, 4), repeat=4):
    for dx, dy in itertools.product(range(5), repeat=2):
        if abs(dy - dx) > 1:
            continue
        hf = hy - hx
        gf = gy - gx
        df = clip(gy, hy, dy) - clip(gx, hx, dx)
        assert min(gf, hf - 1) <= df <= max(gf, hf + 1)
        for i, cost in enumerate([abs, lambda k: k*k, lambda k: 3**abs(k)+k]):
            assert cost(df) <= max(cost(gf), cost(hf-1), cost(hf+1))
            counts[i] += 1
print(json.dumps(dict(zip(["linear","quadratic","asymmetric_exponential"], counts))))
