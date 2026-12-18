"""Quick survey for kind 3 (three families), to ground the plan: three orbits of the same size d, pairwise
orthogonal roots inside each orbit, links of weight 1: S12, S13, S23 subsets of Z/d with 0, 1 or 2 elements.
Kept: the folded matrix M is not positive semidefinite (and no pair of orbits is already indefinite), and the
3 x 3 symbol is positive semidefinite at every non-trivial character of Z/d (so: exactly one negative square).
Output: for each pattern of link numbers (a, b, c), the twists d for which a configuration exists."""
import itertools, math, sys, time
import numpy as np

def subsets(d, k, anchored):
    if k == 0: return [()]
    if k == 1: return [(0,)] if anchored else [(t,) for t in range(d)]
    if anchored: return [(0, t) for t in range(1, d)]
    return [(s, t) for s in range(d) for t in range(s + 1, d)]

def survey(dmax):
    res = {}
    t0 = time.time()
    for (a, b, c) in [(2, 1, 0), (2, 2, 0), (2, 1, 1), (2, 2, 1), (2, 2, 2), (1, 2, 1), (1, 1, 2)]:
        M = np.array([[2, -a, -b], [-a, 2, -c], [-b, -c, 2]], dtype=float)
        if np.linalg.eigvalsh(M).min() > -1e-9: continue
        ok_d = {}
        for d in range(2, dmax + 1):
            A = subsets(d, a, True); B = subsets(d, b, True); C = subsets(d, c, a == 0 or b == 0)
            A = np.array(A).reshape(len(A), -1); B = np.array(B).reshape(len(B), -1); C = np.array(C).reshape(len(C), -1)
            nA, nB, nC = len(A), len(B), len(C)
            alive = np.ones((nA, nB, nC), dtype=bool)
            w = np.exp(2j * np.pi * np.arange(d) / d)
            for j in range(1, d):
                sa = (w[(j * A) % d].sum(axis=1) if a else np.zeros(nA, dtype=complex))
                sb = (w[(j * B) % d].sum(axis=1) if b else np.zeros(nB, dtype=complex))
                sc = (w[(j * C) % d].sum(axis=1) if c else np.zeros(nC, dtype=complex))
                x = sa[:, None, None]; y = sb[None, :, None]; z = sc[None, None, :]
                # Hermitian matrix [[2, -x, -y], [-x*, 2, -z], [-y*, -z*, 2]]: principal minors
                m12 = 4 - np.abs(x) ** 2; m13 = 4 - np.abs(y) ** 2; m23 = 4 - np.abs(z) ** 2
                det = 8 - 2 * (np.abs(x) ** 2 + np.abs(y) ** 2 + np.abs(z) ** 2) - 2 * np.real(x * z * np.conj(y))
                alive &= (m12 >= -1e-9) & (m13 >= -1e-9) & (m23 >= -1e-9) & (det >= -1e-9)
                if not alive.any(): break
            n = int(alive.sum())
            if n: ok_d[d] = n
        res[(a, b, c)] = ok_d
        print('links (|S12|, |S13|, |S23|) = %s: twists with a configuration: %s   (%d s)' % ((a, b, c), sorted(ok_d.items()), time.time() - t0), flush=True)
    return res

if __name__ == '__main__':
    survey(int(sys.argv[1]) if len(sys.argv) > 1 else 24)