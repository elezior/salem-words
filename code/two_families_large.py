"""Two families, larger sizes: e = gcd(d1, d2) from 17 to EMAX, weights 0/1, only the patterns v with at most
SP links per root, or with all links but at most SP (the two cases left by Parseval for large e, see notes
5.49 D).  Same tests as two_families.py: exactly one negative eigenvalue (characters), then the smallest
lambda over the cut positions when it is below 1.31."""
import itertools, math, sys, time
import numpy as np
from two_families import shapes, thresholds, lam_min_fast, LEH

def main():
    e0 = int(sys.argv[1]) if len(sys.argv) > 1 else 17
    emax = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    SP = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    twmax = int(sys.argv[4]) if len(sys.argv) > 4 else 80
    t0 = time.time()
    total = 0; small = []; by_e = {}
    for e in range(e0, emax + 1):
        pats = []
        for k in range(0, SP + 1):
            for comb in itertools.combinations(range(e), k):
                if k and comb[0] != 0:            # one representative per rotation: the first link at 0
                    continue
                w = [0] * e
                for c in comb: w[c] = 1
                pats.append(w)
        W = np.array(pats, dtype=float)
        WH = np.abs(np.fft.fft(W, axis=1)) ** 2
        ws = W.sum(axis=1)
        n_e = 0
        for dense in (False, True):
            VH = WH.copy()
            if dense:
                VH[:, 0] = (e - ws) ** 2
            for p in range(1, twmax // e + 1):
                for q in range(1, twmax // e + 1):
                    if math.gcd(p, q) != 1 or e * p * q > twmax: continue
                    d1, d2 = e * p, e * q
                    for sh1 in shapes(d1):
                        for sh2 in shapes(d2):
                            thr = np.array(thresholds(d1, sh1, d2, sh2))
                            ok = (VH[:, 0] > thr[0] + 1e-9) & np.all(VH[:, 1:] <= thr[None, 1:] + 1e-9, axis=1)
                            for idx in np.nonzero(ok)[0]:
                                v = [int(1 - x) if dense else int(x) for x in pats[idx]]
                                if sum(v) == 0: continue
                                n_e += 1
                                lam, j = lam_min_fast(d1, sh1, d2, sh2, v)
                                if lam is not None:
                                    small.append((lam, e * p * q, d1, sh1, d2, sh2, sum(v), 'dense' if dense else 'sparse'))
        total += n_e
        by_e[e] = n_e
        print('   e = %2d: patterns %d, configurations with one negative eigenvalue %d, with lambda < 1.31 so far %d (%d s)' % (e, len(pats), n_e, len(small), time.time() - t0), flush=True)
    print('e from %d to %d, at most %d links or at most %d missing, twist <= %d' % (e0, emax, SP, SP, twmax))
    print('configurations with exactly one negative eigenvalue:', total)
    print('with lambda < 1.31:', len(small))
    small.sort()
    for s in small[:20]: print('   ', s)
    print('below Lehmer\'s number:', sum(1 for s in small if s[0] < LEH - 1e-7))

if __name__ == '__main__':
    main()