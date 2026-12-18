"""The budget identity for words (plan PLAN_FINISH_2026-12-18): numerical check on the 576 known pairs.

For a word U = s_(rho_1) .. s_(rho_k) sigma put, for letters i, j,
      T_ij(x) = delta_ij + sum_{n >= e_ij} <rho_i, sigma^n rho_j> x^n,      e_ij = 0 if i < j, 1 if i >= j.
Claim: det T(1/tau) = 0, where tau is the spectral radius of U (and 1/tau is the smallest positive zero).
Here the series are summed exactly when sigma has finite order on the orbits of the letters (period d), and up
to N terms otherwise."""
import json, sys, time, math
import numpy as np
from decimal import Decimal as Dc, getcontext
from lattice_view import load_pairs
from kinds_check import word_data

getcontext().prec = 60

def det(M):
    """determinant of a square matrix of Decimals (Gaussian elimination with pivoting)"""
    n = len(M); A = [row[:] for row in M]; d = Dc(1)
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(A[r][c]))
        if A[p][c] == 0:
            return Dc(0)
        if p != c:
            A[c], A[p] = A[p], A[c]; d = -d
        d *= A[c][c]
        for r in range(c + 1, n):
            f = A[r][c] / A[c][c]
            if f != 0:
                for cc in range(c, n):
                    A[r][cc] -= f * A[c][cc]
    return d

def Tmatrix(D, x, nterms=4000):
    k = D['k']; ip = D['ip']; sig = D['sig']; letters = D['letters']
    finite = D['finite']
    if finite:
        d = 1
        for o in D['orbits']:
            d = d * len(o) // math.gcd(d, len(o))
        N = d
    else:
        N = nterms
    # images sigma^n rho_j for n = 0 .. N
    imgs = []
    for j in range(k):
        v = np.array(letters[j], dtype=object); row = [tuple(int(c) for c in v)]
        for n in range(1, N + 1):
            v = sig.dot(v); row.append(tuple(int(c) for c in v))
        imgs.append(row)
    T = [[Dc(0)] * k for _ in range(k)]
    for i in range(k):
        for j in range(k):
            e = 0 if i < j else 1
            s = Dc(0)
            if finite:
                for n in range(e, e + N):
                    s += ip(letters[i], imgs[j][n % N if n < N else n - N] if n != N else imgs[j][0]) * x ** n
                s = s / (1 - x ** N)
            else:
                for n in range(e, N + 1):
                    s += ip(letters[i], imgs[j][n]) * x ** n
            T[i][j] = (1 if i == j else 0) + s
    return T

def main():
    first = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    last = int(sys.argv[2]) if len(sys.argv) > 2 else 576
    pairs = [(P, m, th) for (P, m, th) in load_pairs() if m == 2]
    worst = 0; bad = []; nfin = ninf = 0; nsign = 0
    t0 = time.time()
    for idx in range(first, min(last, len(pairs))):
        P, m, th = pairs[idx]
        D = word_data(P)
        tau = Dc(str(D['L']['tau']))
        x0 = 1 / tau
        if D['finite']: nfin += 1
        else: ninf += 1
        d0 = det(Tmatrix(D, x0))
        dm = det(Tmatrix(D, x0 * Dc('0.999'))); dp = det(Tmatrix(D, x0 * Dc('1.001')))
        scale = max(abs(dm), abs(dp), Dc(10) ** -30)
        rel = abs(d0) / scale
        sign_change = (dm > 0) != (dp > 0)
        nsign += sign_change
        worst = max(worst, float(rel))
        if rel > 1e-6 or not sign_change:
            bad.append((idx, D['k'], D['finite'], float(rel), bool(sign_change), float(dm), float(dp)))
        if idx % 50 == 0:
            print(idx, 'k =', D['k'], 'finite' if D['finite'] else 'infinite', 'det at 1/tau: %.2e' % float(d0), ' det at 0.999/tau, 1.001/tau: %.3e %.3e' % (float(dm), float(dp)), flush=True)
    print('pairs: %d (finite orbits %d, infinite %d) seconds %d' % (nfin + ninf, nfin, ninf, time.time() - t0))
    print('largest |det T(1/tau)| relative to its values at 0.999/tau and 1.001/tau: %.2e' % worst)
    print('sign change of det T across 1/tau: %d of %d' % (nsign, nfin + ninf))
    print('not confirmed:', len(bad))
    for b in bad[:12]: print('   ', b)

if __name__ == '__main__':
    main()