"""Check of the second statement on powers (notes, section 5.33): for a pair (P, m) producing tau, with
F = 1/2 - x^m P/S = 1/2 + sum_{n>=1} f_n x^n, the function 1/2 + sum f_(jn) x^n belongs to the class of paper 1
with weight 1 - f_j, so tau^j is produced at level 1 - f_j.  Consequence checked here on all known pairs:
f_n <= 0 for every n >= 1 (the weight is a positive integer).  Also prints the least level found for small j.

Usage: python check_levels_of_powers.py [nmax]   (default 400)
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def f_series(P, m, n):
    """Integer Taylor coefficients f_1..f_n of F - 1/2 = -x^m P / S, S = x^m P + eps P*."""
    k = len(P) - 1
    eps = 1 if P[0] > 0 else -1
    S = [0] * (k + m + 1)
    num = [0] * (k + m + 1)
    for i, c in enumerate(P[::-1]):
        S[i] += eps * c
    for i, c in enumerate(P):
        S[i + m] += c
        num[i + m] -= c
    assert S[0] in (1, -1)
    out = []
    for i in range(n + 1):
        s = num[i] if i < len(num) else 0
        for j in range(1, min(i, len(S) - 1) + 1):
            s -= S[j] * out[i - j]
        out.append(s * S[0])                       # division by S[0] = +-1
    return out


def main():
    nmax = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    pairs = []
    for r in json.load(open(os.path.join(HERE, 'out', 'table_m_ge_3.json'))):
        pairs.append((r['P'], r['m'], r['theta_m']))
    for name in ('m2_9over8_6over5.json', 'm2_6over5_13over10.json'):
        for r in json.load(open(os.path.join(HERE, 'out', name)))['inside']:
            pairs.append((r['P'], 2, r['theta_m']))
    bad = 0
    best = {}
    for P, m, th in pairs:
        f = f_series(P, m, nmax)
        assert f[0] == 0
        assert all(f[i] == 0 for i in range(1, m)), 'level 1 means f_1 = 0'
        for n in range(1, nmax + 1):
            if f[n] > 0:
                bad += 1
                print('POSITIVE coefficient: P=%s m=%d n=%d f_n=%d' % (P, m, n, f[n]))
                break
        key = th[:9]
        for j in range(2, 7):
            lev = 1 - f[j]
            if (key, j) not in best or lev < best[(key, j)]:
                best[(key, j)] = lev
    print('pairs: %d, coefficients checked up to n = %d, pairs with a positive coefficient: %d' % (len(pairs), nmax, bad))
    keys = sorted(set(k for k, _ in best))
    print('least level 1 - f_j of tau^j over the pairs of each Salem number (j = 2..6), first ten numbers:')
    for k in keys[:10]:
        print('   %s : %s' % (k, [best[(k, j)] for j in range(2, 7)]))
    print('LEVELS OF POWERS CHECK PASSED' if bad == 0 else 'CHECK FAILED')


if __name__ == '__main__':
    main()
