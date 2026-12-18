"""The lattice attached to a pair (P, m) of Salem's construction (notes, section 5.34).  Exact arithmetic.

For a pair (P, m), m >= 2, with F = 1/2 + sum f_n x^n its function, put r_0 = 1, r_n = f_n and
        phi(n) = -(r_(n+1) - 2 r_n + r_(n-1))     (phi(0) = 2, phi(n) = 2 beta_n, integers).
Lattice: formal vectors v_n (n in Z) with <v_i, v_j> = phi(|i - j|); U v_n = v_(n+1).  Then every v_n is a
root (norm 2), the lattice Lambda spanned by the v_n is even, U is an isometry and Lambda = Z[U, 1/U] v_0.
    Salem pair  <=>  signature (r - 1, 1);     flat pair (theta_m = 1)  <=>  positive (semi)definite.

Checks made here on every pair:
  (F1) 1 + sum_{n>=1} phi(n) x^n = (1 - x) S_(m-1)/S_m,          S_j = x^j P + eps P*.
  (F2) det(z - s_0 U) = S_(m-1)(z)  (eps = -1),  (z - 1) S_(m-1)(z)  (eps = +1);  s_0 = reflection in v_0.
  (F3) signature of the Gram matrix of v_0..v_(r-1):  one negative square (Salem) or none (flat).
  (F4) |det Lambda| = |S'(1)| |Res(P, P*)| / |P(1)|  (eps = -1),   4 P(1)^2 |Res(P, P*)|  (eps = +1).
  (F5) the positive definite prefix v_0..v_(j-1) is a root lattice: its type (A, D, E) from rank and determinant.
Data recorded: rank, determinant, first index where the Gram matrix stops being positive definite, type of the
prefix; for the lattice L_x of symmetric elements (the measure with integer moments): rank N, determinant, the
number k of vectors of norm 1 up to sign (L_x = Z^k + ...), and whether the compression of the operator x to
that Z^k is a non-cyclotomic integer symmetric matrix (then McKee-Smyth's theorem applies to the pair).

Usage: python lattice_view.py [flat_depth]     (flat_depth: depth of the tree used to collect flat pairs, default 16)
"""
import json
import os
import sys
import time
from fractions import Fraction as Fr
from math import gcd

from flint import fmpz_mat, fmpz_poly

import salem_m as A
from check_levels_of_powers import f_series

HERE = os.path.dirname(os.path.abspath(__file__))


# ------------------------------------------------------------------------------------------------ basics
def phi_sequence(P, m, n):
    f = f_series(P, m, n + 2)
    r = [1] + f[1:]
    phi = [2 - 2 * r[1]]
    for k in range(1, n + 1):
        phi.append(-(r[k + 1] - 2 * r[k] + r[k - 1]))
    return phi


def S_poly(P, j):
    """S_j = x^j P + eps P*  (ascending ints)."""
    k = len(P) - 1
    eps = 1 if P[0] > 0 else -1
    S = [0] * (k + j + 1)
    for i, c in enumerate(P[::-1]):
        S[i] += eps * c
    for i, c in enumerate(P):
        S[i + j] += c
    return S


def toeplitz(phi, idx):
    n = len(idx)
    return fmpz_mat(n, n, [phi[abs(a - b)] for a in idx for b in idx])


def det_int(M):
    return int(M.det()) if M.nrows() else 1


def inertia(M):
    """(positive, negative, zero) eigenvalue counts of a symmetric integer matrix: Descartes' rule on the
    characteristic polynomial, which is exact because all its roots are real."""
    n = M.nrows()
    if n == 0:
        return 0, 0, 0
    cp = M.charpoly()
    co = [int(cp[i]) for i in range(n + 1)]
    zero = 0
    while co[zero] == 0:
        zero += 1

    def changes(seq):
        s = [c for c in seq if c != 0]
        return sum(1 for a, b in zip(s, s[1:]) if (a > 0) != (b > 0))

    pos = changes(co)
    neg = changes([c if i % 2 == 0 else -c for i, c in enumerate(co)])
    assert pos + neg + zero == n
    return pos, neg, zero


def kernel_vector(phi, n):
    """Primitive integer vector spanning the kernel of the Gram matrix of v_0..v_(n-1) (corank one, and the Gram
    matrix of the first n - 1 vectors invertible)."""
    G = [[Fr(phi[abs(a - b)]) for b in range(n - 1)] + [Fr(-phi[abs(a - (n - 1))])] for a in range(n - 1)]
    m = n - 1
    for col in range(m):
        piv = next(rw for rw in range(col, m) if G[rw][col] != 0)
        G[col], G[piv] = G[piv], G[col]
        inv = 1 / G[col][col]
        G[col] = [x * inv for x in G[col]]
        for rw in range(m):
            if rw != col and G[rw][col] != 0:
                fct = G[rw][col]
                G[rw] = [a - fct * b for a, b in zip(G[rw], G[col])]
    y = [G[i][m] for i in range(m)] + [Fr(1)]
    den = 1
    for v in y:
        den = den * v.denominator // gcd(den, v.denominator)
    vec = [int(v * den) for v in y]
    g = 0
    for v in vec:
        g = gcd(g, abs(v))
    vec = [v // g for v in vec]
    assert all(sum(phi[abs(a - b)] * vec[b] for b in range(n)) == 0 for a in range(n))
    return vec


def sylvester_res(p, q):
    """Resultant of two integer polynomials (ascending lists), by the Sylvester determinant."""
    dp, dq = len(p) - 1, len(q) - 1
    n = dp + dq
    rows = []
    for i in range(dq):
        row = [0] * n
        for j, c in enumerate(reversed(p)):
            row[i + j] = c
        rows.append(row)
    for i in range(dp):
        row = [0] * n
        for j, c in enumerate(reversed(q)):
            row[i + j] = c
        rows.append(row)
    return int(fmpz_mat(n, n, [x for row in rows for x in row]).det())


def ade_type(size, det):
    if size == 1 and det == 2:
        return 'A1'
    if size == 8 and det == 1:
        return 'E8'
    if size == 7 and det == 2:
        return 'E7'
    if size == 6 and det == 3:
        return 'E6'
    if det == size + 1:
        return 'A%d' % size
    if det == 4 and size >= 4:
        return 'D%d' % size
    return '?(%d,%d)' % (size, det)


def components(phi, n):
    """Connected components of the graph on 0..n-1 with an edge when phi(|i-j|) != 0."""
    seen, comps = set(), []
    for s in range(n):
        if s in seen:
            continue
        comp, stack = [], [s]
        seen.add(s)
        while stack:
            a = stack.pop()
            comp.append(a)
            for b in range(n):
                if b not in seen and phi[abs(a - b)] != 0:
                    seen.add(b)
                    stack.append(b)
        comps.append(sorted(comp))
    return comps


def type_string(phi, n):
    out = {}
    for comp in components(phi, n):
        t = ade_type(len(comp), det_int(toeplitz(phi, comp)))
        out[t] = out.get(t, 0) + 1
    return ' + '.join('%s%s' % (t, '^%d' % c if c > 1 else '') for t, c in sorted(out.items()))


# ------------------------------------------------------------------------------------------------ L_x
def lx_gram(phi, n):
    """Gram matrix of 1, C_1, .., C_(n-1) (C_j = z^j + z^-j) for the measure sigma; X = matrix of <b_i, x b_j>."""
    B = lambda a: phi[abs(a)]
    g = [[0] * n for _ in range(n)]
    X = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i == 0 and j == 0:
                g[i][j] = phi[0] // 2
                X[i][j] = B(1)
            elif i == 0 or j == 0:
                a = i + j
                g[i][j] = B(a)
                X[i][j] = B(a + 1) + B(a - 1)
            else:
                g[i][j] = B(i + j) + B(i - j)
                X[i][j] = B(i + j + 1) + B(i + j - 1) + B(i - j + 1) + B(i - j - 1)
    return g, X


def short_vectors(g, bound=1, limit=2000000):
    """All integer vectors x != 0 with x^T g x <= bound, up to sign (g positive definite, exact).  Fincke-Pohst."""
    n = len(g)
    q = [[Fr(g[i][j]) for j in range(n)] for i in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            q[j][i] = q[i][j]
            q[i][j] = q[i][j] / q[i][i]
        for k in range(i + 1, n):
            for l in range(k, n):
                q[k][l] -= q[k][i] * q[i][l]
    qd = [float(q[i][i]) for i in range(n)]
    qo = [[float(q[i][j]) if j > i else 0.0 for j in range(n)] for i in range(n)]
    out = []
    x = [0] * n
    nodes = [0]

    def rec(i, rem):
        nodes[0] += 1
        if nodes[0] > limit:
            raise RuntimeError('short vector search too large')
        if i < 0:
            if any(x):
                # exact check
                v = sum(g[a][b] * x[a] * x[b] for a in range(n) for b in range(n))
                if 0 < v <= bound:
                    first = next(c for c in x if c != 0)
                    if first > 0:
                        out.append(list(x))
            return
        u = sum(qo[i][j] * x[j] for j in range(i + 1, n))
        rad = (max(rem, 0.0) / qd[i]) ** 0.5 + 1e-9
        lo = int(-(-(-rad - u) // 1))
        hi = int((rad - u) // 1)
        for xi in range(lo, hi + 1):
            x[i] = xi
            rec(i - 1, rem - qd[i] * (xi + u) ** 2)
        x[i] = 0

    rec(n - 1, float(bound) + 1e-9)
    return out


def chebyshev_lift(chi):
    """z^k chi(z + 1/z) for chi an fmpz_poly of degree k."""
    k = chi.degree()
    z = fmpz_poly([0, 1])
    z21 = fmpz_poly([1, 0, 1])
    R = fmpz_poly([0])
    for n in range(k + 1):
        R += int(chi[n]) * z ** (k - n) * z21 ** n
    return R


def is_cyclotomic_product(R):
    content, facs = R.factor()
    for q, e in facs:
        if q.degree() == 0:
            continue
        if q.degree() == 1 and q[0] == 0:
            continue
        if not q.is_cyclotomic():
            return False
    return True


# ------------------------------------------------------------------------------------------------ one pair
def analyse(P, m, want_lx=True):
    k = len(P) - 1
    eps = 1 if P[0] > 0 else -1
    nmax = 2 * (k + m) + 8
    phi = phi_sequence(P, m, 2 * nmax + 4)
    rec = {'P': P, 'm': m, 'eps': eps, 'deg': k}
    # (F1)
    Sm, Sm1 = S_poly(P, m), S_poly(P, m - 1)
    num = [0] * (len(Sm1) + 1)
    for i, c in enumerate(Sm1):
        num[i] += c
        num[i + 1] -= c
    ser = []
    nser = min(60, len(phi))
    for i in range(nser):
        s = (num[i] if i < len(num) else 0) - sum(Sm[j] * ser[i - j] for j in range(1, min(i, len(Sm) - 1) + 1))
        assert s % Sm[0] == 0
        ser.append(s // Sm[0])
    rec['F1'] = (ser[0] == phi[0] // 2 and ser[1:nser] == phi[1:nser])
    # determinants D_j of the Gram matrices of v_0..v_(j-1).  D_j can vanish for j below the rank (a stage where
    # the span is degenerate), so the rank is the largest j with D_j != 0.
    jmax = k + m + 2
    D = [1] + [det_int(toeplitz(phi, list(range(j)))) for j in range(1, jmax + 1)]
    r = max(j for j in range(jmax + 1) if D[j] != 0)
    assert r < jmax
    pos, neg, zero = inertia(toeplitz(phi, list(range(r))))
    jpd = 0
    while jpd < r and D[jpd + 1] > 0:
        jpd += 1
    rec.update({'rank': r, 'det': D[r], 'neg': neg, 'pd_prefix': jpd, 'prefix_type': type_string(phi, jpd),
                'prefix_det': D[jpd]})
    if jpd < r:
        rec['next_det'] = D[jpd + 1]
        p1, n1, z1 = inertia(toeplitz(phi, list(range(jpd + 1))))
        rec['next_inertia'] = [p1, n1, z1]
        if n1 == 0 and z1 == 1:
            # affine stage: kernel vector kappa (primitive), quotient lattice of determinant D_jpd / kappa_last^2
            kap = kernel_vector(phi, jpd + 1)
            d = Fr(D[jpd], kap[-1] ** 2)
            assert d.denominator == 1
            rec['affine_type'] = ade_type(jpd, int(d)) + '~' if len(components(phi, jpd + 1)) == 1 else \
                'reducible(%d)' % int(d)
        zeros = 0
        while jpd + 1 + zeros <= r and D[jpd + 1 + zeros] == 0:
            zeros += 1
        rec['degenerate_steps'] = zeros
    # (F4)
    resPP = abs(sylvester_res(P, P[::-1]))
    P1 = sum(P)
    dS1 = sum(i * c for i, c in enumerate(Sm))
    rec['res'] = resPP
    if eps == -1:
        rec['F4'] = (abs(D[r]) * abs(P1) == abs(dS1) * resPP) if dS1 != 0 else None
    else:
        rec['F4'] = (abs(D[r]) == 4 * P1 * P1 * resPP)
    # (F2)
    S1 = fmpz_poly(Sm)
    zm1 = fmpz_poly([-1, 1])
    a = 0
    while S1(1) == 0:
        S1 = S1 // zm1
        a += 1
    rec['mult1'] = a
    if S1.degree() == r and a <= 1:
        if S1[r] < 0:
            S1 = -S1
        U = fmpz_mat(r, r)
        for i in range(r - 1):
            U[i + 1, i] = 1
        for i in range(r):
            U[i, r - 1] = -int(S1[i])
        s0 = fmpz_mat(r, r)
        for i in range(r):
            s0[i, i] = 1
        for jj in range(r):
            s0[0, jj] = s0[0, jj] - phi[jj]
        V = s0 * U
        cp = V.charpoly()
        target = fmpz_poly(Sm1)
        if eps == 1:
            target = target * zm1
        if target[target.degree()] < 0:
            target = -target
        rec['F2'] = (cp == target)
    else:
        rec['F2'] = None
    if want_lx:
        n = 0
        dets = []
        while True:
            n += 1
            g, X = lx_gram(phi, n)
            d = det_int(fmpz_mat(n, n, [c for row in g for c in row]))
            if d == 0:
                break
            dets.append(d)
        N = n - 1
        g, X = lx_gram(phi, N)
        rec['N'] = N
        rec['det_x'] = dets[-1]
        rec['pd_x'] = all(d > 0 for d in dets)
        if rec['pd_x']:
            try:
                sv = short_vectors(g, 1)
                rec['unit_vectors'] = len(sv)
                if sv:
                    kk = len(sv)
                    X11 = fmpz_mat(kk, kk, [sum(sv[a][i] * X[i][j] * sv[b][j] for i in range(N) for j in range(N))
                                            for a in range(kk) for b in range(kk)])
                    rec['X11_cyclotomic'] = is_cyclotomic_product(chebyshev_lift(X11.charpoly()))
            except RuntimeError:
                rec['unit_vectors'] = None
    return rec


def load_pairs():
    pairs = []
    for r in json.load(open(os.path.join(HERE, 'out', 'table_m_ge_3.json'))):
        pairs.append((r['P'], r['m'], r['theta_m']))
    for name in ('m2_9over8_6over5.json', 'm2_6over5_13over10.json'):
        for r in json.load(open(os.path.join(HERE, 'out', name)))['inside']:
            pairs.append((r['P'], 2, r['theta_m']))
    return pairs


def main():
    flat_depth = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    t0 = time.time()
    out = {'salem': [], 'flat': []}
    # ---------------- Salem pairs
    pairs = load_pairs()
    bad = 0
    for idx, (P, m, th) in enumerate(pairs):
        rec = analyse(P, m)
        rec['tau'] = th[:12]
        ok = rec['F1'] and rec['F2'] is not False and rec['F4'] is not False and rec['neg'] == 1
        if not ok:
            bad += 1
            print('CHECK FAILS:', {k: v for k, v in rec.items() if k != 'P'}, P)
        out['salem'].append(rec)
        if (idx + 1) % 100 == 0:
            print('   %d pairs, %.0f s' % (idx + 1, time.time() - t0), flush=True)
    S = out['salem']
    print('Salem pairs: %d;  checks F1 (generating function), F2 (twisted element), F3 (one negative square), '
          'F4 (determinant) failing: %d' % (len(S), bad))
    print('   F2 not applicable: %d, F4 not applicable: %d' % (sum(1 for r in S if r['F2'] is None),
                                                              sum(1 for r in S if r['F4'] is None)))
    # prefix types
    tally = {}
    for r in S:
        key = (r['m'] if r['m'] <= 3 else 4, r['prefix_type'], r.get('affine_type', 'no affine stage'))
        tally[key] = tally.get(key, 0) + 1
    print('positive definite prefix, then the next stage (m [4 means >= 4]; prefix type; affine type): pairs')
    for key, c in sorted(tally.items(), key=lambda kv: (kv[0][0], -kv[1])):
        print('   m=%s  %-22s -> %-18s %d' % (('>=4' if key[0] == 4 else key[0]), key[1], key[2], c))
    print('inertia (pos, neg, zero) of the first Gram matrix which is not positive definite: pairs')
    print('  ', sorted({d: sum(1 for r in S if tuple(r['next_inertia'][1:]) == d) for d in
                        set(tuple(r['next_inertia'][1:]) for r in S)}.items()), ' as (neg, zero)')
    print('number of consecutive degenerate steps after the prefix: pairs',
          sorted({d: sum(1 for r in S if r['degenerate_steps'] == d) for d in
                  set(r['degenerate_steps'] for r in S)}.items()))
    print('distribution of (rank - prefix length):',
          sorted({d: sum(1 for r in S if r['rank'] - r['pd_prefix'] == d) for d in
                  set(r['rank'] - r['pd_prefix'] for r in S)}.items()))
    print('unimodular Lambda: %d;  det Lambda distribution (smallest): %s' % (
        sum(1 for r in S if abs(r['det']) == 1),
        sorted({d: sum(1 for r in S if abs(r['det']) == d) for d in set(abs(r['det']) for r in S)}.items())[:12]))
    # L_x
    full = [r for r in S if r.get('unit_vectors') == r['N']]
    ms = [r for r in S if r.get('X11_cyclotomic') is False]
    print('L_x: pairs with L_x = Z^N: %d;  pairs to which McKee-Smyth applies through the Z^k part: %d' % (
        len(full), len(ms)))
    by_tau = {}
    for r in S:
        by_tau.setdefault(r['tau'][:9], []).append(r)
    print('Salem numbers: %d;  with a pair having L_x = Z^N: %d;  with a pair covered by McKee-Smyth: %d' % (
        len(by_tau), sum(1 for v in by_tau.values() if any(r.get('unit_vectors') == r['N'] for r in v)),
        sum(1 for v in by_tau.values() if any(r.get('X11_cyclotomic') is False for r in v))))
    print('   not covered:', sorted(t for t, v in by_tau.items() if not any(r.get('X11_cyclotomic') is False
                                                                              for r in v)))
    print('distribution of the number of unit vectors k (pairs):',
          sorted({d: sum(1 for r in S if r.get('unit_vectors') == d) for d in
                  set(r.get('unit_vectors') for r in S) if d is not None}.items()))
    # ---------------- flat pairs from the tree
    print('flat pairs: tree for m = 2, beta = 13/10, upper test only, depth %d ...' % flat_depth, flush=True)
    terms, stats, opn = A.search(2, Fr(13, 10), None, maxdepth=flat_depth, max_nodes=4000000)
    rows, problems = A.classify(terms, 2, Fr(13, 10))
    flats = [r for r in rows if r['salem'] is None]
    print('   %d nodes, %d terminals, %d Pisot polynomials with theta_2 = 1, %d open nodes, %.0f s' % (
        stats['nodes'], len(terms), len(flats), len(opn), time.time() - t0), flush=True)
    fbad = 0
    ftally = {}
    for r in flats:
        rec = analyse(r['P'], 2, want_lx=False)
        full_type = type_string(phi_sequence(r['P'], 2, 2 * rec['rank'] + 4), rec['rank']) if rec['neg'] == 0 else '-'
        rec['type'] = full_type
        ok = rec['F1'] and rec['neg'] == 0 and '?' not in full_type
        if not ok:
            fbad += 1
            print('   FLAT CHECK FAILS:', {k: v for k, v in rec.items() if k != 'P'}, r['P'])
        ftally[full_type] = ftally.get(full_type, 0) + 1
        out['flat'].append(rec)
    print('flat pairs: %d;  not positive definite or not of type A, D, E: %d' % (len(flats), fbad))
    print('types of the flat lattices (type: number of pairs):')
    for key, c in sorted(ftally.items(), key=lambda kv: -kv[1]):
        print('   %-30s %d' % (key, c))
    with open(os.path.join(HERE, 'out', 'lattice_view.json'), 'w') as fh:
        json.dump(out, fh)
    print('total %.0f s' % (time.time() - t0))
    print('LATTICE CHECKS PASSED' if bad == 0 and fbad == 0 else 'LATTICE CHECKS: SEE FAILURES')


if __name__ == '__main__':
    main()
