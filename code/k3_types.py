"""Kind (K3) as a finite computation (notes 5.53 D).

A TYPE is: m orbits, D_i in {0, 1} (= D_1 of the orbit), and for every linked pair (i, j) the numbers
(B_ij, B_ji) = number of links from a root of O_i to O_j and back, allowed by Remark 9 of paper 9:
   D = (0,0): (1,1) label 3; (1,2),(2,1) label 4; (1,3),(3,1) label 6; (1,4),(4,1),(2,2) label infinity;
   D = (1,0): (1,1) label 4; (1,2),(2,1) label infinity;      D = (1,1): (1,1) label infinity.
The sizes d_i of the orbits satisfy d_i B_ij = d_j B_ji; the folded matrix is E_ii = d_i (2 - D_i),
E_ij = -d_i B_ij.  A type is of POSITIVE TYPE if E is positive semidefinite and HYPERBOLIC if E is not positive
semidefinite while all its proper principal submatrices are (exact arithmetic).

Part 1: all connected types of positive type with at most 9 orbits and all hyperbolic types with 3..10 orbits,
        obtained by adding one orbit at a time (a non-cut vertex can always be removed).
Part 2: for each hyperbolic type, the sizes d = delta * d0 (d0 primitive), e_i = d_i / (1 + D_i),
        g = gcd(e_i), twist = lcm(d_i).  Necessary condition (Lemma 8 of paper 9): for every g-th root of unity
        zeta != 1 the normalised matrix with the phases zeta^(-t) on the links is positive semidefinite, for
        some voltages t in Z/g on the links (0 on a spanning tree).  The program finds all delta for which this
        is possible, with a proved bound on g (Dirichlet's theorem and the Perron vector), hence the largest
        twist of each type, and compares with 33 and with the bound alpha < A(twist) of Theorem 6.
Usage: python k3_types.py [nmax]      Output: out/k3_types.json and a printed summary.
"""
import itertools, json, math, sys, time, collections
import numpy as np
from fractions import Fraction as Fr
from flint import fmpz_mat

OPTS = {(0, 0): [(1, 1), (1, 2), (2, 1), (1, 3), (3, 1), (1, 4), (4, 1), (2, 2)],
        (1, 0): [(1, 1), (1, 2), (2, 1)], (0, 1): [(1, 1), (1, 2), (2, 1)], (1, 1): [(1, 1)]}
T0 = 203 / 200


def inertia(E):
    """(positive, zero, negative) numbers of eigenvalues of an integer symmetric matrix, exactly"""
    n = len(E)
    p = fmpz_mat(n, n, [int(x) for row in E for x in row]).charpoly()
    c = [int(p[k]) for k in range(n + 1)]
    zero = next(k for k in range(n + 1) if c[k] != 0)
    nz = [x for x in c if x != 0]
    pos = sum(1 for a, b in zip(nz, nz[1:]) if (a > 0) != (b > 0))
    return pos, zero, n - zero - pos


def sizes(n, D, B):
    """primitive positive integer sizes with d_i B_ij = d_j B_ji, or None (not connected / not consistent)"""
    d = [None] * n; d[0] = Fr(1); stack = [0]
    while stack:
        i = stack.pop()
        for j in range(n):
            if B[i][j]:
                dj = d[i] * B[i][j] / B[j][i]
                if d[j] is None:
                    d[j] = dj; stack.append(j)
                elif d[j] != dj:
                    return None
    if any(x is None for x in d):
        return None
    L = 1
    for x in d:
        L = L * x.denominator // math.gcd(L, x.denominator)
    v = [int(x * L) for x in d]
    g = 0
    for x in v:
        g = math.gcd(g, x)
    return [x // g for x in v]


def folded(n, D, B, d):
    return [[d[i] * (2 - D[i]) if i == j else -d[i] * B[i][j] for j in range(n)] for i in range(n)]


def sub(E, keep):
    return [[E[a][b] for b in keep] for a in keep]


def invariants(n, D, B):
    inv = [(D[i],) for i in range(n)]
    for _ in range(3):
        new = [(inv[i], tuple(sorted((B[i][j], B[j][i], inv[j]) for j in range(n) if B[i][j]))) for i in range(n)]
        uniq = sorted(set(new)); inv = [uniq.index(x) for x in new]
        inv = [(D[i], inv[i]) for i in range(n)]
    final = [(D[i], tuple(sorted((B[i][j], B[j][i], inv[j]) for j in range(n) if B[i][j]))) for i in range(n)]
    return final


def isomorphic(X, Y):
    n, D, B = X; n2, D2, B2 = Y
    if n != n2:
        return False
    ix = invariants(n, D, B); iy = invariants(n, D2, B2)
    if sorted(ix) != sorted(iy):
        return False
    order = [0]; seen = {0}
    while len(order) < n:                       # BFS order of X
        for i in list(order):
            for j in range(n):
                if B[i][j] and j not in seen:
                    seen.add(j); order.append(j)
    img = {}
    used = set()

    def rec(k):
        if k == n:
            return True
        i = order[k]
        for c in range(n):
            if c in used or iy[c] != ix[i]:
                continue
            if all(B[i][a] == B2[c][img[a]] and B[a][i] == B2[img[a]][c] for a in order[:k]):
                img[i] = c; used.add(c)
                if rec(k + 1):
                    return True
                del img[i]; used.discard(c)
        return False
    return rec(0)


class Store:
    def __init__(self):
        self.by_key = collections.defaultdict(list); self.items = []

    def add(self, X):
        n, D, B = X
        key = (n, tuple(sorted(invariants(n, D, B))))
        for Y in self.by_key[key]:
            if isomorphic(X, Y):
                return False
        self.by_key[key].append(X); self.items.append(X)
        return True


def extensions(X, kmax):
    """all one-orbit extensions of the type X (connected), as (Dnew, {old index: (Bnew_old, Bold_new)})"""
    n, D, B = X
    d = sizes(n, D, B)
    out = []
    for Dn in (0, 1):
        links = {}

        def ok_sub(S, opts, dn):
            # the principal submatrix on S + (new) must be positive semidefinite when it is a proper part
            L = dn.denominator
            k = len(S)
            dd = [d[i] * L for i in S] + [int(dn * L)]
            DD = [D[i] for i in S] + [Dn]
            BB = [[B[S[a]][S[b]] for b in range(k)] + [opts[a][1]] for a in range(k)] + [[opts[a][0] for a in range(k)] + [0]]
            return inertia(folded(k + 1, DD, BB, dd))[2] == 0

        def rec(j, dn):
            if j == n:
                if links:
                    out.append((Dn, dict(links)))
                return
            rec(j + 1, dn)
            if len(links) >= kmax:
                return
            for opt in OPTS[(Dn, D[j])]:
                dj = Fr(d[j] * opt[1], opt[0])
                if dn is not None and dj != dn:
                    continue
                S = list(links.keys()) + [j]
                if len(S) + 1 < n + 1 and not ok_sub(S, [links[i] for i in links] + [opt], dj):
                    continue
                links[j] = opt
                rec(j + 1, dj)
                del links[j]
        rec(0, None)
    return out


def build(X, ext):
    n, D, B = X; Dn, links = ext
    B2 = [list(row) + [0] for row in B] + [[0] * (n + 1)]
    for j, (bn, bo) in links.items():
        B2[n][j] = bn; B2[j][n] = bo
    return (n + 1, tuple(D) + (Dn,), tuple(tuple(r) for r in B2))


def part1(nmax):
    T = {1: Store()}; H = {}
    T[1].add((1, (0,), ((0,),))); T[1].add((1, (1,), ((0,),)))
    t0 = time.time()
    for n in range(2, nmax + 1):
        T[n] = Store(); H[n] = Store()
        kmax = 5 if n <= 6 else 4
        for X in T[n - 1].items:
            for ext in extensions(X, kmax):
                Y = build(X, ext)
                m, D, B = Y
                d = sizes(m, D, B)
                if d is None:
                    continue
                E = folded(m, D, B, d)
                if inertia(E)[2] == 0:
                    if n < nmax:
                        T[n].add(Y)
                elif m >= 3 and all(inertia(sub(E, [a for a in range(m) if a != r]))[2] == 0 for r in range(m - 1)):
                    H[n].add(Y)
        print('   n = %2d: positive type %4d, hyperbolic %4d   (%d s)' % (n, len(T[n].items), len(H[n].items), time.time() - t0), flush=True)
    return T, H


def label_of(D, B, i, j):
    num = B[i][j] * B[j][i]; den = (2 - D[i]) * (2 - D[j])
    return {Fr(1, 4): 3, Fr(1, 2): 4, Fr(3, 4): 6, Fr(1): 'inf'}[Fr(num, den)]


def part2_type(X, two_edges):
    """two_edges: set of pairs (i, j), i < j, with (B_ij, B_ji) = (2, 2) realised by two link classes"""
    n, D, B = X
    d0 = sizes(n, D, B)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n) if B[i][j]]
    edges = []                                             # multigraph: (i, j, weight c)
    for (i, j) in pairs:
        c = math.sqrt(B[i][j] * B[j][i] / ((2 - D[i]) * (2 - D[j])))
        if (i, j) in two_edges:
            edges += [(i, j, c / 2), (i, j, c / 2)]
        else:
            edges.append((i, j, c))
    # spanning tree of the multigraph
    comp = list(range(n)); tree = []; free = []
    def find(a):
        while comp[a] != a:
            a = comp[a]
        return a
    for idx, (i, j, c) in enumerate(edges):
        a, b = find(i), find(j)
        if a != b:
            comp[a] = b; tree.append(idx)
        else:
            free.append(idx)
    b1 = len(free)
    M0 = np.eye(n)
    for (i, j, c) in edges:
        M0[i, j] -= c; M0[j, i] -= c
    ev, vec = np.linalg.eigh(M0)
    u = np.abs(vec[:, 0]); kappa = -float(u @ M0 @ u)
    assert kappa > 1e-9
    Q = np.array([[B[i][j] if i != j else D[i] for j in range(n)] for i in range(n)], dtype=float)
    alpha = float(max(np.linalg.eigvals(Q).real))
    L0 = 1
    for x in d0:
        L0 = L0 * x // math.gcd(L0, x)
    res = dict(n=n, D=list(D), d0=d0, b1=b1, alpha=alpha, lcm0=L0,
               edges=[(i, j, label_of(D, B, i, j), B[i][j], B[j][i], 'two' if (i, j) in two_edges else '') for (i, j) in pairs])
    if b1 == 0:
        gmax = 1
    else:
        ws = [2 * edges[idx][2] * u[edges[idx][0]] * u[edges[idx][1]] for idx in free]
        W = sum(ws)
        Qd = 2
        while W * (1 - math.cos(2 * math.pi / Qd)) >= kappa * (1 - 1e-9):
            Qd += 1
        g_dir = Qd ** b1
        # packing bound: with V = {sum w_c (1 - cos theta_c) < kappa / 4} the sets z + V (z in Z) are pairwise
        # disjoint, and V contains the ellipsoid with half-axes sqrt(kappa / (2 w_c)), cut at pi
        ax = [min(math.sqrt(kappa / (2 * w)), math.pi) for w in ws]
        vb = math.pi ** (b1 / 2) / math.gamma(b1 / 2 + 1)
        g_pack = int((2 * math.pi) ** b1 / (vb * math.prod(ax)) * (1 + 1e-9))
        gmax = min(g_dir, g_pack)
    res['gmax'] = gmax
    admissible = []
    cache = {}
    for delta in range(1, 2 * gmax + 1):
        dd = [delta * x for x in d0]
        if any(D[i] == 1 and dd[i] % 2 for i in range(n)):
            continue
        g = 0
        for i in range(n):
            g = math.gcd(g, dd[i] // (1 + D[i]))
        if g > gmax:
            continue
        if g not in cache:
            cache[g] = (g == 1) or voltages_exist(n, edges, free, g)
        if cache[g]:
            admissible.append((delta, g, delta * L0))
    res['admissible'] = admissible
    res['max_twist'] = max(a[2] for a in admissible)
    return res


def psd_mask(n, tree_edges, free_edges, cand, k, g):
    """for each row t of cand: is M(omega^(-k t)) positive semidefinite ?"""
    ph = np.exp(-2j * np.pi * ((k * cand) % g) / g)
    if n == 3:
        m = {key: np.zeros(len(cand), dtype=complex) for key in ((0, 1), (0, 2), (1, 2))}
        for (i, j, c) in tree_edges:
            m[(i, j)] -= c
        for col, (i, j, c) in enumerate(free_edges):
            m[(i, j)] -= c * ph[:, col]
        a, b_, c_ = m[(0, 1)], m[(1, 2)], m[(0, 2)]
        det = 1 + 2 * np.real(a * b_ * np.conj(c_)) - np.abs(a) ** 2 - np.abs(b_) ** 2 - np.abs(c_) ** 2
        return (np.abs(a) ** 2 <= 1 + 1e-9) & (np.abs(b_) ** 2 <= 1 + 1e-9) & (np.abs(c_) ** 2 <= 1 + 1e-9) & (det >= -1e-9)
    Mz = np.zeros((len(cand), n, n), dtype=complex)
    Mz[:] = np.eye(n)
    for (i, j, c) in tree_edges:
        Mz[:, i, j] -= c; Mz[:, j, i] -= c
    for col, (i, j, c) in enumerate(free_edges):
        Mz[:, i, j] -= c * ph[:, col]; Mz[:, j, i] -= c * np.conj(ph[:, col])
    return np.linalg.eigvalsh(Mz)[:, 0] >= -1e-9


def voltages_exist(n, edges, free, g):
    """is there t in (Z/g)^free, generating a subgroup of order g, with M(omega^(-k t)) positive semidefinite
    for k = 1 .. g-1 ?  One generator per cyclic subgroup: the first voltage is 0 or a divisor of g."""
    b = len(free)
    tree_edges = [edges[idx] for idx in range(len(edges)) if idx not in free]
    free_edges = [edges[idx] for idx in free]
    first = [t for t in range(g) if t == 0 or g % t == 0]
    lead_dims = max(0, b - 3)
    tail_dims = b - 1 - lead_dims
    if tail_dims == 0:
        tail = np.zeros((1, 0), dtype=np.int64)
    else:
        tail = np.array(list(itertools.product(range(g), repeat=tail_dims)), dtype=np.int64).reshape(-1, tail_dims)
    for a in first:
        for lead in itertools.product(range(g), repeat=lead_dims):
            head = np.array((a,) + lead, dtype=np.int64)
            cand = np.concatenate([np.tile(head, (len(tail), 1)), tail], axis=1)
            gc = np.gcd.reduce(np.concatenate([cand, np.full((len(cand), 1), g, dtype=np.int64)], axis=1), axis=1)
            cand = cand[gc == 1]
            for k in range(1, g):
                if len(cand) == 0:
                    break
                cand = cand[psd_mask(n, tree_edges, free_edges, cand, k, g)]
            if len(cand):
                return True
    return False

def main():
    nmax = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    print('=== Part 1: types of positive type and hyperbolic types')
    T, H = part1(nmax)
    print('=== Part 2: hyperbolic types, sizes and twists')
    rows = []
    t0 = time.time()
    tick = [60]
    for n in range(3, nmax + 1):
        for X in H[n].items:
            m, D, B = X
            twos = [(i, j) for i in range(m) for j in range(i + 1, m) if (B[i][j], B[j][i]) == (2, 2)]
            for r in range(len(twos) + 1):
                for S in itertools.combinations(twos, r):
                    rows.append(part2_type(X, set(S)))
                    if time.time() - t0 > tick[0]:
                        tick[0] += 60
                        print('      ... %d types done, last: n=%d b1=%d gmax=%d (%d s)' % (len(rows), rows[-1]['n'], rows[-1]['b1'], rows[-1]['gmax'], time.time() - t0), flush=True)
        print('   n = %2d done (%d s)' % (n, time.time() - t0), flush=True)
    json.dump(rows, open('out/k3_types.json', 'w'))
    trees = [r for r in rows if r['b1'] == 0]; cyc = [r for r in rows if r['b1'] > 0]
    print('hyperbolic types (with the two realisations of each link (2,2)): %d; trees of links: %d; with a cycle: %d' % (len(rows), len(trees), len(cyc)))
    for n in range(3, nmax + 1):
        a = [r for r in trees if r['n'] == n]; b = [r for r in cyc if r['n'] == n]
        print('   n = %2d: trees %4d (largest twist %s), with a cycle %4d (largest twist %s, largest bound on g %s, largest g found %s)' % (
            n, len(a), max([r['max_twist'] for r in a] or [0]), len(b), max([r['max_twist'] for r in b] or [0]),
            max([r['gmax'] for r in b] or [0]), max([x[1] for r in b for x in r['admissible']] or [0])))
    A = lambda dd: T0 ** (dd / 2) + T0 ** (-dd / 2)
    big = [(r, a) for r in rows for a in r['admissible'] if a[2] >= 33]
    print('pairs (type, sizes) with twist >= 33: %d; of which alpha < A(twist) (not excluded by the beta bound): %d' % (
        len(big), sum(1 for r, a in big if r['alpha'] < A(a[2]))))
    for r, a in sorted(big, key=lambda t: -t[1][2])[:40]:
        print('   twist %3d (delta %d, g %d): n=%d D=%s d0=%s b1=%d alpha=%.4f A=%.4f %s edges=%s' % (
            a[2], a[0], a[1], r['n'], r['D'], r['d0'], r['b1'], r['alpha'], A(a[2]), 'OPEN' if r['alpha'] < A(a[2]) else 'excluded', r['edges']))
    print('all hyperbolic types with a cycle:')
    for r in sorted(cyc, key=lambda r: (r['n'], -r['max_twist'])):
        print('   n=%d D=%s d0=%s b1=%d gmax=%d alpha=%.4f max twist %d  (delta, g, twist): %s  edges=%s' % (
            r['n'], r['D'], r['d0'], r['b1'], r['gmax'], r['alpha'], r['max_twist'], r['admissible'], [(e[0], e[1], e[2], e[5]) for e in r['edges']]))


if __name__ == '__main__':
    main()
