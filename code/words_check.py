"""Checks for the note "the equation of a word and families of mirrors" on the 576 known pairs (P,2).

A. Every pair: the word U = s_(rho_1) .. s_(rho_k) sigma along the axis (computed as in kinds_check.py).
   The characteristic polynomial of sigma is a product of cyclotomic polynomials (exact factorisation);
   N = lcm of their orders, u = sigma^N is unipotent, and the orbit of a letter rho is finite if and only if
   (u - 1) rho = 0 (exact).  One-letter sub-words: s_rho sigma is hyperbolic iff D1 >= 3 (finite orbits), and
   then its spectral radius is the root of Psi_rho, at most tau and at least Lehmer's number.
B. Pairs with a letter of infinite orbit (parabolic core): nu = u - 1, n maximal with nu^n != 0; the image of
   nu^n is a line spanned by a primitive isotropic f0 with sigma f0 = f0 and <f0, letter> <= 0; for a letter
   with infinite orbit h0 = -<f0, rho> > 0, w(n) = -<rho, sigma^n rho> >= 0, the form is positive
   semidefinite on the combinations of sum 0, and mu = spectral radius of s_rho sigma satisfies
   sum w(n) mu^-n = 1 and 203/200 < mu <= tau.
C. Pairs with finite orbits: Gram matrix of Gamma; the criterion "negative vector iff folded matrix not
   positive semidefinite" on subsets of orbits; the minimal parts; for each: connected, alpha, beta,
   tau^d' >= beta (or the bound for a product <= -3), alpha = largest eigenvalue of the folded adjacency
   matrix; kind 3: the Coxeter diagram (labels, signature, proper principal minors, sizes), trees;
   kind 2: the two-orbit equation against the matrix of s_a s_b sigma, and its root <= tau.
D. The values below 1.31 of the two-orbit lists (out/two_families.json) against the 576 numbers tau.

Usage: python words_check.py [first last]     Output: out/words_check.json and a printed summary.
"""
import json, sys, time, math, itertools, collections, random
import numpy as np
from fractions import Fraction as Fr
from flint import fmpz_mat, fmpz_poly
from lattice_view import load_pairs
from kinds_check import word_data, is_psd

LEH = 1.1762808182599175
GOLD = (1 + 5 ** 0.5) / 2
THETA0 = 1.3247179572447460
T0 = 203 / 200
BIG = (7 + 3 * 5 ** 0.5) / 2


def fm(M):
    r = M.shape[0]
    return fmpz_mat(r, r, [int(M[i, j]) for i in range(r) for j in range(r)])


def cyclo_data(M):
    """(all factors cyclotomic?, lcm of the orders of the cyclotomic factors, coefficients of the other part)"""
    cp = fm(M).charpoly()
    cont, facs = cp.factor()
    N = 1
    rest = fmpz_poly([1])
    for f, e in facs:
        n = f.is_cyclotomic()
        if n:
            N = N * n // math.gcd(N, n)
        else:
            for _ in range(e):
                rest = rest * f
    return rest.degree() == 0, N, [int(rest[i]) for i in range(rest.degree() + 1)]


def radius(M):
    """spectral radius, from the exact factorisation of the characteristic polynomial"""
    allc, N, rest = cyclo_data(M)
    if allc:
        return 1.0
    return float(max(abs(np.roots(rest[::-1]))))


def mpow(M, n, I):
    R = I.copy(); B = M.copy()
    while n:
        if n & 1:
            R = R.dot(B)
        n >>= 1
        if n:
            B = B.dot(B)
    return R


def nonzero(M):
    return any(int(c) != 0 for c in M.flat)


def orbits_exact(D):
    sig = D['sig']; I = D['I']
    allc, N, rest = cyclo_data(sig)
    u = mpow(sig, N, I)
    nu = u - I
    orbits = []; orbit_of = {}; letter_orbit = []
    for rho in D['letters']:
        key = tuple(rho)
        if key in orbit_of:
            letter_orbit.append(orbit_of[key]); continue
        v = np.array(rho, dtype=object)
        fin = not nonzero(nu.dot(v))
        idx = len(orbits)
        if fin:
            orb = [key]; w = v
            while True:
                w = sig.dot(w); t = tuple(int(c) for c in w)
                if t == key:
                    break
                orb.append(t)
                assert len(orb) <= N
            assert N % len(orb) == 0
            for o in orb:
                orbit_of[o] = idx
            orbits.append(orb)
        else:
            orbit_of[key] = idx
            orbits.append(None)
        letter_orbit.append(idx)
    return allc, N, nu, orbits, letter_orbit


def poly_mul(a, b):
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                out[i + j] += x * y
    return out


def poly_sub(a, b):
    n = max(len(a), len(b))
    return [(a[i] if i < len(a) else 0) - (b[i] if i < len(b) else 0) for i in range(n)]


def roots_inside(coeffs):
    """roots of modulus < 1 of the polynomial with the given integer coefficients (increasing degree).
    The polynomial is factored exactly; cyclotomic factors (roots on the unit circle) and powers of x are
    dropped, and the roots of each other irreducible factor (simple roots) are computed numerically."""
    c = [int(x) for x in coeffs]
    while c and c[-1] == 0:
        c.pop()
    cont, facs = fmpz_poly(c).factor()
    out = []
    for f, e in facs:
        if f.degree() == 0 or f.is_cyclotomic():
            continue
        if f.degree() == 1 and int(f[0]) == 0:
            continue
        rts = np.roots([float(int(f[i])) for i in range(f.degree(), -1, -1)])
        out += [z for z in rts if abs(z) < 1 - 1e-9] * e
    return out


def one_letter(D, j, orbit, rec):
    """Theorem (one orbit)(a) for the letter j with finite orbit"""
    ip = D['ip']; tau = D['tau']
    q = len(orbit)
    u = [0] + [-ip(orbit[0], orbit[n]) for n in range(1, q)]
    D1 = sum(u)
    mu = radius(D['Rl'][j].dot(D['sig']))
    hyp = mu > 1 + 1e-9
    ok = (hyp == (D1 >= 3)) and min(u) >= 0
    if hyp:
        Psi = [-x for x in u] + [0]
        Psi[0] += 1; Psi[q] += 1
        ins = roots_inside(Psi)
        ok = ok and len(ins) == 1 and abs(1 / ins[0].real - mu) < 1e-8 * mu and mu <= tau * (1 + 1e-11) and mu >= LEH - 1e-9
        # positivity property of Psi
        vals = [2 - sum(u[n] * math.cos(2 * math.pi * k * n / q) for n in range(q)) for k in range(1, q)]
        ok = ok and (not vals or min(vals) >= -1e-9)
    rec['one_letter_tests'] += 1
    rec['one_letter_fail'] += (not ok)
    rec['fat'] += hyp
    return D1, mu


def parabolic(D, nu, orbits, letter_orbit, NT=3000, MW=40):
    """Part B.  Returns a dict of results for one pair with an infinite orbit."""
    r = D['r']; sig = D['sig']; ip = D['ip']; letters = D['letters']; tau = D['tau']
    Gi = D['L']['G']
    out = {}
    Pw = nu.copy(); n = 1
    while True:
        Q = Pw.dot(nu)
        if not nonzero(Q):
            break
        Pw = Q; n += 1
    out['nilpotency'] = n
    cols = [[int(Pw[i, j]) for i in range(r)] for j in range(r)]
    c = next(col for col in cols if any(col))
    p = next(i for i in range(r) if c[i])
    out['rank_one'] = all(all(col[i] * c[p] == c[i] * col[p] for i in range(r)) for col in cols)
    g = 0
    for x in c:
        g = math.gcd(g, abs(x))
    f0 = [x // g for x in c]
    out['isotropic'] = (ip(f0, f0) == 0)
    sf = [int(x) for x in sig.dot(np.array(f0, dtype=object))]
    out['sigma_fixes_f0'] = (sf == f0)
    prods = [ip(f0, rho) for rho in letters]
    if all(x >= 0 for x in prods) and any(x > 0 for x in prods):
        f0 = [-x for x in f0]; prods = [-x for x in prods]
    out['letters_nonpositive'] = all(x <= 0 for x in prods)
    res = []
    for j, rho in enumerate(letters):
        if orbits[letter_orbit[j]] is not None:
            continue
        h0 = -prods[j]
        grho = [int(x) for x in Gi.dot(np.array(rho, dtype=object))]
        v = np.array(rho, dtype=object)
        w = [0]
        for m in range(1, NT + 1):
            v = sig.dot(v)
            w.append(-int(sum(grho[i] * v[i] for i in range(r))))
        mu = radius(D['Rl'][j].dot(sig))
        budget = sum(w[m] * mu ** (-m) for m in range(1, NT + 1))
        Gw = np.array([[2.0 if a == b else -float(w[abs(a - b)]) for b in range(MW)] for a in range(MW)])
        Bz = np.zeros((MW, MW - 1))
        for a in range(MW - 1):
            Bz[a, a] = 1; Bz[a + 1, a] = -1
        ev = np.linalg.eigvalsh(Bz.T @ Gw @ Bz)
        a1 = next(m for m in range(1, NT + 1) if w[m] > 0)
        res.append(dict(letter=j, h0=h0, w_nonneg=min(w) >= 0, w_max=max(w), w_max_first500=max(w[:501]), a1=a1, w_a1=w[a1], mu=mu,
                        budget=budget, positivity_min_eig=float(ev.min()),
                        ok=bool(h0 > 0 and min(w) >= 0 and abs(budget - 1) < 1e-9 and mu > T0 and mu <= tau * (1 + 1e-11)
                                and ev.min() > -1e-8 and max(w) > max(w[:501]))))
    out['letters'] = res
    out['ok'] = bool(out['rank_one'] and out['isotropic'] and out['sigma_fixes_f0'] and out['letters_nonpositive']
                     and res and all(x['ok'] for x in res))
    return out


def shape_of(u, d):
    D1 = sum(u)
    if D1 == 0:
        return '0'
    if D1 == 1:
        return '1'
    if d % 2 == 0 and u[d // 2] == 2:
        return '2d'
    s = next(n for n in range(1, d) if u[n] == 1)
    return ('2c', s)


def wl_key(m, node_col, edges):
    """Colour refinement key of a labelled graph: node colours, edges[(i, j)] = label seen from i"""
    col = list(node_col)
    for _ in range(m + 2):
        sig_ = [(col[i], tuple(sorted((edges[(i, j)], col[j]) for j in range(m) if (i, j) in edges))) for i in range(m)]
        uniq = sorted(set(sig_))
        col = [uniq.index(s) for s in sig_]
    final = [(node_col[i], tuple(sorted((edges[(i, j)], col[j]) for j in range(m) if (i, j) in edges))) for i in range(m)]
    return tuple(sorted(final))


def finite_checks(D, orbits, letter_orbit, rng, stats, diagrams, two_configs):
    r = D['r']; ip = D['ip']; tau = D['tau']; sig = D['sig']; k = D['k']
    Gi = D['L']['G']
    K = len(orbits)
    roots = [a for o in orbits for a in o]
    pos = []; s = 0
    for o in orbits:
        pos.append(list(range(s, s + len(o)))); s += len(o)
    n = len(roots)
    Rm = np.array(roots, dtype=object).reshape(n, r)
    GG = Rm.dot(Gi).dot(Rm.T)
    Gf = np.array([[float(GG[a, b]) for b in range(n)] for a in range(n)])
    diag_ok = all(int(GG[a, a]) == 2 for a in range(n))
    off = Gf - np.diag(np.diag(Gf))
    stats['products_le0'] += bool(diag_ok and off.max() <= 0)
    sizes = [len(o) for o in orbits]
    E = [[int(round(Gf[np.ix_(pos[i], pos[j])].sum())) for j in range(K)] for i in range(K)]
    D1 = [int(round(-(Gf[pos[i][0], pos[i]].sum() - 2))) for i in range(K)]
    B = [[int(round(-Gf[pos[i][0], pos[j]].sum())) if i != j else 0 for j in range(K)] for i in range(K)]
    assert all(E[i][i] == sizes[i] * (2 - D1[i]) for i in range(K))
    assert all(E[i][j] == -sizes[i] * B[i][j] for i in range(K) for j in range(K) if i != j)
    stats['E_not_psd'] += (not is_psd(E))

    # criterion (a) on subsets of orbits
    subsets = []
    if K <= 6:
        for size in range(1, K + 1):
            subsets += list(itertools.combinations(range(K), size))
    else:
        subsets += [(i,) for i in range(K)]
        allpairs = list(itertools.combinations(range(K), 2))
        subsets += rng.sample(allpairs, min(40, len(allpairs)))
        for _ in range(40):
            size = rng.randint(3, K)
            subsets.append(tuple(sorted(rng.sample(range(K), size))))
    for Iset in subsets:
        idx = [a for i in Iset for a in pos[i]]
        ev = np.linalg.eigvalsh(Gf[np.ix_(idx, idx)])
        neg = bool(ev.min() < -1e-8 * max(1.0, abs(ev).max()))
        fold = not is_psd([[E[a][b] for b in Iset] for a in Iset])
        stats['criterion_tests'] += 1
        stats['criterion_fail'] += (neg != fold)

    # minimal parts
    minimal = []
    for size in range(1, K + 1):
        for Iset in itertools.combinations(range(K), size):
            if any(set(J) <= set(Iset) for J in minimal):
                continue
            if not is_psd([[E[a][b] for b in Iset] for a in Iset]):
                minimal.append(Iset)
    Lin = [[j for j in range(k) if letter_orbit[j] == i] for i in range(K)]
    parts = []
    for Iset in minimal:
        m = len(Iset)
        idx = [a for i in Iset for a in pos[i]]
        sub = Gf[np.ix_(idx, idx)]
        A = -(sub - np.diag(np.diag(sub)))
        nn = len(idx)
        seen = {0}; stack = [0]
        while stack:
            a = stack.pop()
            for b in range(nn):
                if A[a, b] != 0 and b not in seen:
                    seen.add(b); stack.append(b)
        connected = (len(seen) == nn)
        alpha = float(np.linalg.eigvalsh(A).max())
        minprod = int(round(-A.max()))
        dp = 1
        for i in Iset:
            dp = dp * sizes[i] // math.gcd(dp, sizes[i])
        root_half = (alpha + math.sqrt(max(alpha * alpha - 4, 0.0))) / 2
        beta = root_half ** 2
        td = tau ** dp
        if minprod <= -3:
            bound_ok = td >= BIG * (1 - 1e-12); stats['parts_with_product_le_minus3'] += 1
            bound_ok = bound_ok and td >= beta * (1 - 1e-9)        # remark: beta bound also holds
        else:
            bound_ok = td >= beta * (1 - 1e-9)
        equal = abs(td - beta) <= 1e-8 * beta
        three = td >= (GOLD if dp >= 3 else THETA0 if dp == 2 else LEH) - 1e-9
        Qm = np.array([[float(B[i][j]) if i != j else float(D1[i]) for j in Iset] for i in Iset])
        alphaQ = float(max(np.linalg.eigvals(Qm).real))
        stats['parts'] += 1
        stats['parts_connected'] += connected
        stats['parts_alpha_gt2'] += (alpha > 2 + 1e-9)
        stats['parts_beta_bound_ok'] += bool(bound_ok)
        stats['parts_beta_equal'] += bool(equal)
        stats['parts_three_bounds_ok'] += bool(three)
        stats['parts_alpha_fold_ok'] += (abs(alpha - alphaQ) < 1e-8)
        # Lemma (characters): E^zeta positive semidefinite for every root of unity zeta != 1 of order dividing d'
        loc = {}; off_ = 0
        for i in Iset:
            loc[i] = off_; off_ += sizes[i]
        char_ok = True
        for kk in range(1, dp):
            Iz = [i for i in Iset if (kk * sizes[i]) % dp == 0]
            if not Iz:
                continue
            Y = np.zeros((nn, len(Iz)), dtype=complex)
            for c_, i in enumerate(Iz):
                Y[loc[i]:loc[i] + sizes[i], c_] = np.exp(-2j * np.pi * kk * np.arange(sizes[i]) / dp)
            Ez = Y.conj().T @ sub @ Y
            evz = np.linalg.eigvalsh((Ez + Ez.conj().T) / 2)
            stats['character_tests'] += 1
            if evz.min() < -1e-7 * max(1.0, abs(evz).max()):
                char_ok = False
        stats['parts_characters_ok'] += char_ok
        kind = 1 if m == 1 else 2 if m == 2 else 3
        stats['kind%d' % kind] += 1
        part = dict(orbits=list(Iset), kind=kind, twist=dp, sizes=[sizes[i] for i in Iset], D1=[D1[i] for i in Iset],
                    alpha=alpha, beta=beta, tau_pow=td, minprod=minprod, connected=bool(connected), equal=bool(equal))
        if kind == 1:
            stats['kind1_D1_ge3'] += (D1[Iset[0]] >= 3)
        if kind == 2:
            i1, i2 = Iset
            X = B[i1][i2] * B[i2][i1]
            d1_, d2_ = D1[i1], D1[i2]
            ok = (d1_ <= 2 and d2_ <= 2 and X > (2 - d1_) * (2 - d2_)
                  and abs(alpha - ((d1_ + d2_) / 2 + math.sqrt((d1_ - d2_) ** 2 / 4 + X))) < 1e-8 and alpha >= math.sqrt(5) - 1e-9)
            stats['kind2_lemma_ok'] += bool(ok)
            # the two-orbit equation for the sub-word s_a s_b sigma, a before b in the word
            ja, jb = Lin[i1][0], Lin[i2][0]
            ia, ib = i1, i2
            if ja > jb:
                ja, jb = jb, ja; ia, ib = ib, ia
            oa, ob = orbits[ia], orbits[ib]
            da, db = len(oa), len(ob); e = math.gcd(da, db)
            ua = [0] + [-ip(oa[0], oa[t]) for t in range(1, da)]
            ub = [0] + [-ip(ob[0], ob[t]) for t in range(1, db)]
            v = [-ip(oa[0], ob[t % db]) for t in range(e)]
            vper = all(-ip(oa[0], ob[t % db]) == v[t % e] for t in range(db)) and all(-ip(oa[t % da], ob[0]) == v[(-t) % e] for t in range(da))
            Pa = [-x for x in ua] + [0]; Pa[0] += 1; Pa[da] += 1
            Pb = [-x for x in ub] + [0]; Pb[0] += 1; Pb[db] += 1
            one_e = [1] + [0] * (e - 1) + [-1]
            lhs = poly_mul(poly_mul(Pa, Pb), poly_mul(one_e, one_e))
            Vrev = [0] + v[::-1]                       # x^e V(1/x)
            rhs = poly_mul(poly_mul(v, Vrev), poly_mul([1] + [0] * (da - 1) + [-1], [1] + [0] * (db - 1) + [-1]))
            ins = roots_inside(poly_sub(lhs, rhs))
            lam_direct = radius(D['Rl'][ja].dot(D['Rl'][jb]).dot(sig))
            if lam_direct > 1 + 1e-9:
                eq_ok = len(ins) == 1 and abs(1 / ins[0].real - lam_direct) < 1e-8 * lam_direct and abs(ins[0].imag) < 1e-9
            else:
                eq_ok = len(ins) == 0
            eq_ok = eq_ok and vper and lam_direct <= tau * (1 + 1e-11)
            stats['kind2_equation_ok'] += bool(eq_ok)
            stats['kind2_subword_equal_tau'] += (abs(lam_direct - tau) < 1e-9 * tau)
            cfg = (da, str(shape_of(ua, da)), db, str(shape_of(ub, db)), tuple(v))
            two_configs[cfg].append((round(lam_direct, 9), round(tau, 9)))
            part.update(X=X, config=[da, str(shape_of(ua, da)), db, str(shape_of(ub, db)), v], lam_two=lam_direct)
        if kind == 3:
            ok = all(D1[i] <= 1 for i in Iset)
            lab = {}; edges = {}
            for a in range(m):
                for b in range(m):
                    if a == b:
                        continue
                    i, j = Iset[a], Iset[b]
                    if E[i][j] != 0:
                        c2 = Fr(E[i][j] ** 2, E[i][i] * E[j][j])
                        ok = ok and c2 in (Fr(1, 4), Fr(1, 2), Fr(3, 4), Fr(1))
                        ok = ok and Fr(B[i][j] * B[j][i]) == c2 * (2 - D1[i]) * (2 - D1[j])
                        L_ = {Fr(1, 4): 3, Fr(1, 2): 4, Fr(3, 4): 6, Fr(1): 0}.get(c2, -1)     # 0 stands for infinity
                        lab[(a, b)] = L_
                        edges[(a, b)] = (L_, Fr(sizes[j], sizes[i]))
                        # sizes against labels
                        ratio = Fr(max(sizes[i], sizes[j]), min(sizes[i], sizes[j]))
                        dd = sorted((D1[i], D1[j]))
                        if L_ == 3:
                            ok = ok and ratio == 1 and dd == [0, 0]
                        elif L_ == 4:
                            ok = ok and ((ratio == 2 and dd == [0, 0]) or (ratio == 1 and dd == [0, 1]))
                        elif L_ == 6:
                            ok = ok and ratio == 3 and dd == [0, 0]
                        elif L_ == 0:
                            ok = ok and m == 3
            Mn = np.array([[E[Iset[a]][Iset[b]] / math.sqrt(E[Iset[a]][Iset[a]] * E[Iset[b]][Iset[b]]) for b in range(m)] for a in range(m)])
            ev = np.linalg.eigvalsh(Mn)
            sig_ok = (ev[0] < -1e-9) and (ev[1] > 1e-9)
            minors_ok = all(is_psd(np.delete(np.delete(Mn, a, 0), a, 1).tolist()) for a in range(m))
            nedges = len(lab) // 2
            tree = (nedges == m - 1)
            n4 = sum(1 for (a, b), L_ in lab.items() if a < b and L_ == 4)
            n6 = sum(1 for (a, b), L_ in lab.items() if a < b and L_ == 6)
            ninf = sum(1 for (a, b), L_ in lab.items() if a < b and L_ == 0)
            links = {}
            for (a, b) in lab:
                if a < b:
                    i, j = Iset[a], Iset[b]
                    eij = math.gcd(sizes[i], sizes[j])
                    vv = [-ip(orbits[i][0], orbits[j][t % sizes[j]]) for t in range(eij)]
                    ok = ok and min(vv) >= 0 and max(vv) <= 2
                    links[(a, b)] = 'single' if sum(vv) == 1 else ('double' if max(vv) == 2 else 'two') if sum(vv) == 2 else 'other'
                    ok = ok and links[(a, b)] != 'other' and (sum(vv) == 1 or (lab[(a, b)] == 0 and sizes[i] == sizes[j] and D1[i] == 0 and D1[j] == 0))
            has_two = any(x == 'two' for x in links.values())
            has_double = any(x == 'double' for x in links.values())
            stats['kind3_with_two_neighbours'] += has_two
            stats['kind3_with_double_bond'] += has_double
            if has_two:
                stats['kind3_two_neighbours_twist_%d' % dp] += 1
            if tree and not has_two:
                ei = [sizes[i] // 2 if D1[i] == 1 else sizes[i] for i in Iset]
                gg = 0
                for x in ei:
                    gg = math.gcd(gg, x)
                stats['kind3_tree_prop_tests'] += 1
                stats['kind3_tree_prop_ok'] += bool(gg == 1 and dp <= (32 if m == 3 else 12))
            if not tree:
                stats['kind3_cycle'] += 1
                stats['kind3_cycle_twist_%d' % dp] += 1
            tree_ok = True
            if tree and ninf == 0:
                ei = [sizes[i] // 2 if D1[i] == 1 else sizes[i] for i in Iset]
                gg = 0
                for x in ei:
                    gg = math.gcd(gg, x)
                tree_ok = (gg == 1) and ((2 ** (n4 + 1) * 3 ** n6) % dp == 0)
                stats['kind3_tree_no_inf'] += 1
                stats['kind3_tree_lemma_ok'] += bool(tree_ok)
            stats['kind3_ok'] += bool(ok and sig_ok and minors_ok)
            key = wl_key(m, [D1[i] for i in Iset], edges)
            dg = diagrams[key]
            dg['count'] += 1
            dg['twists'][dp] += 1
            dg['alphas'].add(round(alpha, 9))
            if 'example' not in dg:
                dg['example'] = dict(m=m, D1=[D1[i] for i in Iset], sizes=[sizes[i] for i in Iset],
                                     edges=sorted((a, b, 'inf' if L_ == 0 else L_) for (a, b), L_ in lab.items() if a < b), tree=tree)
            part.update(labels=sorted((a, b, 'inf' if L_ == 0 else L_) for (a, b), L_ in lab.items() if a < b), tree=bool(tree),
                        diagram=str(hash(key) % 10 ** 8))
        parts.append(part)
    stats['pairs_with_part'] += bool(parts)
    return dict(sizes=sizes, D1=D1, parts=parts, n_roots=n)


def main():
    first = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    last = int(sys.argv[2]) if len(sys.argv) > 2 else 576
    pairs = [(P, m, th) for (P, m, th) in load_pairs() if m == 2]
    rng = random.Random(20261219)
    stats = collections.Counter()
    diagrams = collections.defaultdict(lambda: dict(count=0, twists=collections.Counter(), alphas=set()))
    two_configs = collections.defaultdict(list)
    rows = []; taus = []
    t00 = time.time()
    para_rows = []
    for idx in range(first, min(last, len(pairs))):
        P, m, th = pairs[idx]
        D = word_data(P)
        tau = D['tau']; taus.append(tau)
        allc, N, nu, orbits, letter_orbit = orbits_exact(D)
        finite = all(o is not None for o in orbits)
        stats['pairs'] += 1
        stats['word_identity'] += bool(D['word_ok'])
        stats['sigma_cyclotomic'] += bool(allc)
        stats['finite'] += finite
        stats['sigma_finite_order'] += (not nonzero(nu))
        stats['agrees_with_kinds_check'] += (finite == D['finite'])
        rec = dict(i=idx, tau=tau, k=D['k'], N=N, finite=finite, one_letter_tests=0, one_letter_fail=0, fat=0)
        for j in range(D['k']):
            o = orbits[letter_orbit[j]]
            if o is not None:
                one_letter(D, j, o if tuple(D['letters'][j]) == o[0] else o[o.index(tuple(D['letters'][j])):] + o[:o.index(tuple(D['letters'][j]))], rec)
        stats['one_letter_tests'] += rec['one_letter_tests']; stats['one_letter_fail'] += rec['one_letter_fail']
        stats['fat_letters'] += rec['fat']
        if finite:
            rec.update(finite_checks(D, orbits, letter_orbit, rng, stats, diagrams, two_configs))
        else:
            pr = parabolic(D, nu, orbits, letter_orbit)
            rec['parabolic'] = pr
            stats['parabolic_pairs'] += 1
            stats['parabolic_ok'] += pr['ok']
            para_rows.append((idx, pr))
        rows.append(rec)
        if idx % 25 == 0:
            print('pair %d: k = %d, N = %d, %s, %d s' % (idx, D['k'], N, 'finite' if finite else 'infinite orbit', time.time() - t00), flush=True)
    name = 'words_check' if (first, last) == (0, 576) else 'words_check_%d_%d' % (first, last)
    json.dump(rows, open('out/%s.json' % name, 'w'), default=lambda o: bool(o) if isinstance(o, np.bool_) else int(o) if isinstance(o, np.integer) else float(o) if isinstance(o, np.floating) else str(o))

    print('=== A. all pairs')
    for key in ('pairs', 'word_identity', 'sigma_cyclotomic', 'finite', 'sigma_finite_order', 'agrees_with_kinds_check',
                'one_letter_tests', 'one_letter_fail', 'fat_letters'):
        print('   %-28s %d' % (key, stats[key]))
    print('=== B. pairs with a letter of infinite orbit')
    print('   pairs %d, all tests passed %d' % (stats['parabolic_pairs'], stats['parabolic_ok']))
    if para_rows:
        nil = collections.Counter(pr['nilpotency'] for _, pr in para_rows)
        mus = [x['mu'] for _, pr in para_rows for x in pr['letters']]
        print('   nilpotency index of sigma^N - 1:', dict(nil))
        print('   letters with infinite orbit: %d; smallest mu %.6f; largest |budget - 1| %.2e; smallest eigenvalue on sum zero %.2e'
              % (len(mus), min(mus), max(abs(x['budget'] - 1) for _, pr in para_rows for x in pr['letters']),
                 min(x['positivity_min_eig'] for _, pr in para_rows for x in pr['letters'])))
        print('   h0 values:', dict(collections.Counter(x['h0'] for _, pr in para_rows for x in pr['letters'])))
        print('   first index a1 with w > 0: min %d max %d; w(a1) values %s; largest w up to 3000: min %d max %d'
              % (min(x['a1'] for _, pr in para_rows for x in pr['letters']), max(x['a1'] for _, pr in para_rows for x in pr['letters']),
                 dict(collections.Counter(x['w_a1'] for _, pr in para_rows for x in pr['letters'])),
                 min(x['w_max'] for _, pr in para_rows for x in pr['letters']), max(x['w_max'] for _, pr in para_rows for x in pr['letters'])))
        bad = [(i, pr) for i, pr in para_rows if not pr['ok']]
        for i, pr in bad[:5]:
            print('   FAIL', i, {a: b for a, b in pr.items() if a != 'letters'}, pr['letters'][:2])
    print('=== C. pairs with finite orbits')
    for key in ('products_le0', 'E_not_psd', 'pairs_with_part', 'criterion_tests', 'criterion_fail', 'parts', 'kind1', 'kind2', 'kind3',
                'parts_connected', 'parts_alpha_gt2', 'parts_beta_bound_ok', 'parts_beta_equal', 'parts_three_bounds_ok',
                'parts_alpha_fold_ok', 'parts_with_product_le_minus3', 'kind1_D1_ge3', 'kind2_lemma_ok', 'kind2_equation_ok',
                'kind2_subword_equal_tau', 'kind3_ok', 'kind3_tree_no_inf', 'kind3_tree_lemma_ok'):
        print('   %-30s %d' % (key, stats[key]))
    for key in sorted(stats):
        if key.startswith('kind3_') and key not in ('kind3_ok', 'kind3_tree_no_inf', 'kind3_tree_lemma_ok'):
            print('   %-30s %d' % (key, stats[key]))
    print('   %-30s %d' % ('character_tests', stats['character_tests']))
    print('   %-30s %d' % ('parts_characters_ok', stats['parts_characters_ok']))
    print('   fat letters per pair (finite pairs):', dict(collections.Counter(r_['fat'] for r_ in rows if r_['finite'])),
          ' (pairs with an infinite orbit):', dict(collections.Counter(r_['fat'] for r_ in rows if not r_['finite'])))
    fin_rows = [r_ for r_ in rows if r_['finite']]
    npart = collections.Counter(len(r_['parts']) for r_ in fin_rows)
    print('   minimal parts per pair:', dict(npart))
    print('   kinds by pair:', dict(collections.Counter(tuple(sorted(set(p['kind'] for p in r_['parts']))) for r_ in fin_rows)))
    for kind in (1, 2, 3):
        tw = sorted(collections.Counter(p['twist'] for r_ in fin_rows for p in r_['parts'] if p['kind'] == kind).items())
        print('   kind %d twists: %s' % (kind, tw))
    al = [(p['alpha'], p['kind'], p['twist']) for r_ in fin_rows for p in r_['parts']]
    for kind in (1, 2, 3):
        xs = [a for a in al if a[1] == kind]
        if xs:
            print('   kind %d: smallest alpha %.6f, largest %.6f' % (kind, min(xs)[0], max(xs)[0]))
    print('   kind 2 configurations (d_a, shape_a, d_b, shape_b, v): number of parts, values (lambda of s_a s_b sigma, tau)')
    for cfg, lst in sorted(two_configs.items(), key=lambda t: (t[0][0] * t[0][2], t[0])):
        print('      %s: %d  %s' % (cfg, len(lst), sorted(set(lst))[:4]))
    print('   kind 3 diagrams (colour-refinement classes): %d' % len(diagrams))
    for key, dg in sorted(diagrams.items(), key=lambda t: (t[1]['example']['m'], -t[1]['count'])):
        ex = dg['example']
        print('      m=%d count=%d tree=%s twists=%s alpha=%s D1=%s sizes=%s edges=%s'
              % (ex['m'], dg['count'], ex['tree'], dict(sorted(dg['twists'].items())), sorted(dg['alphas']), ex['D1'], ex['sizes'], ex['edges']))
    print('=== D. two-orbit lists against the 576 numbers')
    try:
        tf = json.load(open('out/two_families.json'))
        vals = sorted(set(round(x['lam'], 6) for x in tf if x['lam'] is not None))
        tl = sorted(set(round(t, 6) for t in taus))
        missing = [v for v in vals if not any(abs(v - t) < 2e-6 for t in tl)]
        print('   distinct values below 1.31 in out/two_families.json: %d; not among the %d numbers tau: %s' % (len(vals), len(tl), missing))
        print('   values:', vals)
    except Exception as ex_:
        print('   not available:', repr(ex_))
    print('seconds: %d' % (time.time() - t00))


if __name__ == '__main__':
    main()
