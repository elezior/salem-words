"""Salem's construction with a fixed exponent m: the tree of Boyd (Math. Comp. 32 (1978), Section 5),
in exact rational arithmetic, with exact identification of every terminal node.

Notation.  P a Pisot polynomial of degree k (root theta), Q(z) = z^k P(1/z), eps = sgn P(0),
f = eps P/Q = u_0 + u_1 z + ...  (integers, u_0 >= 1).  For m >= 1 the polynomial
        S_m(z) = z^m P(z) + eps Q(z)
has at most one root outside the closed unit disc; if it has one it is a real number theta_m in (1, theta)
(a Salem number, or a reciprocal quadratic unit), otherwise we put theta_m = 1.

Tree.  Nodes are the prefixes (u_0, .., u_(n-1)).  D_n = -z^n + .., E_n(z) = -z^n D_n(1/z) with
D_n/E_n = u_0 + .. + u_(n-1) z^(n-1) + w_n z^n + ..;  D*_n = z^n + .., E*_n(z) = z^n D*_n(1/z) with
D*_n/E*_n = u_0 + .. + u_(n-1) z^(n-1) + w*_n z^n + ...  Dufresnoy-Pisot: w_n <= u_n <= w*_n, with equality
exactly for f = D_n/E_n, resp. f = D*_n/E*_n (terminal nodes).  Recurrences
    D_(n+1) = (1+z) D_n - c_n z D_(n-1),      c_n = (u_n - w_n)/(u_(n-1) - w_(n-1)),
    D*_(n+1) = (1+z) D*_n - c*_n z D*_(n-1),  c*_n = (w*_n - u_n)/(w*_(n-1) - u_(n-1)).
Boyd's Lemma 3: the root tau_(n,m) > 1 of B_n = z^m D_n + E_n (tau = 1 if there is none) and the root
tau*_(n,m) > 1 of B*_n = z^m D*_n + E*_n satisfy tau_(n,m) <= theta_m <= tau*_(n,m).  Hence
    theta_m <= beta  forces  B_(n+1)(beta) <= 0     (upper test; B_(n+1)(beta) is increasing in u_n),
    theta_m >= alpha forces  B*_(n+1)(alpha) <= 0   (lower test, optional here).

With alpha = None only the upper test is used: the tree then contains every f with theta_m(f) <= beta,
in particular all those with theta_m = 1, and it may be infinite; maxdepth leaves "open" nodes.
"""
import json
import math
import sys
import time
from fractions import Fraction

from flint import fmpz_poly, arb, ctx

F0, F1 = Fraction(0), Fraction(1)


def peval(p, x):
    v = F0
    for c in reversed(p):
        v = v * x + c
    return v


def step(Dn, Dm, c):
    """(1+z) Dn - c z Dm   (ascending coefficient lists)."""
    out = [F0] * (len(Dn) + 1)
    for i, a in enumerate(Dn):
        out[i] += a
        out[i + 1] += a
    for i, a in enumerate(Dm):
        out[i + 1] -= c * a
    return out


def solve_monic(u, sign):
    """Direct linear solve.  sign = +1: D*_n = z^n + ..;  sign = -1: D_n = -z^n + ..  (n = len(u)).
    Condition: D(z) - (u_0 + .. + u_(n-1) z^(n-1)) E(z) = O(z^n), E(z) = sign z^n D(1/z).
    Returns ascending coefficients, or None if the system is singular."""
    n = len(u)
    # unknowns d_0..d_(n-1); d_n = sign.  E coefficients: e_j = sign * d_(n-j), e_0 = sign*d_n = 1.
    # coefficient of z^k (k < n):  d_k - sum_{j<=k} u_(k-j) e_j = 0
    M = [[F0] * (n + 1) for _ in range(n)]
    for k in range(n):
        M[k][k] += 1
        rhs = Fraction(u[k])                      # j = 0 term: u_k * e_0 = u_k
        for j in range(1, k + 1):
            M[k][n - j] -= sign * u[k - j]        # e_j = sign * d_(n-j), n-j in 0..n-1
        M[k][n] = rhs
    for col in range(n):
        piv = next((r for r in range(col, n) if M[r][col] != 0), None)
        if piv is None:
            return None
        M[col], M[piv] = M[piv], M[col]
        inv = 1 / M[col][col]
        M[col] = [x * inv for x in M[col]]
        for r in range(n):
            if r != col and M[r][col] != 0:
                fct = M[r][col]
                M[r] = [a - fct * b for a, b in zip(M[r], M[col])]
    return [M[j][n] for j in range(n)] + [Fraction(sign)]


def w_low(D, u):
    """w_n for D = D_n (ascending), n = len(u)."""
    return -1 + sum(D[i] * u[i] for i in range(len(u)))


def w_high(Ds, u):
    return 1 - sum(Ds[i] * u[i] for i in range(len(u)))


def B_plain(D, m, x):
    E = [-c for c in reversed(D)]
    return x ** m * peval(D, x) + peval(E, x)


def B_star(Ds, m, x):
    E = list(reversed(Ds))
    return x ** m * peval(Ds, x) + peval(E, x)


# ---------------------------------------------------------------------------------------------------------
# exact identification of terminal nodes
# ---------------------------------------------------------------------------------------------------------

def _outside_inside(p):
    """p: fmpz_poly, irreducible, not cyclotomic.  Returns (#roots certainly outside the unit circle,
    #certainly inside, #undecided) with certified enclosures."""
    old = ctx.prec
    try:
        for prec in (128, 256, 512, 1024, 4096):
            ctx.prec = prec
            out = ins = und = 0
            for r, mult in p.complex_roots():
                a = abs(r)
                if a > 1:
                    out += mult
                elif a < 1:
                    ins += mult
                else:
                    und += mult
            if und == 0:
                return out, ins, 0
        return out, ins, und
    finally:
        ctx.prec = old


def split_cyclotomic(p):
    """p: fmpz_poly (nonzero).  Returns (list of non-cyclotomic irreducible factors with multiplicity,
    list of (n, mult) cyclotomic indices, power of z, content)."""
    content, facs = p.factor()
    non, cyc, zpow = [], [], 0
    for q, e in facs:
        if q.degree() == 1 and q[0] == 0:
            zpow += e
            continue
        n = q.is_cyclotomic()
        if n:
            cyc.append((int(n), e))
        else:
            non.append((q, e))
    return non, cyc, zpow, content


def real_root_gt1(p, digits=30):
    """p: fmpz_poly with exactly one real root > 1 (simple).  Returns that root as a decimal string, found by
    exact rational bisection on sign changes."""
    def val(x):
        v = F0
        for i in range(p.degree(), -1, -1):
            v = v * x + int(p[i])
        return v
    lo, hi = F1, Fraction(2)
    slo = val(lo)
    assert slo != 0
    while val(hi) * slo > 0:
        hi *= 2
    for _ in range(int(digits * 3.33) + 8):
        mid = (lo + hi) / 2
        vm = val(mid)
        if vm == 0:
            lo = hi = mid
            break
        if vm * slo > 0:
            lo = mid
        else:
            hi = mid
    x = (lo + hi) / 2
    q = 10 ** digits
    return '%d.%0*d' % (x.numerator * q // x.denominator // q, digits, (x.numerator * q // x.denominator) % q)


def pisot_part(poly_asc):
    """poly_asc: ascending Fractions (a terminal D_n or D*_n).  If it is +-(an integer polynomial) whose
    non-cyclotomic part is one irreducible polynomial with exactly one root outside the unit circle and the
    others inside, return (P0 as fmpz_poly monic, cyclotomic list); else None."""
    if any(c.denominator != 1 for c in poly_asc):
        return None
    co = [int(c) for c in poly_asc]
    if co[-1] < 0:
        co = [-c for c in co]
    p = fmpz_poly(co)
    non, cyc, zpow, content = split_cyclotomic(p)
    if zpow or abs(int(content)) != 1 or len(non) != 1 or non[0][1] != 1:
        return ('bad', non, cyc, zpow)
    P0 = non[0][0]
    if P0[P0.degree()] < 0:
        P0 = -P0
    out, ins, und = _outside_inside(P0)
    if und or out != 1 or ins != P0.degree() - 1:
        return ('bad', non, cyc, zpow)
    return (P0, cyc)


def salem_of(P0, m, eps=None):
    """P0: monic Pisot polynomial (fmpz_poly).  S = z^m P0 + eps P0*, eps = sgn P0(0) by default.
    Returns dict: 'salem' = minimal polynomial (ascending ints) of theta_m or None if theta_m = 1,
    'cyc' = cyclotomic indices of S, 'mult1' = multiplicity of the root 1."""
    k = P0.degree()
    co = [int(P0[i]) for i in range(k + 1)]
    if eps is None:
        eps = 1 if co[0] > 0 else -1
    S = [0] * (k + m + 1)
    for i, c in enumerate(co):
        S[i + m] += c                      # z^m P0
    for i, c in enumerate(reversed(co)):   # P0*(z) = z^k P0(1/z): coefficient of z^i is co[k-i]
        S[i] += eps * c
    Sp = fmpz_poly(S)
    non, cyc, zpow, content = split_cyclotomic(Sp)
    mult1 = sum(e for n, e in cyc if n == 1)
    if not non:
        return {'salem': None, 'cyc': cyc, 'mult1': mult1, 'eps': eps}
    assert len(non) == 1 and non[0][1] == 1, 'unexpected factorisation of S'
    T = non[0][0]
    if T[T.degree()] < 0:
        T = -T
    return {'salem': [int(T[i]) for i in range(T.degree() + 1)], 'cyc': cyc, 'mult1': mult1, 'eps': eps,
            'T': T}


def poly_sign_at(co_asc, x):
    v = F0
    for c in reversed(co_asc):
        v = v * x + c
    return (v > 0) - (v < 0)


# ---------------------------------------------------------------------------------------------------------
# the tree
# ---------------------------------------------------------------------------------------------------------

def search(m, beta, alpha=None, maxdepth=400, max_nodes=None, log=None, start=None, stop_prefix=None,
           check_width=False):
    """Depth-first search.  Returns (terminals, stats, open_nodes).
    terminals: list of (prefix tuple, kind 'low'|'high', polynomial ascending Fractions).
    log: optional list receiving one record per decision (the certificate).
    start: optional prefix (list of ints) from which to start (the node must be reachable).
    stop_prefix: optional tuple; the node with exactly this prefix is recorded as open and not expanded.
    check_width: assert at every node the Dufresnoy-Pisot width formula
        w*_(n+1) - w_(n+1) = 4 (u_n - w_n)(w*_n - u_n)/(w*_n - w_n)   (Boyd 1978, formula (8))."""
    beta = Fraction(beta)
    stop_prefix = tuple(stop_prefix) if stop_prefix is not None else None
    if alpha is not None:
        alpha = Fraction(alpha)
        assert 1 < alpha <= beta
    assert beta > 1 and m >= 1
    terminals = []
    stats = {'nodes': 0, 'height': 0, 'by_depth': {}, 'open': 0, 'cut_beta': 0, 'cut_alpha': 0}
    open_nodes = []
    stack = []
    if start is None:
        if m >= 2:
            u0max = int(math.floor((beta ** (m + 1) - 1) / (beta ** m - beta)))     # B_1(beta) <= 0
        else:
            raise ValueError('m = 1: give a start prefix (u_0 must be fixed)')
        for u0 in range(u0max, 0, -1):
            stack.append(_root(u0))
    else:
        stack.append(_node_from_prefix(list(start)))
    while stack:
        u, Dm, Dn, wm, wn, Dsm, Dsn, wsm, wsn = stack.pop()
        n = len(u)
        stats['nodes'] += 1
        stats['by_depth'][n] = stats['by_depth'].get(n, 0) + 1
        if n > stats['height']:
            stats['height'] = n
            stats['deepest'] = list(u)
        if max_nodes is not None and stats['nodes'] > max_nodes:
            stats['aborted'] = True
            break
        lo = math.ceil(wn)
        star_bound = (wsn is not None and n >= 2)
        hi = math.floor(wsn) if star_bound else None
        if n == 1 and u[0] == 1:
            lo = max(lo, 1)                         # u_1 = 0 gives f = 1
        Bm_beta = B_plain(Dm, m, beta)              # B_(n-1)(beta)
        Bn_beta = B_plain(Dn, m, beta)              # B_n(beta)
        un = lo
        while hi is None or un <= hi:
            if un == wn:
                terminals.append((tuple(u) + (un,), 'low', Dn))
                if log is not None:
                    log.append((tuple(u), un, 'terminal-low'))
                un += 1
                continue
            c = (un - wn) / (u[-1] - wm)
            Bnext_beta = (1 + beta) * Bn_beta - c * beta * Bm_beta
            if Bnext_beta > 0:
                stats['cut_beta'] += 1
                if log is not None:
                    log.append((tuple(u), un, 'cut-beta'))
                break                                # theta_m > beta for this and all larger u_n
            if star_bound and un == wsn:
                terminals.append((tuple(u) + (un,), 'high', Dsn))
                if log is not None:
                    log.append((tuple(u), un, 'terminal-high'))
                un += 1
                continue
            unew = u + [un]
            Dsnext = None
            if Dsn is not None and Dsm is not None and wsm is not None and wsm != u[-1]:
                cs = (wsn - un) / (wsm - u[-1])
                Dsnext = step(Dsn, Dsm, cs)
            elif n + 1 >= 3 or (n + 1 == 2 and u[0] >= 2):
                Dsnext = solve_monic(unew, 1)
            if alpha is not None and Dsnext is not None and B_star(Dsnext, m, alpha) > 0:
                stats['cut_alpha'] += 1
                if log is not None:
                    log.append((tuple(u), un, 'cut-alpha'))
                un += 1
                continue                             # theta_m < alpha on this subtree
            Dnext = step(Dn, Dm, c)
            wnext = w_low(Dnext, unew)
            wsnext = w_high(Dsnext, unew) if Dsnext is not None else None
            if check_width and wsnext is not None and star_bound:
                assert wsnext - wnext == 4 * (un - wn) * (wsn - un) / (wsn - wn), ('width formula', unew)
                stats['width_checks'] = stats.get('width_checks', 0) + 1
            if n + 1 > maxdepth or (stop_prefix is not None and tuple(unew) == stop_prefix):
                stats['open'] += 1
                open_nodes.append((tuple(unew), wnext, wsnext))
                if log is not None:
                    log.append((tuple(u), un, 'open'))
            else:
                if log is not None:
                    log.append((tuple(u), un, 'node'))
                stack.append((unew, Dn, Dnext, wn, wnext, Dsn, Dsnext, wsn, wsnext))
            un += 1
        if hi is not None and log is not None:
            log.append((tuple(u), hi + 1, 'above-w*'))
    return terminals, stats, open_nodes


def _root(u0):
    D0, D1 = [-F1], [Fraction(u0), -F1]
    w0, w1 = -F1, Fraction(u0 * u0 - 1)
    if u0 >= 2:
        Ds0, Ds1, ws0, ws1 = [F1], [Fraction(u0), F1], F1, Fraction(1 - u0 * u0)
    else:
        Ds0 = Ds1 = ws0 = ws1 = None
    return ([u0], D0, D1, w0, w1, Ds0, Ds1, ws0, ws1)


def _node_from_prefix(u):
    """State of the node u = (u_0..u_(n-1)), n >= 2, by direct linear solves."""
    n = len(u)
    assert n >= 2
    Dn = solve_monic(u, -1)
    Dm = solve_monic(u[:-1], -1)
    wn = w_low(Dn, u)
    wm = w_low(Dm, u[:-1])
    Dsn = solve_monic(u, 1) if (n >= 3 or u[0] >= 2) else None
    Dsm = solve_monic(u[:-1], 1) if (n - 1 >= 3 or (n - 1 >= 1 and u[0] >= 2)) else None
    wsn = w_high(Dsn, u) if Dsn is not None else None
    wsm = w_high(Dsm, u[:-1]) if Dsm is not None else None
    return (list(u), Dm, Dn, wm, wn, Dsm, Dsn, wsm, wsn)


def classify(terminals, m, beta):
    """Exact classification of the terminal nodes.  Returns (rows, problems).
    rows: dicts with P0, theta_m = 1 or the Salem polynomial and whether theta_m <= beta."""
    rows, problems, seen = [], [], {}
    beta = Fraction(beta)
    for prefix, kind, D in terminals:
        if any(c.denominator != 1 for c in D):
            continue                                  # not an integer polynomial: f not in C
        pp = pisot_part(D)
        if pp is None:
            continue
        if pp[0] == 'bad':
            problems.append((prefix, kind, [str(c) for c in D], str(pp[1:])))
            continue
        P0, cyc = pp
        key = tuple(int(P0[i]) for i in range(P0.degree() + 1))
        if key in seen:
            seen[key]['prefixes'].append(prefix)
            continue
        info = salem_of(P0, m)
        row = {'P': list(key), 'deg': P0.degree(), 'eps': info['eps'], 'kind': kind, 'prefixes': [prefix],
               'cycP': cyc, 'mult1': info['mult1'], 'cycS': info['cyc'], 'salem': info['salem']}
        if info['salem'] is None:
            row['theta_m'] = '1'
            row['inside'] = False
        else:
            T = info['salem']
            # exactly one root > 1; T(1) < 0 < T(+infinity)
            s1 = poly_sign_at(T, F1)
            row['sign_T(1)'] = s1
            row['inside'] = (s1 < 0 and poly_sign_at(T, beta) >= 0)
            row['theta_m'] = real_root_gt1(info['T'], 25) if s1 < 0 else '?'
        seen[key] = row
        rows.append(row)
    return rows, problems


if __name__ == '__main__':
    m = int(sys.argv[1])
    beta = Fraction(sys.argv[2])
    alpha = None if sys.argv[3] in ('-', 'none') else Fraction(sys.argv[3])
    maxdepth = int(sys.argv[4]) if len(sys.argv) > 4 else 60
    t0 = time.time()
    terminals, stats, open_nodes = search(m, beta, alpha, maxdepth)
    rows, problems = classify(terminals, m, beta)
    dt = time.time() - t0
    inside = sorted((r for r in rows if r['inside']), key=lambda r: r['theta_m'])
    ones = [r for r in rows if r['salem'] is None]
    above = [r for r in rows if r['salem'] is not None and not r['inside']]
    print('m = %d, beta = %s, alpha = %s, maxdepth = %d: %d nodes, height %d, %d terminals, %d open, %.1fs'
          % (m, beta, alpha, maxdepth, stats['nodes'], stats['height'], len(terminals), stats['open'], dt))
    print('  by depth:', [stats['by_depth'].get(k, 0) for k in range(1, stats['height'] + 1)])
    print('  distinct Pisot polynomials at terminals: %d  (theta_m = 1: %d; theta_m in (1, beta]: %d; '
          'theta_m > beta: %d); problems: %d'
          % (len(rows), len(ones), len(inside), len(above), len(problems)))
    vals = sorted(set(r['theta_m'] for r in inside))
    print('  distinct theta_m in (1, beta]: %d' % len(vals))
    for v in vals:
        rs = [r for r in inside if r['theta_m'] == v]
        print('   ', v[:14], 'deg T', len(rs[0]['salem']) - 1, ' from', len(rs), 'P of degrees',
              sorted(r['deg'] for r in rs))
    print('  open nodes:', [(o[0][:12], len(o[0])) for o in open_nodes][:12])
    for p in problems[:5]:
        print('  PROBLEM', p)
    if len(sys.argv) > 5:
        with open(sys.argv[5], 'w') as fh:
            for r in rows:
                r.pop('T', None)
            json.dump({'m': m, 'beta': str(beta), 'alpha': str(alpha), 'maxdepth': maxdepth,
                       'stats': stats, 'rows': rows,
                       'open': [[list(o[0]), str(o[1]), str(o[2])] for o in open_nodes]}, fh)
