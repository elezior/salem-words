"""Two families of mirrors (kind 2 of PLAN_FINISH_2026-12-18): equation, tests and a first enumeration.

Configuration: orbits O1 = {a_n : n mod d1}, O2 = {b_n : n mod d2} of simple roots, sigma a_n = a_(n+1),
sigma b_n = b_(n+1); <a_m, a_n> = -u1(n-m) (m != n), <b_m, b_n> = -u2(n-m), <a_m, b_n> = -v((n-m) mod e),
e = gcd(d1, d2).  Shapes of a thin orbit of size d:
   '0'  u = 0;      '1'  u(d/2) = 1;      '2d'  u(d/2) = 2;      ('2c', s)  u(s) = u(-s) = 1, 0 < s < d/2.
Twisted element g = s_(a_0) s_(b_j) sigma.  Equation for l = log lambda(g) (notes 5.49 C):
   N1(l) N2(l) sinh^2(e l/2) = V_j(l) sinh(d1 l/2) sinh(d2 l/2),
   V_j(l) = sum over m, n in [0, e) of v(m+j) v(n+j) cosh((m-n) l).
Part 1: the equation against the spectral radius of the matrix, and the character test against the eigenvalues
        of the Gram matrix, on random configurations.
Part 2: enumeration; for every configuration with exactly one negative eigenvalue, the smallest lambda over j.
"""
import itertools, json, math, random, sys, time
import numpy as np

LEH = 1.1762808182599175

def shapes(d):
    out = ['0']
    if d % 2 == 0:
        out += ['1', '2d']
    out += [('2c', s) for s in range(1, (d + 1) // 2) if 2 * s != d]
    return out

def u_of(shape, d):
    u = [0] * d
    if shape == '1': u[d // 2] = 1
    elif shape == '2d': u[d // 2] = 2
    elif shape != '0':
        s = shape[1]; u[s] += 1; u[d - s] += 1
    return u

def D1_of(shape):
    return 0 if shape == '0' else 1 if shape == '1' else 2

def N_of(shape, d, l):
    c = 2 * math.cosh(d * l / 2)
    if shape == '0': return c
    if shape == '1': return c - 1
    if shape == '2d': return c - 2
    s = shape[1]
    return 4 * math.sinh(s * l / 2) * math.sinh((d - s) * l / 2)

def gram(d1, sh1, d2, sh2, v):
    e = math.gcd(d1, d2)
    u1 = u_of(sh1, d1); u2 = u_of(sh2, d2)
    n = d1 + d2
    G = np.zeros((n, n))
    for m in range(d1):
        for k in range(d1):
            G[m, k] = 2 if m == k else -u1[(k - m) % d1]
    for m in range(d2):
        for k in range(d2):
            G[d1 + m, d1 + k] = 2 if m == k else -u2[(k - m) % d2]
    for m in range(d1):
        for k in range(d2):
            G[m, d1 + k] = G[d1 + k, m] = -v[(k - m) % e]
    return G

def direct_radius(d1, sh1, d2, sh2, v, j):
    G = gram(d1, sh1, d2, sh2, v); n = d1 + d2
    def S(i):
        M = np.eye(n); M[i, :] -= G[i, :]; return M
    P = np.zeros((n, n))
    for m in range(d1): P[(m + 1) % d1, m] = 1
    for m in range(d2): P[d1 + (m + 1) % d2, d1 + m] = 1
    g = S(0) @ S(d1 + j % d2) @ P
    return max(abs(np.linalg.eigvals(g)))

def F(d1, sh1, d2, sh2, vj, l):
    e = len(vj)
    V = 0.0
    for m in range(e):
        if vj[m]:
            for n in range(e):
                if vj[n]:
                    V += vj[m] * vj[n] * math.cosh((m - n) * l)
    return N_of(sh1, d1, l) * N_of(sh2, d2, l) * math.sinh(e * l / 2) ** 2 - V * math.sinh(d1 * l / 2) * math.sinh(d2 * l / 2)

def root(d1, sh1, d2, sh2, vj, lmax=4.0, step=2e-3):
    """smallest l > 0 with F = 0 (F < 0 just after 0)"""
    l = step
    prev = F(d1, sh1, d2, sh2, vj, l)
    if prev > 0:
        # the sign near 0 may need a smaller step
        l = 1e-6; prev = F(d1, sh1, d2, sh2, vj, l)
        if prev > 0:
            return None
    while l < lmax:
        l2 = l + step
        cur = F(d1, sh1, d2, sh2, vj, l2)
        if cur >= 0:
            lo, hi = l, l2
            for _ in range(70):
                mid = (lo + hi) / 2
                if F(d1, sh1, d2, sh2, vj, mid) < 0: lo = mid
                else: hi = mid
            return hi
        l = l2; prev = cur
    return None

def lam_min(d1, sh1, d2, sh2, v):
    e = len(v)
    best = None
    for j in range(e):
        vj = [v[(m + j) % e] for m in range(e)]
        r = root(d1, sh1, d2, sh2, vj)
        if r is not None and (best is None or r < best[0]):
            best = (r, j)
    return (math.exp(best[0]), best[1]) if best else (None, None)

def Nvec(shape, d, L):
    c = 2 * np.cosh(d * L / 2)
    if shape == '0': return c
    if shape == '1': return c - 1
    if shape == '2d': return c - 2
    s = shape[1]
    return 4 * np.sinh(s * L / 2) * np.sinh((d - s) * L / 2)

GRID = np.arange(1, 181) * 1.5e-3            # l from 0.0015 to 0.27 (lambda up to 1.31)

def lam_min_fast(d1, sh1, d2, sh2, v):
    """smallest lambda(s_a s_(b_j) sigma) over j, if it is below exp(0.27); else (None, None).  Vectorised."""
    e = len(v)
    V = np.array([[v[(m + j) % e] for m in range(e)] for j in range(e)], dtype=float)       # row j = v shifted by j
    M = np.arange(e)[:, None] * GRID[None, :]                                                # m * l
    A = V @ np.exp(M); B = V @ np.exp(-M)                                                    # e x len(GRID)
    left = Nvec(sh1, d1, GRID) * Nvec(sh2, d2, GRID) * np.sinh(e * GRID / 2) ** 2
    right = A * B * (np.sinh(d1 * GRID / 2) * np.sinh(d2 * GRID / 2))[None, :]
    Fv = left[None, :] - right
    best = None
    for j in range(e):
        pos = np.nonzero(Fv[j] >= 0)[0]
        if len(pos) == 0: continue
        i = pos[0]
        lo = GRID[i - 1] if i > 0 else 1e-9
        hi = GRID[i]
        vj = [v[(m + j) % e] for m in range(e)]
        if F(d1, sh1, d2, sh2, vj, lo) > 0:
            lo = 1e-9
            if F(d1, sh1, d2, sh2, vj, lo) > 0: continue
        for _ in range(60):
            mid = (lo + hi) / 2
            if F(d1, sh1, d2, sh2, vj, mid) < 0: lo = mid
            else: hi = mid
        if best is None or hi < best[0]: best = (hi, j)
    return (math.exp(best[0]), best[1]) if best else (None, None)

def thresholds(d1, sh1, d2, sh2):
    """thr[j] = (e^2/(d1 d2)) (2 - u1^(j)) (2 - u2^(j)) for the characters chi_j, chi^e = 1, j = 0 .. e-1"""
    e = math.gcd(d1, d2)
    u1 = u_of(sh1, d1); u2 = u_of(sh2, d2)
    thr = []
    for j in range(e):
        a = sum(u1[t] * math.cos(2 * math.pi * j * t / e) for t in range(d1))
        b = sum(u2[t] * math.cos(2 * math.pi * j * t / e) for t in range(d2))
        thr.append((e * e / (d1 * d2)) * (2 - a) * (2 - b))
    return thr

def lorentz_char(d1, sh1, d2, sh2, v):
    e = len(v)
    thr = thresholds(d1, sh1, d2, sh2)
    vh = np.fft.fft(np.array(v, dtype=float))
    if not (abs(vh[0]) ** 2 > thr[0] + 1e-9):
        return False
    return all(abs(vh[j]) ** 2 <= thr[j] + 1e-9 for j in range(1, e))

def part1():
    print('=== Part 1: tests on random configurations')
    random.seed(20261218)
    nt = bad_eq = bad_ch = nlor = 0
    worst = 0.0
    while nt < 400:
        e = random.randint(2, 7)
        d1 = e * random.choice([1, 1, 1, 2, 3]); d2 = e * random.choice([1, 1, 1, 2, 3])
        if math.gcd(d1, d2) != e: continue
        sh1 = random.choice(shapes(d1)); sh2 = random.choice(shapes(d2))
        v = [random.choice([0, 0, 1, 1, 2]) for _ in range(e)]
        if sum(v) == 0: continue
        nt += 1
        ev = np.linalg.eigvalsh(gram(d1, sh1, d2, sh2, v))
        lor = (int((ev < -1e-9).sum()) == 1)
        if lor != lorentz_char(d1, sh1, d2, sh2, v):
            bad_ch += 1
            if bad_ch <= 5: print('   character test differs:', d1, sh1, d2, sh2, v, [round(x, 4) for x in ev[:3]])
        j = random.randrange(e)
        rad = direct_radius(d1, sh1, d2, sh2, v, j)
        vj = [v[(m + j) % e] for m in range(e)]
        r = root(d1, sh1, d2, sh2, vj)
        if rad > 1.0005:
            lam = math.exp(r) if r else None
            if lam is None or abs(lam - rad) > 1e-6 * rad:
                bad_eq += 1
                if bad_eq <= 5: print('   equation differs:', d1, sh1, d2, sh2, v, j, rad, lam)
            else:
                worst = max(worst, abs(lam - rad) / rad)
        nlor += lor
    print('configurations: %d (with one negative eigenvalue: %d); character test differs: %d; equation differs: %d; largest relative error %.1e' % (nt, nlor, bad_ch, bad_eq, worst))

def patterns(e, maxw, limit_sum=None):
    """all v in {0..maxw}^e with sum >= 1, one per rotation class"""
    seen = set()
    for v in itertools.product(range(maxw + 1), repeat=e):
        if sum(v) == 0: continue
        if limit_sum is not None and sum(v) > limit_sum: continue
        key = min(v[i:] + v[:i] for i in range(e))
        if key in seen: continue
        seen.add(key)
        yield key

def part2(emax01, emax2, dmax):
    print('=== Part 2: enumeration (weights 0/1 for e <= %d, weights 0/1/2 for e <= %d, twist <= %d)' % (emax01, emax2, dmax))
    t0 = time.time()
    res = {}
    found = []
    for e in range(1, emax01 + 1):
        maxw = 2 if e <= emax2 else 1
        pats = list(patterns(e, maxw))
        P = np.array(pats, dtype=float)
        VH = np.abs(np.fft.fft(P, axis=1)) ** 2
        for p in range(1, dmax // e + 1):
            for q in range(p, dmax // e + 1):
                if math.gcd(p, q) != 1 or e * p * q > dmax: continue
                d1, d2 = e * p, e * q
                for sh1 in shapes(d1):
                    for sh2 in shapes(d2):
                        if d1 == d2 and str(sh1) > str(sh2): pass
                        thr = np.array(thresholds(d1, sh1, d2, sh2))
                        ok = (VH[:, 0] > thr[0] + 1e-9)
                        if e > 1:
                            ok &= np.all(VH[:, 1:] <= thr[None, 1:] + 1e-9, axis=1)
                        for idx in np.nonzero(ok)[0]:
                            v = list(pats[idx])
                            lam, j = lam_min_fast(d1, sh1, d2, sh2, v)
                            twist = e * p * q
                            found.append((lam, twist, d1, sh1, d2, sh2, v, j))
        print('   e = %2d done: configurations so far %d (%d s)' % (e, len(found), time.time() - t0), flush=True)
    found.sort(key=lambda t: (t[0] if t[0] else 99))
    print('configurations with exactly one negative eigenvalue:', len(found), ' of which lambda < 1.31:', sum(1 for f in found if f[0] is not None))
    by = {}
    for (lam, tw, d1, sh1, d2, sh2, v, j) in found:
        if lam is None: continue
        if tw not in by or lam < by[tw][0]: by[tw] = (lam, d1, sh1, d2, sh2, v, j)
    cnt = {}
    for f in found: cnt[f[1]] = cnt.get(f[1], 0) + 1
    print('twist: number of configurations, smallest lambda and one configuration (d1, shape, d2, shape, v, j)')
    for tw in sorted(cnt):
        b = by.get(tw)
        print('   %3d: %6d   %s' % (tw, cnt[tw], ('%.6f  %s' % (b[0], b[1:])) if b else '-'))
    below = [f for f in found if f[0] is not None and f[0] < LEH - 1e-7]
    print('smallest lambda: %s ; configurations below Lehmer\'s number: %d ; largest twist with lambda < 1.31: %s' % (found[0][0], len(below), max([f[1] for f in found if f[0] is not None] or [None])))
    for f in below[:20]: print('   BELOW:', f)
    near = [f for f in found if f[0] is not None and f[0] < LEH + 1e-6]
    print('configurations giving Lehmer\'s number (within 1e-6): %d' % len(near))
    for f in near[:12]: print('   ', f[1:])
    json.dump([dict(lam=f[0], twist=f[1], d1=f[2], sh1=str(f[3]), d2=f[4], sh2=str(f[5]), v=f[6], j=f[7]) for f in found[:5000]],
              open('out/two_families.json', 'w'))

if __name__ == '__main__':
    part1()
    emax01 = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    emax2 = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    dmax = int(sys.argv[3]) if len(sys.argv) > 3 else 36
    part2(emax01, emax2, dmax)