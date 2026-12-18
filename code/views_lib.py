"""Tools for the lattice of a pair (P, m) and for "views" at other roots (13 December 2026).

Lattice (notes 5.34): vectors v_n = U^n v_0, <v_i, v_j> = phi(|i - j|), basis v_0..v_(r-1), U = companion matrix
of S (the polynomial S_m with the factors z - 1 removed).  Vectors are integer columns in that basis.

  build(P, m)            -> dict with G, U, r, S, tau, the two null eigenvectors u+ and u- (high precision)
  short_vectors_real     -> all integer vectors of small norm for a real positive definite form (LLL + Fincke-Pohst)
  crossing_roots(L)      -> the roots (norm 2) of the lattice whose mirror meets the axis of U, one period
  view(L, rt)            -> the pair seen from the root rt:  V = s_rt U, f = (U - 1)^(-1) rt, type, psi sequence

A root r meets the axis  <=>  <r, u+> <r, u-> < 0  (axis: x(t) = e^t u+ + e^(-t) u-, <u+, u-> < 0,
U x(t) = x(t + log tau)).  Folding lemma: for such r the spectral radius of s_r U is at most tau.
"""
import math
from decimal import Decimal as Dc, getcontext
from fractions import Fraction as Fr

import numpy as np
from flint import fmpz_mat, fmpq_mat, fmpz_poly

from lattice_view import phi_sequence, S_poly

getcontext().prec = 70


def dec_root(S, x0):
    """Newton iteration in high precision for a root of the integer polynomial S (ascending) near x0."""
    x = Dc(repr(float(x0)))
    for _ in range(80):
        f = Dc(0); df = Dc(0)
        for c in reversed(S):
            df = df * x + f
            f = f * x + Dc(int(c))
        step = f / df
        x = x - step
        if abs(step) < Dc(10) ** (-60):
            break
    return x


def build(P, m=2):
    Sm = fmpz_poly(S_poly(P, m))
    zm1 = fmpz_poly([-1, 1])
    mult1 = 0
    while Sm(1) == 0:
        Sm = Sm // zm1
        mult1 += 1
    if Sm[Sm.degree()] < 0:
        Sm = -Sm
    r = Sm.degree()
    S = [int(Sm[i]) for i in range(r + 1)]
    assert S[r] == 1
    phi = phi_sequence(P, m, 2 * r + 12)
    G = np.array([[phi[abs(i - j)] for j in range(r)] for i in range(r)], dtype=object)
    U = np.zeros((r, r), dtype=object)
    for i in range(r):
        for j in range(r):
            U[i, j] = 0
    for i in range(r - 1):
        U[i + 1, i] = 1
    for i in range(r):
        U[i, r - 1] = -S[i]
    ok_isometry = bool((U.T.dot(G).dot(U) == G).all())
    detG = int(fmpz_mat(r, r, [int(G[i, j]) for i in range(r) for j in range(r)]).det())
    L = dict(P=P, m=m, r=r, S=S, phi=phi, G=G, U=U, mult1=mult1, isometry=ok_isometry, det=detG)
    if not ok_isometry or detG == 0:
        return L
    # Salem root and the two null eigenvectors
    rts = np.roots(S[::-1])
    real = [z.real for z in rts if abs(z.imag) < 1e-9 and z.real > 1 + 1e-9]
    if not real:
        L['tau'] = None
        return L
    tau = dec_root(S, max(real))
    def eigvec(lam):
        q = [Dc(0)] * r
        q[r - 1] = Dc(1)
        for i in range(r - 1, 0, -1):
            q[i - 1] = Dc(S[i]) + lam * q[i]
        return q
    up = eigvec(tau)
    um = eigvec(1 / tau)
    Gd = [[Dc(int(G[i, j])) for j in range(r)] for i in range(r)]
    def ip(a, b):
        return sum(a[i] * sum(Gd[i][j] * b[j] for j in range(r)) for i in range(r))
    if ip(up, um) > 0:
        um = [-c for c in um]
    kappa = -ip(up, um)
    # scale so that kappa = 1/2:  x(t) = e^t u+ + e^-t u- has norm -1
    sc = (Dc(1) / (2 * kappa)).sqrt()
    up = [c * sc for c in up]
    L.update(tau=tau, logtau=float(tau.ln()), up=up, um=um, Gd=Gd,
             null_err=float(max(abs(ip(up, up)), abs(ip(um, um)))), pair_plus_minus=float(ip(up, um)))
    return L


def short_vectors_real(Md, bound, limit=3000000):
    """All integer x != 0, up to sign, with x^T M x <= bound.  Md: positive definite matrix of Decimals."""
    n = len(Md)
    scale = 2 ** 30
    Mi = fmpz_mat(n, n, [int((Md[i][j] * scale).to_integral_value()) for i in range(n) for j in range(n)])
    Mi = fmpz_mat(n, n, [int(Mi[i, j]) if i <= j else int(Mi[j, i]) for i in range(n) for j in range(n)])
    _, T = Mi.lll(transform=True, rep='gram', gram='exact')
    Tl = [[int(T[i, j]) for j in range(n)] for i in range(n)]          # rows: new basis in old coordinates
    TM = [[sum(Tl[i][k] * Md[k][j] for k in range(n)) for j in range(n)] for i in range(n)]
    Mr = [[float(sum(TM[i][k] * Tl[j][k] for k in range(n))) for j in range(n)] for i in range(n)]
    # Cholesky-type decomposition  M = sum_i qd_i (x_i + sum_{j>i} qo_ij x_j)^2
    q = [row[:] for row in Mr]
    for i in range(n):
        for j in range(i + 1, n):
            q[j][i] = q[i][j]
            q[i][j] = q[i][j] / q[i][i]
        for k in range(i + 1, n):
            for l in range(k, n):
                q[k][l] -= q[k][i] * q[i][l]
    qd = [q[i][i] for i in range(n)]
    assert min(qd) > 0, 'form not positive definite'
    qo = [[q[i][j] if j > i else 0.0 for j in range(n)] for i in range(n)]
    out = []
    y = [0] * n
    nodes = [0]

    def rec(i, rem):
        nodes[0] += 1
        if nodes[0] > limit:
            raise RuntimeError('short vector search too large')
        if i < 0:
            if any(y):
                first = next(c for c in reversed(y) if c != 0)
                if first > 0:
                    out.append([sum(Tl[a][b] * y[a] for a in range(n)) for b in range(n)])
            return
        u = 0.0
        row = qo[i]
        for j in range(i + 1, n):
            if y[j]:
                u += row[j] * y[j]
        rad = math.sqrt(max(rem, 0.0) / qd[i]) + 1e-7
        lo = math.ceil(-rad - u)
        hi = math.floor(rad - u)
        for yi in range(lo, hi + 1):
            y[i] = yi
            rec(i - 1, rem - qd[i] * (yi + u) ** 2)
        y[i] = 0

    rec(n - 1, float(bound) + 1e-7)
    return out


def axis_form(L, t0=0.0):
    """Positive definite form M(x) = <x, x> + 2 <x, xhat>^2, xhat = the point of the axis at time t0."""
    r = L['r']; Gd = L['Gd']
    e = Dc(repr(t0)).exp()
    xh = [e * a + b / e for a, b in zip(L['up'], L['um'])]
    c = [sum(Gd[i][j] * xh[j] for j in range(r)) for i in range(r)]
    nrm = sum(xh[i] * c[i] for i in range(r))            # should be -1
    M = [[Gd[i][j] + 2 * c[i] * c[j] / (-nrm) for j in range(r)] for i in range(r)]
    return M


def crossing_roots(L, t0=0.0):
    """Roots whose mirror meets the axis at a time in [t0 - l/2, t0 + l/2), sorted by that time.
    Returns (list of (time, root)), list of roots whose mirror contains the axis)."""
    r = L['r']; G = L['G']; Gd = L['Gd']
    l = L['logtau']
    M = axis_form(L, t0)
    bound = 2 + 4 * math.sinh(l / 2) ** 2 + 1e-6
    cand = short_vectors_real(M, bound)
    gup = [sum(Gd[i][j] * L['up'][j] for j in range(r)) for i in range(r)]
    gum = [sum(Gd[i][j] * L['um'][j] for j in range(r)) for i in range(r)]
    rnd = np.random.RandomState(20261213)
    wv = [Dc(repr(float(v))) for v in rnd.uniform(-1, 1, r)]
    gw = [sum(Gd[i][j] * wv[j] for j in range(r)) for i in range(r)]
    cross = []; inside = []
    for x in cand:
        nrm = sum(int(G[i, j]) * x[i] * x[j] for i in range(r) for j in range(r))
        if nrm != 2:
            continue
        a = sum(gup[i] * x[i] for i in range(r))
        b = sum(gum[i] * x[i] for i in range(r))
        tiny = Dc(10) ** (-40)
        if abs(a) < tiny and abs(b) < tiny:
            inside.append(x)
            continue
        if abs(a) < tiny or abs(b) < tiny or (a > 0) == (b > 0):
            continue
        if a < 0:
            x = [-c for c in x]; a = -a; b = -b
        t = float((-b / a).ln()) / 2
        if t0 - l / 2 <= t < t0 + l / 2:
            # tie-break for mirrors met at the same point: order in which a generic nearby line meets them
            # (first order: t - eps <r, w> / <r, x'(t)>, with x'(t) = e^t u+ - e^-t u-)
            et = math.exp(t)
            speed = float(a) * et - float(b) / et
            rw = sum(float(gw[i]) * x[i] for i in range(r))
            cross.append((t, -rw / speed, x))
    cross.sort(key=lambda p: (p[0], p[1]))
    # group equal times (within 1e-9) and sort inside the groups by the tie-break key
    out = []; i = 0
    while i < len(cross):
        j = i
        while j + 1 < len(cross) and cross[j + 1][0] - cross[i][0] < 1e-9:
            j += 1
        grp = sorted(cross[i:j + 1], key=lambda p: p[1])
        out.extend((p[0], p[2]) for p in grp)
        i = j + 1
    return out, inside


def gallery(L, t0=0.123, eps='1e-9', seed=20261213, want_point=False):
    """Roots separating a generic point y0 near the axis (y0 = x(t0) + eps w) from U y0, in the order in which
    the segment [y0, U y0] meets their mirrors.  This is a minimal gallery from the chamber C_0 of y0 to U C_0,
    also when several mirrors pass through one point of the axis or contain the axis.
    Returns a list of (root with <root, y0> < 0, kind) with kind 'cross' or 'inside' (mirror contains the axis)."""
    r = L['r']; G = L['G']; Gd = L['Gd']; U = L['U']
    l = L['logtau']
    e = Dc(repr(t0)).exp()
    x0 = [e * a + b / e for a, b in zip(L['up'], L['um'])]
    rnd = np.random.RandomState(seed)
    wv = [Dc(repr(float(v))) for v in rnd.uniform(-1, 1, r)]
    y0 = [a + Dc(eps) * b for a, b in zip(x0, wv)]
    y1 = [sum(int(U[i, j]) * y0[j] for j in range(r)) for i in range(r)]
    g0 = [sum(Gd[i][j] * y0[j] for j in range(r)) for i in range(r)]
    g1 = [sum(Gd[i][j] * y1[j] for j in range(r)) for i in range(r)]
    gup = [sum(Gd[i][j] * L['up'][j] for j in range(r)) for i in range(r)]
    gum = [sum(Gd[i][j] * L['um'][j] for j in range(r)) for i in range(r)]
    M = axis_form(L, t0 + l / 2)
    bound = 2 + 4 * math.sinh(l / 2) ** 2 + 1e-3
    cand = short_vectors_real(M, bound)
    out = []
    tiny = Dc(10) ** (-40)
    for x in cand:
        nrm = sum(int(G[i, j]) * x[i] * x[j] for i in range(r) for j in range(r))
        if nrm != 2:
            continue
        p0 = sum(g0[i] * x[i] for i in range(r))
        p1 = sum(g1[i] * x[i] for i in range(r))
        if p0 == 0 or p1 == 0 or (p0 > 0) == (p1 > 0):
            continue
        if p0 > 0:
            x = [-c for c in x]; p0 = -p0; p1 = -p1
        a = sum(gup[i] * x[i] for i in range(r))
        b = sum(gum[i] * x[i] for i in range(r))
        kind = 'inside' if (abs(a) < tiny and abs(b) < tiny) else 'cross'
        out.append((-p0 / p1, x, kind))
    out.sort(key=lambda p: p[0])
    if want_point:
        return [(p[1], p[2]) for p in out], y0
    return [(p[1], p[2]) for p in out]

def point_form(L, y):
    """Positive definite form M(x) = <x, x> + 2 <x, yhat>^2 for a timelike vector y (Decimals)."""
    r = L['r']; Gd = L['Gd']
    c = [sum(Gd[i][j] * y[j] for j in range(r)) for i in range(r)]
    nrm = sum(y[i] * c[i] for i in range(r))
    assert nrm < 0
    return [[Gd[i][j] + 2 * c[i] * c[j] / (-nrm) for j in range(r)] for i in range(r)]


def separating_roots(L, y, z):
    """All roots (up to sign) whose mirror separates the timelike vectors y and z (same sheet)."""
    r = L['r']; G = L['G']; Gd = L['Gd']
    def ip(a, b):
        return sum(a[i] * sum(Gd[i][j] * b[j] for j in range(r)) for i in range(r))
    ny = (-ip(y, y)).sqrt(); nz = (-ip(z, z)).sqrt()
    yh = [c / ny for c in y]; zh = [c / nz for c in z]
    ch = -ip(yh, zh)                                   # cosh of the distance
    assert ch >= 1 - Dc(10) ** (-30)
    mid = [a + b for a, b in zip(yh, zh)]
    M = point_form(L, mid)
    # a mirror meeting the segment at a point p has M_p(root) = 2; from the midpoint, at distance <= D/2:
    # M_mid(root) <= 2 + 4 sinh^2(D/2) = 2 cosh(D)
    bound = float(2 * ch) + 1e-3
    gy = [sum(Gd[i][j] * y[j] for j in range(r)) for i in range(r)]
    gz = [sum(Gd[i][j] * z[j] for j in range(r)) for i in range(r)]
    out = []
    for x in short_vectors_real(M, bound):
        if sum(int(G[i, j]) * x[i] * x[j] for i in range(r) for j in range(r)) != 2:
            continue
        p0 = sum(gy[i] * x[i] for i in range(r)); p1 = sum(gz[i] * x[i] for i in range(r))
        if p0 == 0 or p1 == 0 or (p0 > 0) != (p1 > 0):
            out.append((x, p0, p1))
    return out

def reflection(L, x):
    r = L['r']; G = L['G']
    gx = [sum(int(G[i, j]) * x[j] for j in range(r)) for i in range(r)]
    R = np.zeros((r, r), dtype=object)
    for i in range(r):
        for j in range(r):
            R[i, j] = (1 if i == j else 0) - x[i] * gx[j]
    return R


def u_minus_one_inverse(L):
    r = L['r']; U = L['U']
    A = fmpq_mat(fmpz_mat(r, r, [int(U[i, j]) - (1 if i == j else 0) for i in range(r) for j in range(r)]))
    return A.inv()


def view(L, x, inv=None, cap=1500, nser=400):
    """The pair seen from the root x: type, mass c, psi(n) = <x, (s_x U)^n x>."""
    r = L['r']; G = L['G']; U = L['U']
    if inv is None:
        inv = u_minus_one_inverse(L)
    f = [sum(Fr(int(inv[i, j].p), int(inv[i, j].q)) * x[j] for j in range(r)) for i in range(r)]
    gf = [sum(int(G[i, j]) * f[j] for j in range(r)) for i in range(r)]
    ff = sum(f[i] * gf[i] for i in range(r))
    assert sum(gf[i] * x[i] for i in range(r)) == -1
    typ = 'A' if ff < 0 else ('B' if ff == 0 else 'C')
    V = reflection(L, x).dot(U)
    Vn = np.array([[int(V[i, j]) for j in range(r)] for i in range(r)], dtype=np.int64)
    Gn = np.array([[int(G[i, j]) for j in range(r)] for i in range(r)], dtype=np.int64)
    x0 = np.array(x, dtype=np.int64)
    gx = Gn @ x0
    e = x0.copy()
    psi = [2]
    period = None
    nmax = cap if typ == 'A' else nser
    for n in range(1, nmax + 1):
        e = Vn @ e
        if np.abs(e).max() > 2 ** 40:
            break
        psi.append(int(gx @ e))
        if typ == 'A' and np.array_equal(e, x0):
            period = n
            break
    pos = [n for n in range(1, len(psi)) if psi[n] > 0 and (period is None or n % period != 0)]
    return dict(typ=typ, ff=ff, c=(1 - ff) / 2, psi=psi, period=period, unsigned=(len(pos) == 0),
                psi1=psi[1] if len(psi) > 1 else None, npos=len(pos))


def spectral_radius(M):
    A = np.array([[float(M[i, j]) for j in range(M.shape[1])] for i in range(M.shape[0])])
    return float(max(abs(np.linalg.eigvals(A))))
