"""Test of the reduction to four kinds (plan PLAN_FINISH_2026-12-18, step 1) on the 576 known pairs.

For every pair (P,2): the word U = s_(rho_1) .. s_(rho_k) sigma along the axis (as in views_words.py), the
orbits O_1, .., O_K of the letters under sigma, and, when all orbits are finite, the integer matrix
        E_ij = sum of <a, b> over a in O_i, b in O_j        (Gram matrix of the orbit sums).
A set I of orbits "carries a negative vector" iff E_I is not positive semidefinite (Perron-Frobenius).
The program lists the minimal such sets (all proper subsets positive semidefinite) and classifies them:
   kind 1: one orbit (a fat letter, D1 >= 3);   kind 2: two orbits;   kind 3: three or more orbits.
For each minimal set: its twist d' (order of sigma on it = lcm of the orbit sizes), the normalised entries
c_ij^2 = E_ij^2 / (E_ii E_jj) (1/4, 1/2, 3/4, 1 are the Coxeter labels 3, 4, 6, infinity), the shapes of the
orbits (size, D1) and the test tau^d' >= golden ratio (d' >= 3), >= 1.3247 (d' = 2), >= Lehmer (d' = 1).
Pairs with an infinite orbit (kind 4): recorded with the spectral radius of the one-letter sub-words.

Usage: python kinds_check.py [first last]      Output: out/kinds_check.json, printed summary.
"""
import json, sys, time, math, itertools
import numpy as np
from lattice_view import load_pairs
from views_lib import build, gallery, reflection, spectral_radius

CAP = 1500
GOLD = (1 + 5 ** 0.5) / 2
THETA0 = 1.3247179572447460
LEH = 1.1762808182599175


def word_data(P, t0=0.123, eps='1e-9', seed=20261213):
    L = build(P, 2)
    r = L['r']; G = L['G']; U = L['U']
    tau = float(L['tau'])
    gal, y0 = gallery(L, t0=t0, eps=eps, seed=seed, want_point=True)
    k = len(gal)
    I = np.array([[1 if i == j else 0 for j in range(r)] for i in range(r)], dtype=object)
    Rs = [reflection(L, x) for (x, _) in gal]
    sig = U.copy()
    for R in reversed(Rs):
        sig = R.dot(sig)
    letters = []
    pre = I.copy()
    for j, (x, _) in enumerate(gal):
        rho = pre.dot(np.array(x, dtype=object))
        letters.append([int(c) for c in rho])
        pre = pre.dot(Rs[j])
    Rl = [reflection(L, x) for x in letters]
    W = I.copy()
    for R in Rl:
        W = W.dot(R)
    word_ok = bool((W.dot(sig) == U).all())
    Gi = np.array([[int(G[i, j]) for j in range(r)] for i in range(r)], dtype=object)
    def ip(a, b):
        return int(sum(a[i] * sum(Gi[i, j] * b[j] for j in range(r)) for i in range(r)))
    orbits = []; orbit_of = {}; letter_orbit = []
    finite = True
    for rho in letters:
        key = tuple(rho)
        if key in orbit_of:
            letter_orbit.append(orbit_of[key]); continue
        orb = [key]
        v = np.array(rho, dtype=object)
        closed = False
        for n in range(1, CAP + 1):
            v = sig.dot(v)
            t = tuple(int(c) for c in v)
            if t == key:
                closed = True; break
            if max(abs(c) for c in t) > 10 ** 30:
                break
            orb.append(t)
        idx = len(orbits)
        if not closed:
            finite = False
            orbits.append(None)
            orbit_of[key] = idx
        else:
            for o in orb:
                orbit_of[o] = idx
            orbits.append(orb)
        letter_orbit.append(idx)
    return dict(L=L, r=r, tau=tau, k=k, sig=sig, letters=letters, Rl=Rl, I=I, word_ok=word_ok, ip=ip, orbits=orbits,
                letter_orbit=letter_orbit, finite=finite)


def is_psd(M):
    if len(M) == 0:
        return True
    ev = np.linalg.eigvalsh(np.array(M, dtype=float))
    scale = max(1.0, float(np.abs(np.array(M, dtype=float)).max()))
    return bool(ev.min() >= -1e-9 * scale)


def analyse(P):
    D = word_data(P)
    rec = dict(k=D['k'], word_ok=D['word_ok'], n_orbits=len(D['orbits']), finite=D['finite'], tau=D['tau'])
    ip = D['ip']; orbits = D['orbits']
    if not D['finite']:
        # kind 4: one-letter sub-words
        lams = []
        for j in range(D['k']):
            lams.append(round(spectral_radius(D['Rl'][j].dot(D['sig'])), 6))
        rec['one_letter'] = lams
        rec['infinite_orbits'] = [i for i, o in enumerate(orbits) if o is None]
        rec['infinite_letter_radius'] = [lams[j] for j in range(D['k']) if orbits[D['letter_orbit'][j]] is None]
        return rec
    K = len(orbits)
    sizes = [len(o) for o in orbits]
    E = [[sum(ip(a, b) for a in orbits[i] for b in orbits[j]) for j in range(K)] for i in range(K)]
    D1 = [-sum(ip(orbits[i][0], b) for b in orbits[i][1:]) for i in range(K)]
    maxprod = max([ip(a, b) for i in range(K) for j in range(K) for a in orbits[i][:1] for b in orbits[j] if tuple(a) != tuple(b)] or [0])
    rec['sizes'] = sizes; rec['D1'] = D1; rec['maxprod'] = maxprod
    rec['E_psd'] = bool(is_psd(E))
    # minimal non positive semidefinite sets of orbits
    psd = {(): True}
    minimal = []
    for size in range(1, K + 1):
        for I in itertools.combinations(range(K), size):
            if any(set(J) <= set(I) for J in minimal):
                continue
            sub = [[E[a][b] for b in I] for a in I]
            if not is_psd(sub):
                minimal.append(I)
    parts = []
    for I in minimal:
        dprime = 1
        for i in I:
            dprime = dprime * sizes[i] // math.gcd(dprime, sizes[i])
        labels = []
        for a in range(len(I)):
            for b in range(a + 1, len(I)):
                i, j = I[a], I[b]
                if E[i][j] != 0:
                    if E[i][i] > 0 and E[j][j] > 0:
                        labels.append((a, b, '%d/%d' % (E[i][j] ** 2 // math.gcd(E[i][j] ** 2, E[i][i] * E[j][j]), E[i][i] * E[j][j] // math.gcd(E[i][j] ** 2, E[i][i] * E[j][j]))))
                    else:
                        labels.append((a, b, 'affine'))
        kind = 1 if len(I) == 1 else 2 if len(I) == 2 else 3
        tau = D['tau']
        bound = GOLD if dprime >= 3 else THETA0 if dprime == 2 else LEH
        parts.append(dict(orbits=list(I), kind=kind, twist=dprime, sizes=[sizes[i] for i in I], D1=[D1[i] for i in I],
                          labels=labels, bound_ok=bool(tau ** dprime >= bound - 1e-9)))
    rec['parts'] = parts
    rec['best_twist'] = min(p['twist'] for p in parts) if parts else None
    rec['kinds'] = sorted(set(p['kind'] for p in parts))
    return rec


def main():
    first = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    last = int(sys.argv[2]) if len(sys.argv) > 2 else 576
    pairs = [(P, m, th) for (P, m, th) in load_pairs() if m == 2]
    scan = json.load(open('out/views_scan_0_576.json'))
    rows = []
    t00 = time.time()
    for idx in range(first, min(last, len(pairs))):
        P, m, th = pairs[idx]
        rec = dict(i=idx, typ=scan[idx]['typ'], c=scan[idx]['c'], own_unsigned=scan[idx]['own_unsigned'])
        try:
            rec.update(analyse(P))
        except Exception as e:
            rec['error'] = repr(e)
        rows.append(rec)
        short = {a: b for a, b in rec.items() if a not in ('parts', 'sizes', 'D1', 'one_letter')}
        if 'parts' in rec:
            short['parts'] = [(p['kind'], p['twist'], p['sizes'], p['D1'], [l[2] for l in p['labels']]) for p in rec['parts']][:6]
        print(short, flush=True)
    name = 'kinds_check' if (first, last) == (0, 576) else 'kinds_check_%d_%d' % (first, last)
    json.dump(rows, open('out/%s.json' % name, 'w'), default=lambda o: bool(o) if isinstance(o, np.bool_) else int(o) if isinstance(o, np.integer) else float(o))
    ok = [r for r in rows if 'error' not in r]
    fin = [r for r in ok if r['finite']]
    inf = [r for r in ok if not r['finite']]
    print('=== summary')
    print('pairs:', len(rows), ' errors:', len(rows) - len(ok), ' seconds:', round(time.time() - t00))
    print('word identity holds:', sum(1 for r in ok if r['word_ok']), 'of', len(ok))
    print('all orbits finite:', len(fin), ' some orbit infinite:', len(inf))
    print('finite: products between distinct roots of Gamma all <= 0:', sum(1 for r in fin if r['maxprod'] <= 0), 'of', len(fin))
    print('finite: E not positive semidefinite (Gamma carries the negative vector):', sum(1 for r in fin if not r['E_psd']), 'of', len(fin))
    print('finite: at least one minimal part:', sum(1 for r in fin if r['parts']), 'of', len(fin))
    import collections
    ck = collections.Counter(tuple(r['kinds']) for r in fin)
    print('finite: kinds of the minimal parts, by pair:', dict(ck))
    allparts = [p for r in fin for p in r['parts']]
    print('minimal parts in all:', len(allparts), ' by kind:', dict(collections.Counter(p['kind'] for p in allparts)),
          ' by number of orbits:', dict(sorted(collections.Counter(len(p['orbits']) for p in allparts).items())))
    print('bounds tau^d\' >= golden ratio (d\' >= 3), plastic number (d\' = 2), Lehmer (d\' = 1): failures',
          sum(1 for p in allparts if not p['bound_ok']), 'of', len(allparts))
    for kind in (1, 2, 3):
        tw = sorted(collections.Counter(p['twist'] for p in allparts if p['kind'] == kind).items())
        print('kind %d: twists of the minimal parts: %s' % (kind, tw))
    bt = sorted(collections.Counter(r['best_twist'] for r in fin if r['parts']).items())
    print('smallest twist of a minimal part, by pair:', bt)
    print('pairs whose smallest minimal twist is <= 32:', sum(1 for r in fin if r['parts'] and r['best_twist'] <= 32), 'of', len(fin))
    thin = [r for r in fin if r['parts'] and 1 not in r['kinds']]
    print('pairs without a fat orbit among the minimal parts:', len(thin), ' their smallest twists:',
          sorted(collections.Counter(r['best_twist'] for r in thin).items()))
    lab = collections.Counter()
    for p in allparts:
        if p['kind'] >= 2:
            lab[(p['kind'], len(p['orbits']), tuple(sorted(l[2] for l in p['labels'])), tuple(sorted(p['D1'])))] += 1
    print('kinds 2 and 3: (kind, orbits, labels c^2, D1 of the orbits): count')
    for key, v in sorted(lab.items(), key=lambda t: (t[0][0], t[0][1], -t[1])):
        print('   ', key, v)
    print('infinite: pairs with a one-letter sub-word of radius > 1 for a letter of infinite orbit:',
          sum(1 for r in inf if any(x > 1.000001 for x in r['infinite_letter_radius'])), 'of', len(inf))
    print('infinite: types:', dict(collections.Counter((r['typ'], r['own_unsigned']) for r in inf)))


if __name__ == '__main__':
    main()