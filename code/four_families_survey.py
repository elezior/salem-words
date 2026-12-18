"""Quick survey for four families (plan PLAN_FINAL): k orbits of the same size d, pairwise orthogonal roots in
each orbit, single links (one voltage per edge of the diagram).  Voltages on a spanning tree are set to 0; the
others (the turns) run over Z/d.  Kept: the k x k symbol is positive semidefinite at every non-trivial
character (the folded matrix is hyperbolic by the choice of the diagram).  Output: twists that occur."""
import itertools, sys, time
import numpy as np

DIAGRAMS = {
    'triangle + pendant (1 turn)': (4, [(0, 1), (1, 2), (0, 2), (2, 3)], [(0, 2)]),
    'diamond = K4 minus an edge (2 turns)': (4, [(0, 1), (1, 2), (2, 3), (0, 2), (1, 3)], [(0, 2), (1, 3)]),
    'K4 (3 turns)': (4, [(0, 1), (1, 2), (2, 3), (0, 2), (1, 3), (0, 3)], [(0, 2), (1, 3), (0, 3)]),
    'triangle + two pendants at one vertex (1 turn)': (5, [(0, 1), (1, 2), (0, 2), (2, 3), (2, 4)], [(0, 2)]),
    'triangle + path of 2 (1 turn)': (5, [(0, 1), (1, 2), (0, 2), (2, 3), (3, 4)], [(0, 2)]),
    'square + diagonal + pendant (2 turns)': (5, [(0, 1), (1, 2), (2, 3), (0, 3), (0, 2), (3, 4)], [(0, 3), (0, 2)]),
}

def survey(dmax):
    for name, (k, edges, turns) in DIAGRAMS.items():
        A0 = np.zeros((k, k))
        for (i, j) in edges: A0[i, j] = A0[j, i] = 1
        ev = np.linalg.eigvalsh(2 * np.eye(k) - A0)
        neg = int((ev < -1e-9).sum())
        minimal = all(np.linalg.eigvalsh(np.delete(np.delete(2 * np.eye(k) - A0, i, 0), i, 1)).min() > -1e-9 for i in range(k))
        found = {}
        t0 = time.time()
        m = len(turns)
        for d in range(2, dmax + 1):
            T = np.array(list(itertools.product(range(d), repeat=m)))            # all turn vectors
            alive = np.ones(len(T), dtype=bool)
            w = np.exp(2j * np.pi * np.arange(d) / d)
            for j in range(1, d):
                H = np.zeros((len(T), k, k), dtype=complex)
                H[:] = 2 * np.eye(k)
                for (a, b) in edges:
                    if (a, b) in turns:
                        ph = w[(j * T[:, turns.index((a, b))]) % d]
                    else:
                        ph = np.ones(len(T), dtype=complex)
                    H[:, a, b] -= ph; H[:, b, a] -= np.conj(ph)
                lo = np.linalg.eigvalsh(H[alive])[:, 0]
                idx = np.nonzero(alive)[0]
                alive[idx[lo < -1e-9]] = False
                if not alive.any(): break
            n = int(alive.sum())
            if n: found[d] = n
        print('%s: folded matrix has %d negative eigenvalue(s), all 3- or 4-node parts positive semidefinite: %s; twists with a configuration (d: number): %s   (%d s)' % (
            name, neg, minimal, sorted(found.items()), time.time() - t0), flush=True)

if __name__ == '__main__':
    survey(int(sys.argv[1]) if len(sys.argv) > 1 else 24)