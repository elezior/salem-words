# Salem's construction with exponent two: the equation of a word and families of mirrors

Preprint of 19 December 2026, **not refereed**. Paper, all versions: https://doi.org/10.5281/zenodo.25390906 .
This repository: https://github.com/elezior/salem-words .

Author: Timothy Alec Salem (independent researcher). Written with the assistance of an AI system (Claude,
Anthropic), under the author's direction.

## The question

Let `P` be the minimal polynomial of a Pisot number and suppose that `z^2 P ± P*` has a root `tau > 1`
(Salem's construction with exponent 2). Is `tau` at least Lehmer's number 1.17628...? This is known when
`tau >= 1.015` (doi:10.5281/zenodo.25092717) and open below. It is **not** Lehmer's conjecture for all Salem
numbers: the exponent 1 gives every Salem number, and nothing is claimed about it here. By
doi:10.5281/zenodo.25382987 it is enough to treat the pairs `(P, 2)` whose mass at 1 is at least 1/2.

## What this note proves

The pair `(P, 2)` has an even Lorentzian lattice with an isometry `U` of spectral radius `tau`. Along its
axis, `U = s_1 s_2 ... s_k sigma`: reflections in walls of a chamber (the *letters*) and an isometry `sigma` of
the chamber (doi:10.5281/zenodo.25377800). The orbits of the letters under `sigma` are families of mirrors.

1. **The equation of a word (Theorem 1).** The eigenvalues of the word outside the unit circle are the zeros
   of the determinant of a `k x k` matrix of power series built from the products of the letters and their
   images under `sigma`. For one letter this is the known budget identity; for two orbits it is an explicit
   equation in hyperbolic sines (Section 6).
2. **Families (Proposition 2).** If the orbits are finite, the negative square of the lattice is carried by a
   smallest set of orbits which is: one orbit (kind K1); two orbits (K2); or three to ten orbits whose folded
   Gram matrix is the matrix of a hyperbolic Coxeter diagram with labels 3, 4, 6, infinity (K3).
3. **One orbit (Theorem 3).** If a letter has an infinite orbit, or if one orbit is enough (K1), then
   `tau > 1.015`, hence `tau` is at least Lehmer's number.
4. **Twist (Propositions 4 and 5).** `tau^d' >= beta` for a part with twist `d'` (the order of `sigma` on it);
   a part of kind K3 whose links form a tree has twist at most 32.
5. **Pairs (Theorem 6, Corollary 7).** If a pair `(P, 2)` of mass at least 1/2 produced a Salem number below
   Lehmer's number, then for every word along the axis every smallest set of orbits would be: two orbits with
   twist at least 65; or of kind K3 with twist at least 33 and with a cycle in its links.

So the open question is reduced to two kinds of finite configurations of roots. **It is not answered here.**

For each of the 576 known pairs with `1.015 <= tau <= 1.3` everything was computed and tested: 273 pairs are of
kind K1, 80 of kind K2, 175 of kind K3 and 48 have a letter with an infinite orbit; the twists of the parts of
kinds K2 and K3 are at most 15. In a search through configurations of two orbits (twist up to 64, see the paper
for the exact range) none gives a number below Lehmer's number, and Lehmer's number is attained.

## Files

- `salem_words.pdf`, `salem_words.tex`: the paper (11 pages).
- `code/`: the programs. Run them from inside `code/` with Python 3.12, python-flint 0.9.0 and numpy.

| Program | What it does |
|---|---|
| `words_check.py` | all the statements of the paper on the 576 pairs: orbits (exact), Theorem 3 on 2064 letters and on the 48 pairs with an infinite orbit, Proposition 2(a) on 11,990 sets of orbits, the 529 minimal parts with their kinds, twists, `alpha`, `beta` and the inequality `tau^d' >= beta`, Lemma 8 on 10,524 matrices, the diagrams and links of kind K3, Proposition 5, the two-orbit equation on the 81 parts of kind K2 |
| `kinds_check.py` | first version of the classification into kinds (also provides the word of a pair to the other programs) |
| `word_budget_check.py` | Theorem 1 on the 576 words, with 60 digits |
| `two_families.py 16 7 64` | the two-orbit equation against matrices on 400 random configurations; the list of configurations with `gcd <= 16` and twist at most 64 |
| `two_families_large.py 17 40 4 80` | configurations with `gcd` from 17 to 40 and few links or few missing links |
| `three_families_survey.py 48`, `four_families_survey.py 30` | surveys of configurations of three and four orbits |

`views_lib.py`, `lattice_view.py`, `check_levels_of_powers.py`, `salem_m.py` are helper modules from the earlier
repositories (identical to those of https://github.com/elezior/salem-twist); `code/out/` holds the input data
(the pairs from the earlier preprints) and the files written by the programs.

- `logs/`: the outputs of a complete run of all programs in this folder (19 December 2026); all checks passed,
  all `stderr_*.txt` files are empty.

## Lean

`SalemLean/Words.lean` in https://github.com/elezior/salem-lean contains, checked by the Lean kernel: the
algebraic step of Theorem 1 (one letter, and `k` letters in the form with the resolvent), the passage from the
determinant to the two-orbit equation, and the numerical inequalities used in Lemma 11 and Theorem 6. The
theorems of the paper are not formalised.

## Earlier notes in this series

- Exponent at least three: doi:10.5281/zenodo.25092717
- Root lattices and circulant polynomials: doi:10.5281/zenodo.25122079
- Circulant polynomials without positive coefficients: doi:10.5281/zenodo.25125829
- Reflections and the twist of a pair: doi:10.5281/zenodo.25377800
- The exponents one and two of a Pisot polynomial: doi:10.5281/zenodo.25382987

## Licence

Code: Apache-2.0 (file `LICENSE`). Paper: CC BY 4.0.
