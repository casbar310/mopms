"""Enumerate metrizable ordinal proximity measures (MOPMs).
Uses LP feasibility tests for distance-comparison sign patterns.
Recommended for small granularities: g = 3, 4, or 5.
Install: python -m pip install scipy
Run:     python compute_mopms_aI.py --g 4 --verbose 0
Output:  --verbose 0 (counts), 1 (sign patterns), 2 (certified rankings).
"""
from itertools import combinations
from math import gcd, lcm
from functools import reduce
from time import perf_counter
from scipy.optimize import linprog
from fractions import Fraction


def intervals(g):
    return [(r, s, tuple(int(r <= i < s) for i in range(1, g)))
            for r in range(1, g) for s in range(r + 1, g + 1)]

def comparison_hyperplanes(g):
    """Primitive integer normals for equal-distance hyperplanes."""
    unique_normals = {}
    for a, b in combinations(intervals(g), 2):
        d = tuple(x - y for x, y in zip(a[2], b[2]))
        if not any(d):
            continue
        divisor = reduce(gcd, (abs(x) for x in d))
        d = tuple(x // divisor for x in d)
        if next(x for x in d if x) < 0:
            d = tuple(-x for x in d)
        unique_normals[d] = None
    return sorted(unique_normals, key=lambda h: (sum(map(abs, h)), h))


def feasible_witness(normals, signs, dim, tolerance=1e-7):
    """Find a positive witness maximizing a common LP margin.

    Constraints: sum(x_i) = 1 and x_i >= epsilon.
    Nonzero signs require sign * (h.x) >= epsilon.
    Zero signs require h.x = 0.
    """
    Aub, bub = [], []
    Aeq, beq = [[1.0]*dim + [0.0]], [1.0]
    for i in range(dim):
        row = [0.0]*(dim+1)
        row[i], row[-1] = -1.0, 1.0
        Aub.append(row)
        bub.append(0.0)
    for h, sign in zip(normals, signs):
        if sign == 0:
            Aeq.append([float(x) for x in h] + [0.0])
            beq.append(0.0)
        else:
            Aub.append([-float(sign*x) for x in h] + [1.0])
            bub.append(0.0)
    solution = linprog( c=[0.0]*dim + [-1.0],
                        A_ub=Aub, b_ub=bub,
                        A_eq=Aeq, b_eq=beq,
                        bounds=[(0, None)]*dim + [(0, None)],
                        method='highs',)
    if solution.success and solution.x[-1] > tolerance:
        return solution.x[:-1]
    return None


def certified_integer_weights(H, signs, witness, max_den=10**7):
    """
    Reconstruct positive integer weights from an LP witness.
    Validate the full sign pattern with exact integer arithmetic.
    Raise ArithmeticError if the reconstruction fails.
    """
    rationals = [Fraction(float(x)).limit_denominator(max_den) for x in witness]
    common_multiple = lcm(*(x.denominator for x in rationals))
    weights = [ int(x * common_multiple) for x in rationals]

    divisor = reduce(gcd, weights)
    weights = tuple(x // divisor for x in weights)

    if not all(x > 0 for x in weights):
        raise ArithmeticError("The weights must be strictly positive.")

    for h, s in zip(H, signs):
        value = sum(a * x for a, x in zip(h, weights))
        computed_sign = (value > 0) - (value < 0)

        if computed_sign != s:
            raise ArithmeticError("Rational reconstruction does not reproduce "
                f"the sign pattern: expected={s}, obtained={computed_sign}.")
    return weights

def opm_from_integer_weights(g, weights):
    """
    Construct an OPM ranking matrix from exact integer distances.
    Diagonal entries have rank 1.
    Distinct positive distances receive consecutive ranks
    starting from 2.
    """
    distances = {}

    for r in range(g):
        for s in range(r + 1, g):
            distances[(r, s)] = sum(weights[r:s])
    values = sorted(set(distances.values()))
    ranks = {value: k + 2 for k, value in enumerate(values) }
    matrix = [[1] * g for _ in range(g)]

    for (r, s), distance in distances.items():
        rank = ranks[distance]
        matrix[r][s] = rank
        matrix[s][r] = rank

    return matrix

def enumerate_mopms(g, verbose=0):
    """
    Enumerate feasible sign patterns for metrizable OPMs.
    Verbosity:
        0: no intermediate output.
        1: pattern counts per hyperplane
           and final sign vectors.
        2: also show certified integer weights
           and upper-triangular ranking matrices.
    """
    H = comparison_hyperplanes(g)
    states = [((), None)]
    if verbose >= 1:
        print(f"{'-' * 60}")
        print(f'Granularity: g={g}')
    for i in range(len(H)):
        next_states = []
        for signs, _ in states:
            for sign in (-1, 0, 1):
                extended = signs + (sign,)
                witness = feasible_witness(H[:i+1], extended, g-1)
                if witness is not None:
                    next_states.append((extended, witness))
        states = next_states
        if verbose >= 1:
            print(f'g={g} \t hyperplane {i+1}/{len(H)} \t patterns: {len(states)}')
    if verbose >= 1:
        print(f'\nTotal MOPMs: {len(states)}')
        for j, (signs, witness) in enumerate(states, start=1):
            print(f"{'-' * 60}")
            print(f'State {j}: {signs}')
            if verbose >= 2:
                weights = certified_integer_weights(H, signs, witness)
                matrix = opm_from_integer_weights(g, weights)
                print(f'Integer weights: {weights}')
                print('OPM ranking matrix (strictly upper triangular):')
                for r in range(g - 1):
                    row = [matrix[r][s] for s in range(r + 1, g)]
                    print('     ' * r +'  '.join(f'{v:3d}' for v in row))

    if verbose >= 1:
         print(f"{'-' * 60}")
    return H, states

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser( description='Enumeration of metrizable OPMs.')
    parser.add_argument('--g', type=int, required=True, help='Granularity (g >= 2).')
    parser.add_argument( '--verbose', type=int, choices=[0, 1, 2], default=0,
        help='Output level: 0=silent, 1=sign patterns, '
             '2=sign patterns and ranking matrices.')
    args = parser.parse_args()
    if args.g < 2:
        parser.error('Granularity must satisfy g >= 2.')

    start_time = perf_counter()
    H, states = enumerate_mopms(g=args.g, verbose=args.verbose)
    total_seconds = perf_counter() - start_time
    print(f'\ng={args.g}, ' f'hyperplanes={len(H)}, 'f'metrizable OPMs={len(states)}\n')
    print(f'Total execution time: {total_seconds:.3f} s')