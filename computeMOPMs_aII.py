"""Incremental enumeration of metrizable ordinal proximity measures (MOPMs).

Algorithm II processes essential comparison hyperplanes and reuses feasible
witnesses to reduce the number of linear programming (LP) calls. Accepted
witnesses are verified using exact rational arithmetic.

Recommended for small granularities (g = 3, 4, 5, 6).
Requires: Python 3.9+, NumPy and SciPy (pip install numpy scipy).

Usage:
    python computeMOPMs_aII.py --g 4
    python computeMOPMs_aII.py --g 5 --verbose 1
    python computeMOPMs_aII.py --g 4 --json states_g4.json
    python computeMOPMs_aII.py --g 5 --verbose 1 --json states_g5.json

--verbose 0: no console output (default).
--verbose 1: display the number of feasible patterns after each hyperplane
             and the final MOPM and LP counts.
--json PATH: save numbered states with certified primitive integer weights
             and upper-triangular ranking vectors in row-major order.
"""
from fractions import Fraction
from functools import reduce
from time import perf_counter
from itertools import combinations
from math import gcd, lcm
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linprog


def intervals(g):
    return [(r, s, tuple(int(r <= i < s) for i in range(1, g)))
            for r in range(1, g) for s in range(r + 1, g + 1)]

def essential_hyperplanes(g):
    hyperplanes = set()
    for a, b in combinations(intervals(g), 2):
        normal = tuple(x-y for x, y in zip(a[2], b[2]))
        if not (min(normal) < 0 < max(normal)): #essential hyperplanes
            continue
        divisor = reduce(gcd, map(abs, normal))
        normal = tuple(x//divisor for x in normal)
        if next(z for z in normal if z) < 0:
            normal = tuple(-z for z in normal)
        hyperplanes.add(normal)
    return sorted(hyperplanes, key=lambda h: (sum(map(abs,h)), h))

def exact_sign(normal, weights):
    value = sum(a*b for a,b in zip(normal,weights))
    return (value > 0) - (value < 0)

def verify_witness(hyperplanes, signs, weights):
    return all(z > 0 for z in weights) and all(
        exact_sign(h,weights) == s for h,s in zip(hyperplanes, signs)
    )

def solve_witness(hyperplanes, signs, dim, tolerance=1e-9):
    """Return an exactly verified rational witness for a feasible pattern."""
    A_ub = [[(-1.0 if j == i else 0.0) for j in range(dim)] + [1.0]
            for i in range(dim)]
    b_ub = [0.0]*dim
    A_eq = [[1.0]*dim+[0.0]]
    b_eq = [1.0]
    for h, s in zip(hyperplanes, signs):
        if s == 0:
            A_eq.append([float(z) for z in h] + [0.0])
            b_eq.append(0.0)
        else:
            A_ub.append([-float(s*z) for z in h] + [1.0])
            b_ub.append(0.0)
    result = linprog( c=[0.0]*dim + [-1.0],
                      A_ub=np.asarray(A_ub), b_ub=np.asarray(b_ub),
                      A_eq=np.asarray(A_eq), b_eq=np.asarray(b_eq),
                      bounds=[(0,None)]*(dim+1), method='highs')
    if not result.success or result.x[-1] <= tolerance:
        return None

    weights = tuple(Fraction(float(z)).limit_denominator(10**7) for z in result.x[:dim])
    if sum(weights) != 1 or not verify_witness(hyperplanes, signs, weights):
        weights = tuple(z/sum(weights) for z in weights)
    if verify_witness(hyperplanes, signs, weights):
        return weights
    raise ArithmeticError('The numerical witness could not be certified exactly.')

def enumerate_mopms(g, verbose=0):
    """Return essential hyperplanes, feasible sign patterns, and LP count."""
    if g < 2:
        raise ValueError('Granularity must satisfy g >= 2.')
    hyperplanes = essential_hyperplanes(g)
    initial_weights = tuple(Fraction(1,g-1) for _ in range(g-1))
    states = [((), initial_weights)]
    lp_calls = 0
    for i,h in enumerate(hyperplanes):
        next_states = []
        for signs,weights in states:
            preferred = exact_sign(h, weights)
            for s in (preferred, *[z for z in (-1,0,1) if z != preferred]):
                if s == preferred:
                    witness = weights
                else:
                    lp_calls += 1
                    witness = solve_witness(hyperplanes[:i+1], signs+(s,), g-1)
                if witness is not None:
                    next_states.append((signs+(s,),witness))
        states = next_states
        if verbose >= 1:
            print(f'Hyperplane {i+1:2}/{len(hyperplanes)}: {len(states):,} feasible patterns', flush=True)
    return hyperplanes, states, lp_calls

def certified_integer_weights(hyperplanes, signs, weights):
    """Convert a rational witness into primitive positive integer weights."""
    multiple = lcm(*(weight.denominator for weight in weights))
    integers = [int(weight * multiple) for weight in weights]
    divisor = reduce(gcd, integers)
    integers = tuple(weight // divisor for weight in integers)
    if not verify_witness(hyperplanes, signs, integers):
        raise ArithmeticError('Integer weights do not reproduce the sign pattern.')
    return integers

def ranking_vector(g, weights):
    """Return strictly upper-triangular OPM ranks in row-major order."""
    distances = [sum(weights[r:s]) for r in range(g-1) for s in range(r+1, g)]
    ranks = {value: i+2 for i, value in enumerate(sorted(set(distances)))}
    return [ranks[value] for value in distances]

def export_states_json(path, g, hyperplanes, states, lp_calls):
    """Stream certified states to JSON without duplicating the state list."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as stream:
        stream.write('{\n')
        stream.write(f'  "granularity": {g},\n')
        stream.write(f'  "essential_hyperplanes": {len(hyperplanes)},\n')
        stream.write(f'  "mopm_count": {len(states)},\n')
        stream.write(f'  "lp_calls": {lp_calls},\n')
        stream.write('  "states": [\n')
        for number, (signs, witness) in enumerate(states, start=1):
            weights = certified_integer_weights(hyperplanes, signs, witness)
            state = {'state_number': number, 'integer_weights': list(weights),
                     'ranking_vector': ranking_vector(g, weights)}
            stream.write('    ' + json.dumps(state, ensure_ascii=False))
            stream.write(',\n' if number < len(states) else '\n')
        stream.write('  ]\n}\n')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Enumeration of metrizable OPMs (Algorithm II).')
    parser.add_argument('--g', type=int, required=True, help='Granularity (g >= 2).')
    parser.add_argument('--verbose', type=int, choices=[0, 1], default=0,
                        help='Output level: 0=silent (default), 1=progress and summary.')
    parser.add_argument('--json', type=Path, metavar='FILE', default=None,
                        help='Export numbered states and exact ranking vectors to a JSON file.')
    args = parser.parse_args()
    if args.g < 2:
        parser.error('Granularity must satisfy g >= 2.')

    start_time = perf_counter()
    hyperplanes, states, lp_calls = enumerate_mopms(g=args.g, verbose=args.verbose)
    enumeration_seconds=perf_counter()-start_time
    if args.json is not None:
        export_states_json(args.json, args.g, hyperplanes, states, lp_calls)
    total_seconds = perf_counter() - start_time
    if args.verbose >= 1:
        print(f'g={args.g}: essential hyperplanes={len(hyperplanes)}, '
              f'MOPMs={len(states):,}, LP calls={lp_calls:,}')
        if args.json is not None:
            print(f'States exported to: {args.json}')
        print(f'Enumeration time: {enumeration_seconds:.3f} s')
        print(f'Total execution time: {total_seconds:.3f} s')