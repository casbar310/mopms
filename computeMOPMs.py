"""Incremental enumeration of metrizable ordinal proximity measures (MOPMs).

The sequential algorithm uses essential comparison hyperplanes, witness reuse, and exact
convex interpolation to construct equality witnesses without additional LPs.
Accepted witnesses are verified using rational arithmetic.

Recommended for small granularities (g = 3, 4, 5, 6).
Requires: Python 3.9+, NumPy and SciPy (pip install numpy scipy).

Usage:
    python computeMOPMs.py --g 4
    python computeMOPMs.py --g 5 --verbose 1
    python computeMOPMs.py --g 5 --json states_g5.json
    python computeMOPMs.py --g 6 --verbose 1

--epsilon-tol VALUE: minimum accepted LP margin (default 0.001).
--verbose 0: no progress output (default); numerical warnings still go to stderr.
--verbose 1: show feasible patterns, LP statistics, and execution times.
--json FILE: export numbered states, certified primitive positive integer
             weights, upper-triangular ranking vectors by rows, and enumeration time.
"""
import argparse
import sys
import math
import json
from time import perf_counter
from pathlib import Path
from fractions import Fraction
from functools import reduce
from itertools import combinations
from math import gcd, lcm
import numpy as np
from scipy.optimize import linprog


def intervals(g):
    return [(r,s,tuple(int(r <= i < s) for i in range(1,g)))
            for r in range(1,g) for s in range(r+1,g+1)]

def essential_hyperplanes(g):
    hyperplanes=set()
    for a,b in combinations(intervals(g),2):
        normal=tuple(x-y for x,y in zip(a[2],b[2]))
        if not (min(normal)<0<max(normal)):
            continue
        divisor=reduce(gcd,map(abs,normal))
        normal=tuple(x//divisor for x in normal)
        if next(z for z in normal if z)<0:
            normal=tuple(-z for z in normal)
        hyperplanes.add(normal)
    return sorted(hyperplanes,key=lambda h:(sum(map(abs,h)),h))

def evaluate(normal,weights):
    return sum(a*b for a,b in zip(normal,weights))

def exact_sign(value):
    return (value>0)-(value<0)

def verify_witness(hyperplanes,signs,weights):
    return all(z>0 for z in weights) and all(
        exact_sign(evaluate(h,weights))==s for h,s in zip(hyperplanes,signs)
    )

DEFAULT_EPSILON_TOL = 0.001


def epsilon_tol_value(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError('epsilon_tol must be finite and strictly positive.')
    return value


def solve_witness(hyperplanes,signs,dim,epsilon_tol=DEFAULT_EPSILON_TOL,stats=None):
    """Return an exactly verified rational witness, if numerically accepted."""
    A_ub=[[-float(j==i) for j in range(dim)]+[1.] for i in range(dim)]
    b_ub=[0.]*dim
    A_eq=[[1.]*dim+[0.]]
    b_eq=[1.]
    for h,s in zip(hyperplanes,signs):
        if s==0:
            A_eq.append([float(z) for z in h]+[0.]);b_eq.append(0.)
        else:
            A_ub.append([-float(s*z) for z in h]+[1.]);b_ub.append(0.)
    result=linprog(
        [0.]*dim+[-1.],A_ub=np.array(A_ub),b_ub=np.array(b_ub),
        A_eq=np.array(A_eq),b_eq=np.array(b_eq),
        bounds=[(0,None)]*(dim+1),method='highs')
    if result.status == 2:  # HiGHS reports infeasibility.
        return None
    if not result.success:
        raise ArithmeticError(f'LP solver failed (status={result.status}): {result.message}')
    margin = float(result.x[-1])
    if not math.isfinite(margin):
        raise ArithmeticError('Non-finite LP margin.')
    if margin <= epsilon_tol:
        # Zero is an ordinary non-realizability result; warn on small positive margins.
        if margin > 0:
            if stats is not None:
                stats['numerical_warnings'] += 1
            print(f'WARNING: 0 < epsilon*={margin:.12g} <= epsilon_tol={epsilon_tol:.12g}; '
                  f'LP branch rejected; prefix={signs}', file=sys.stderr, flush=True)
        return None
    weights=tuple(Fraction(float(z)).limit_denominator(10**8) for z in result.x[:dim])
    weights=tuple(z/sum(weights) for z in weights)
    if not verify_witness(hyperplanes,signs,weights):
        raise ArithmeticError('The numerical witness could not be certified exactly.')
    return weights

def interpolate_zero(normal,x,y):
    """Construct an exact zero-sign witness between opposite-sign witnesses."""
    a=evaluate(normal,x)
    b=evaluate(normal,y)
    assert a*b<0
    z=tuple((-b*u+a*v)/(a-b) for u,v in zip(x,y))
    assert evaluate(normal,z)==0
    assert all(t>0 for t in z)
    return z

def extend(hyperplanes, index, signs, weights, epsilon_tol=DEFAULT_EPSILON_TOL, stats=None):
    """Return feasible extensions, LP calls, and LP calls avoided."""
    normal = hyperplanes[index]
    current_sign = exact_sign(evaluate(normal, weights))
    witnesses = {current_sign: weights}
    lp_calls = 0
    lp_avoided = 0
    dim = len(weights)
    if current_sign == 0:
        for sign in (-1, 1):
            lp_calls += 1
            candidate = solve_witness(hyperplanes[:index+1], signs+(sign,), dim, epsilon_tol, stats)
            if candidate is not None:
                witnesses[sign] = candidate
    else:
        lp_calls += 1
        opposite = -current_sign
        candidate = solve_witness(hyperplanes[:index+1], signs+(opposite,), dim, epsilon_tol, stats)
        if candidate is not None:
            witnesses[opposite] = candidate
            zero = interpolate_zero(normal, weights, candidate)
            if not verify_witness(hyperplanes[:index+1], signs+(0,), zero):
                raise ArithmeticError('An interpolated witness failed exact certification.')
            witnesses[0] = zero
            lp_avoided += 1
        else:
            lp_calls += 1
            zero = solve_witness(hyperplanes[:index+1], signs+(0,), dim, epsilon_tol, stats)
            if zero is not None:
                witnesses[0] = zero
    return [(signs+(s,), witnesses[s]) for s in (-1, 0, 1)
            if s in witnesses], lp_calls, lp_avoided


def enumerate_mopms(g,verbose=0,epsilon_tol=DEFAULT_EPSILON_TOL,stats=None):
    if g<2:
        raise ValueError('Granularity must satisfy g >= 2.')
    epsilon_tol = epsilon_tol_value(epsilon_tol)
    if stats is None:
        stats = {'numerical_warnings': 0}
    hyperplanes = essential_hyperplanes(g)
    dim = g-1
    initial_weights = tuple(Fraction(1,dim) for _ in range(dim))
    states=[((),initial_weights)]
    lp_calls = lp_avoided = 0
    for i in range(len(hyperplanes)):
        next_states=[]
        for signs,x in states:
            branches,calls,avoided = extend(hyperplanes,i,signs,x,epsilon_tol,stats)
            next_states.extend(branches)
            lp_calls += calls
            lp_avoided += avoided
        states=next_states
        if verbose>=1:
            print(f'Hyperplane {i+1:2d}/{len(hyperplanes)} | states={len(states):>8,} | '
                  f'LP calls={lp_calls:>10,} | LP avoided={lp_avoided:>8,}', flush=True)
    return hyperplanes,states,lp_calls,lp_avoided

def certified_integer_weights(hyperplanes,signs,weights):
    """Convert a rational witness to primitive integers and verify its signs."""
    multiple=lcm(*(weight.denominator for weight in weights))
    integers=[int(weight*multiple) for weight in weights]
    divisor=reduce(gcd,integers)
    integers=tuple(weight//divisor for weight in integers)
    if not verify_witness(hyperplanes,signs,integers):
        raise ArithmeticError('Integer weights do not reproduce the sign pattern.')
    return integers

def ranking_vector(g,weights):
    """Return upper-triangular ranks, row by row, excluding the diagonal."""
    distances=[sum(weights[r:s]) for r in range(g-1) for s in range(r+1,g)]
    ranks={value:i+2 for i,value in enumerate(sorted(set(distances)))}
    return [ranks[value] for value in distances]

def export_states_json(path,g,hyperplanes,states,lp_calls,lp_avoided,elapsed_seconds,epsilon_tol=DEFAULT_EPSILON_TOL,numerical_warnings=0):
    """Stream complete, exactly certified MOPM states to a JSON file."""
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8') as stream:
        stream.write('{\n')
        stream.write(f'  "granularity": {g},\n')
        stream.write(f'  "essential_hyperplanes": {len(hyperplanes)},\n')
        stream.write(f'  "mopm_count": {len(states)},\n')
        stream.write(f'  "epsilon_tol": {epsilon_tol},\n')
        stream.write(f'  "numerical_warnings": {numerical_warnings},\n')
        stream.write(f'  "lp_calls": {lp_calls},\n')
        stream.write(f'  "lp_avoided": {lp_avoided},\n')
        stream.write(f'  "enumeration_time_seconds": {elapsed_seconds:.6f},\n')
        stream.write('  "states": [\n')
        for number,(signs,witness) in enumerate(states,start=1):
            weights=certified_integer_weights(hyperplanes,signs,witness)
            state={'state_number':number,'integer_weights':list(weights),
                   'ranking_vector':ranking_vector(g,weights)}
            stream.write('    '+json.dumps(state,ensure_ascii=False))
            stream.write(',\n' if number<len(states) else '\n')
        stream.write('  ]\n}\n')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Enumeration of metrizable OPMs.')
    parser.add_argument('--g',type=int,required=True,help='Granularity (g >= 2).')
    parser.add_argument('--verbose',type=int,choices=[0,1],default=0,
                        help='Output level: 0=silent (default), 1=progress and summary.')
    parser.add_argument('--json',type=Path,metavar='FILE',default=None,
                        help='Export numbered states and exact ranking vectors to a JSON file.')
    parser.add_argument('--epsilon-tol', '--epsilon_tol', type=epsilon_tol_value, default=DEFAULT_EPSILON_TOL,
                        help='Minimum accepted LP margin (default: 0.001).')
    args=parser.parse_args()
    if args.g<2:
        parser.error('Granularity must satisfy g >= 2.')
    start_time = perf_counter()
    stats = {'numerical_warnings': 0}
    hyperplanes,states,lp_calls,lp_avoided=enumerate_mopms(args.g,args.verbose,args.epsilon_tol,stats)
    enumeration_seconds=perf_counter()-start_time
    if args.json is not None:
        export_states_json(args.json,args.g,hyperplanes,states,lp_calls,lp_avoided,enumeration_seconds,args.epsilon_tol,stats['numerical_warnings'])
    total_seconds = perf_counter()-start_time
    if args.verbose>=1:
        print(f'g={args.g}: processed hyperplanes={len(hyperplanes)}, '
              f'patterns={len(states):,}, LP calls={lp_calls:,}, LP avoided={lp_avoided:,}')
        print(f'epsilon_tol={args.epsilon_tol:g} | Numerical warnings={stats["numerical_warnings"]:,}')
        print(f'Enumeration time: {enumeration_seconds:.3f} s')
        print(f'Total execution time: {total_seconds:.3f} s')
        if args.json is not None:
            print(f'States exported to: {args.json}')
