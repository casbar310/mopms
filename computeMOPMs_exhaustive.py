"""Bounded exhaustive enumeration of metrizable ordinal proximity measures (MOPMs).

This script examines positive integer weight vectors in [1, B]^(g-1),
retains primitive vectors, and stores one representative of each ranking pattern.
The result is a lower bound unless the chosen B is known to be sufficient.

Recommended for small granularities (g=4, g=5) and moderate bounds B.
Requires: Python 3.9+ (standard library only).

Usage:
    python computeMOPMs_exhaustive.py --g 4 --B 10 --verbose 1
    python computeMOPMs_exhaustive.py --g 5 --B 16 --json states_g5.json
    python computeMOPMs_exhaustive.py --g 6 --B 25 --json states_g5.json
    
--verbose 0: no console output (default).
--verbose 1: show progress, counts, and execution times.
--json FILE: export numbered states with primitive integer weights and ranking vectors.
"""

import argparse
import json
from functools import reduce
from itertools import product
from math import gcd
from pathlib import Path
from time import perf_counter

def distances_and_ranking(weights):
    g = len(weights) + 1
    prefixes = [0]
    for weight in weights:
        prefixes.append(prefixes[-1] + weight)

    distances = tuple(
        prefixes[j] - prefixes[i]
        for i in range(g)
        for j in range(i + 1, g)
    )
    ranks = {
        value: index + 2
        for index, value in enumerate(sorted(set(distances)))
    }
    ranking = tuple(ranks[distance] for distance in distances)
    return distances, ranking


def format_duration(seconds):
    seconds = int(max(0, seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f'{hours:02d}:{minutes:02d}:{seconds:02d}'

def enumerate_mopms(g, bound, verbose=0, every=100_000):
    if g < 2:
        raise ValueError('Granularity must satisfy g >= 2.')
    if bound < 1:
        raise ValueError('The integer weight bound must satisfy B >= 1.')
    if every < 1:
        raise ValueError('Progress interval must be >= 1.')

    total_vectors = bound ** (g - 1)
    representatives = {}
    primitive_vectors = 0
    examined_vectors = 0
    start_time = perf_counter()

    if verbose >= 1:
        print(f'Granularity: g={g}; integer weight bound: B={bound}', flush=True)
        print(f'Expected weight vectors: {total_vectors:,}', flush=True)

    for weights in product(range(1, bound + 1), repeat=g - 1):
        examined_vectors += 1

        if reduce(gcd, weights) == 1:
            primitive_vectors += 1
            _, ranking = distances_and_ranking(weights)
            previous = representatives.get(ranking)
            priority = (max(weights), sum(weights), weights)
            if previous is None or priority < (max(previous), sum(previous), previous):
                representatives[ranking] = weights

        if verbose >= 1 and (examined_vectors % every == 0 or examined_vectors == total_vectors):
            elapsed = perf_counter() - start_time
            speed = examined_vectors / elapsed if elapsed > 0 else 0
            remaining = (total_vectors - examined_vectors) / speed if speed > 0 else 0
            percentage = 100 * examined_vectors / total_vectors
            print(
                f'MOPMs found: {len(representatives):,} | '
                f'Progress: {percentage:6.2f}% | '
                f'Vectors: {examined_vectors:,}/{total_vectors:,} | '
                f'Primitive: {primitive_vectors:,} | '
                f'Speed: {speed:,.0f} vectors/s | '
                f'Elapsed: {format_duration(elapsed)} | '
                f'Estimated remaining: {format_duration(remaining)}',
                flush=True,
            )

    enumeration_seconds = perf_counter() - start_time
    statistics = {
        'granularity': g,
        'weight_bound': bound,
        'mopm_count': len(representatives),
        'examined_vectors': examined_vectors,
        'primitive_vectors': primitive_vectors,
        'enumeration_time_seconds': round(enumeration_seconds, 6),
    }
    return representatives, statistics

def export_states_json(path, representatives, statistics):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as stream:
        stream.write('{\n')
        for key, value in statistics.items():
            stream.write(f'  {json.dumps(key)}: {json.dumps(value)},\n')
        stream.write('  "states": [\n')
        total = len(representatives)
        for number, (ranking, weights) in enumerate(sorted(representatives.items()), start=1):
            _, verification = distances_and_ranking(weights)
            if ranking != verification or reduce(gcd, weights) != 1:
                raise ArithmeticError('Integer weights do not reproduce the ranking vector.')
            state = {
                'state_number': number,
                'integer_weights': list(weights),
                'ranking_vector': list(ranking),
            }
            stream.write('    ' + json.dumps(state))
            stream.write(',\n' if number < total else '\n')
        stream.write('  ]\n}\n')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Bounded exhaustive MOPM enumeration (Algorithm V).')
    parser.add_argument('--g', type=int, required=True, help='Granularity (g >= 2).')
    parser.add_argument('--B', type=int, required=True, help='Maximum positive integer weight (B >= 1).')
    parser.add_argument('--verbose', type=int, choices=[0, 1], default=0,
                        help='Output level: 0=silent (default), 1=progress and summary.')
    parser.add_argument('--every', type=int, default=100_000,
                        help='Report progress every N examined vectors (default: 100000).')
    parser.add_argument('--json', type=Path, metavar='FILE', default=None,
                        help='Export numbered states and ranking vectors as JSON.')
    args = parser.parse_args()
    if args.g < 2 or args.B < 1 or args.every < 1:
        parser.error('Arguments must satisfy g >= 2, B >= 1, and every >= 1.')

    start_time = perf_counter()
    representatives, statistics = enumerate_mopms(args.g, args.B, args.verbose, args.every)
    if args.json is not None:
        export_states_json(args.json, representatives, statistics)
    total_seconds = perf_counter() - start_time

    if args.verbose >= 1:
        print(f'\ng={args.g}, B={args.B}: MOPMs={statistics["mopm_count"]:,}, '
              f'vectors examined={statistics["examined_vectors"]:,}, '
              f'primitive vectors={statistics["primitive_vectors"]:,}')
        print(f'Enumeration time: {statistics["enumeration_time_seconds"]:.3f} s')
        print(f'Total execution time: {total_seconds:.3f} s')
        if args.json is not None:
            print(f'States exported to JSON: {args.json}')

