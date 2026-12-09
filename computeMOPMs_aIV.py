"""Parallel enumeration of metrizable ordinal proximity measures (MOPMs).

Algorithm IV distributes independent depth-first search subtrees among worker
processes, using the essential comparison hyperplanes and exact rational
witness checks from Algorithm III (computeMOPMs_aIII.py).
Completed partitions are checkpointed and can be resumed.

Requirements: Python 3.9+, NumPy, SciPy; computeMOPMs_aIII.py in the same folder.
Install: python -m pip install numpy scipy

Usage:
    python computeMOPMs_aIV.py --g 6 --workers 8 --prefix-depth 6 --verbose 1
    python computeMOPMs_aIV.py --g 7 --workers 24 --prefix-depth 12 --output results_g7 --verbose 1
    python computeMOPMs_aIV.py --g 5 --workers 4 --prefix-depth 3 --json states_g5.json

--verbose 0: no console output (default).
--verbose 1: prefix progress, completed partitions, LP statistics, and times.
--json FILE: optionally export numbered states, certified integer weights,
             and strictly upper-triangular ranking vectors by rows.
             This may require substantial disk space for large g.
--output DIR: checkpoint directory, reused when resuming the same configuration.

Note: LP feasibility is numerical; accepted witnesses are checked exactly,
whereas numerical rejections are not exact infeasibility certificates.
"""

import os
for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'

import argparse
import json
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from fractions import Fraction
from pathlib import Path
from time import perf_counter

from computeMOPMs_aIII import (
    essential_hyperplanes, evaluate, exact_sign, solve_witness,
    interpolate_zero, verify_witness, certified_integer_weights, ranking_vector,
)


def extend(hyperplanes, index, signs, weights):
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
            candidate = solve_witness(hyperplanes[:index+1], signs+(sign,), dim)
            if candidate is not None:
                witnesses[sign] = candidate
    else:
        lp_calls += 1
        opposite = -current_sign
        candidate = solve_witness(hyperplanes[:index+1], signs+(opposite,), dim)
        if candidate is not None:
            witnesses[opposite] = candidate
            zero = interpolate_zero(normal, weights, candidate)
            if not verify_witness(hyperplanes[:index+1], signs+(0,), zero):
                raise ArithmeticError('An interpolated witness failed exact certification.')
            witnesses[0] = zero
            lp_avoided += 1
        else:
            lp_calls += 1
            zero = solve_witness(hyperplanes[:index+1], signs+(0,), dim)
            if zero is not None:
                witnesses[0] = zero
    return [(signs+(s,), witnesses[s]) for s in (-1, 0, 1)
            if s in witnesses], lp_calls, lp_avoided


def generate_partitions(hyperplanes, g, depth, verbose=0):
    """Build feasible prefixes for independent parallel subtrees."""
    states = [((), tuple(Fraction(1, g-1) for _ in range(g-1)))]
    lp_calls = lp_avoided = 0
    for index in range(depth):
        next_states = []
        for signs, weights in states:
            branches, calls, avoided = extend(hyperplanes, index, signs, weights)
            lp_calls += calls
            lp_avoided += avoided
            next_states.extend(branches)
        states = next_states
        if verbose >= 1:
            print(f'Prefix {index+1}/{depth} | partitions={len(states):,} | '
                  f'LP calls={lp_calls:,} | LP avoided={lp_avoided:,}', flush=True)
    return states, lp_calls, lp_avoided


def count_subtree(task):
    """Enumerate one subtree using DFS, optionally streaming leaf states."""
    partition, hyperplanes, signs, weights, g, states_dir = task
    started = perf_counter()
    stack = [(len(signs), signs, weights)]
    leaves = lp_calls = lp_avoided = visited = 0
    stream = None
    provisional = final_path = None
    try:
        if states_dir is not None:
            final_path = Path(states_dir) / f'states_{partition:06d}.jsonl'
            provisional = final_path.with_suffix('.jsonl.tmp')
            stream = provisional.open('w', encoding='utf-8')
        while stack:
            index, current_signs, current_weights = stack.pop()
            visited += 1
            if index == len(hyperplanes):
                leaves += 1
                if stream is not None:
                    integers = certified_integer_weights(
                        hyperplanes, current_signs, current_weights)
                    state = {'integer_weights': list(integers),
                             'ranking_vector': ranking_vector(g, integers)}
                    stream.write(json.dumps(state, separators=(',', ':')) + '\n')
                continue
            branches, calls, avoided = extend(
                hyperplanes, index, current_signs, current_weights)
            lp_calls += calls
            lp_avoided += avoided
            stack.extend((index+1, s, x) for s, x in branches)
    finally:
        if stream is not None:
            stream.close()
    if provisional is not None:
        provisional.replace(final_path)
    return {'partition': partition, 'patterns': leaves, 'lp_calls': lp_calls,
            'lp_avoided': lp_avoided, 'visited_states': visited,
            'worker_seconds': perf_counter()-started}


def write_json_atomic(path, data):
    provisional = path.with_suffix(path.suffix + '.tmp')
    with provisional.open('w', encoding='utf-8') as stream:
        json.dump(data, stream, indent=2)
    provisional.replace(path)


def export_states(path, g, hyperplane_count, partition_results, directory,
                  lp_calls, lp_avoided, enumeration_seconds):
    """Merge partition JSONL files into one numbered JSON without loading them."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    provisional = path.with_suffix(path.suffix + '.tmp')
    count = 0
    with provisional.open('w', encoding='utf-8') as stream:
        stream.write('{\n')
        stream.write(f'  "granularity": {g},\n')
        stream.write(f'  "essential_hyperplanes": {hyperplane_count},\n')
        stream.write(f'  "mopm_count": {sum(r["patterns"] for r in partition_results)},\n')
        stream.write(f'  "lp_calls": {lp_calls},\n')
        stream.write(f'  "lp_avoided": {lp_avoided},\n')
        stream.write(f'  "enumeration_time_seconds": {enumeration_seconds:.6f},\n')
        stream.write('  "states": [\n')
        for result in sorted(partition_results, key=lambda r: r['partition']):
            source = directory / f'states_{result["partition"]:06d}.jsonl'
            with source.open('r', encoding='utf-8') as records:
                for line in records:
                    state = json.loads(line)
                    count += 1
                    state = {'state_number': count, **state}
                    if count > 1:
                        stream.write(',\n')
                    stream.write('    ' + json.dumps(state, separators=(',', ':')))
        stream.write('\n  ]\n}\n')
    if count != sum(r['patterns'] for r in partition_results):
        provisional.unlink(missing_ok=True)
        raise RuntimeError('State export count does not match completed partitions.')
    provisional.replace(path)


def main():
    parser = argparse.ArgumentParser(description='Parallel enumeration of metrizable OPMs (Algorithm IV).')
    parser.add_argument('--g', type=int, required=True, help='Granularity (g >= 2).')
    parser.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2)//2),
                        help='Number of parallel worker processes.')
    parser.add_argument('--prefix-depth', type=int, default=10,
                        help='Number of initial hyperplanes used to create partitions.')
    parser.add_argument('--output', type=Path, default=None,
                        help='Checkpoint directory (default: results_g<G>).')
    parser.add_argument('--verbose', type=int, choices=[0, 1], default=0,
                        help='0=silent (default), 1=progress and summary.')
    parser.add_argument('--json', type=Path, metavar='FILE', default=None,
                        help='Optional full MOPM state export (may use substantial disk space).')
    args = parser.parse_args()
    if args.g < 2 or args.workers < 1 or args.prefix_depth < 0:
        parser.error('Require g >= 2, workers >= 1, and prefix-depth >= 0.')

    started = perf_counter()
    hyperplanes = essential_hyperplanes(args.g)
    depth = min(args.prefix_depth, len(hyperplanes))
    directory = args.output or Path(f'results_g{args.g}')
    directory.mkdir(parents=True, exist_ok=True)
    states_dir = directory / 'state_partitions' if args.json is not None else None
    if states_dir is not None:
        states_dir.mkdir(parents=True, exist_ok=True)
    configuration = {'g': args.g, 'hyperplanes': len(hyperplanes),
                     'prefix_depth': depth, 'export_states': args.json is not None,
                     'algorithm_version': 2}
    config_path = directory / 'config.json'
    if config_path.exists():
        if json.loads(config_path.read_text(encoding='utf-8')) != configuration:
            parser.error('Checkpoint configuration differs. Use a new --output directory.')
    else:
        write_json_atomic(config_path, configuration)

    if args.verbose:
        print(f'g={args.g}: {len(hyperplanes)} essential hyperplanes, '
              f'{args.workers} workers, prefix depth={depth}', flush=True)
    prefix_start = perf_counter()
    prefixes, prefix_lp, prefix_avoided = generate_partitions(
        hyperplanes, args.g, depth, args.verbose)
    prefix_seconds = perf_counter()-prefix_start

    completed = {}
    pending = []
    for index, (signs, weights) in enumerate(prefixes):
        checkpoint = directory / f'partition_{index:06d}.json'
        if checkpoint.exists():
            if states_dir is None or (states_dir / f'states_{index:06d}.jsonl').exists():
                completed[index] = json.loads(checkpoint.read_text(encoding='utf-8'))
                continue
        pending.append((index, hyperplanes, signs, weights, args.g, states_dir))
    resumed = len(completed)
    if args.verbose:
        print(f'Partitions={len(prefixes):,} | cached={resumed:,} | '
              f'pending={len(pending):,}', flush=True)

    parallel_start = perf_counter()
    if pending:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            tasks = iter(pending)
            futures = {}
            for _ in range(min(len(pending), 2*args.workers)):
                task = next(tasks)
                futures[pool.submit(count_subtree, task)] = task[0]
            while futures:
                done, _ = wait(futures, return_when=FIRST_COMPLETED)
                for future in done:
                    index = futures.pop(future)
                    result = future.result()
                    write_json_atomic(directory / f'partition_{index:06d}.json', result)
                    completed[index] = result
                    if args.verbose:
                        print(f'Completed {len(completed):,}/{len(prefixes):,} | '
                              f'MOPMs={sum(r["patterns"] for r in completed.values()):,} | '
                              f'subtree LP={sum(r["lp_calls"] for r in completed.values()):,}',
                              flush=True)
                    task = next(tasks, None)
                    if task is not None:
                        futures[pool.submit(count_subtree, task)] = task[0]
    parallel_seconds = perf_counter()-parallel_start
    results = list(completed.values())
    lp_calls = prefix_lp + sum(r['lp_calls'] for r in results)
    lp_avoided = prefix_avoided + sum(r['lp_avoided'] for r in results)
    mopms = sum(r['patterns'] for r in results)
    enumeration_seconds = perf_counter()-started
    if args.json is not None:
        export_states(args.json, args.g, len(hyperplanes), results, states_dir,
                      lp_calls, lp_avoided, enumeration_seconds)
    total_seconds = perf_counter()-started
    statistics = {'granularity': args.g, 'essential_hyperplanes': len(hyperplanes),
                  'workers': args.workers, 'prefix_depth': depth, 'partitions': len(prefixes),
                  'cached_partitions': resumed, 'mopm_count': mopms,
                  'lp_calls': lp_calls, 'lp_avoided': lp_avoided,
                  'prefix_seconds': prefix_seconds, 'parallel_seconds': parallel_seconds,
                  'enumeration_seconds': enumeration_seconds,
                  'total_execution_seconds': total_seconds,
                  'sum_worker_seconds': sum(r['worker_seconds'] for r in results)}
    write_json_atomic(directory / 'run_summary.json', statistics)
    if args.verbose:
        print(f'\ng={args.g}: MOPMs={mopms:,} | LP calls={lp_calls:,} | '
              f'LP avoided={lp_avoided:,}')
        print(f'Prefix time: {prefix_seconds:.3f} s')
        print(f'Parallel phase: {parallel_seconds:.3f} s')
        print(f'Enumeration time: {enumeration_seconds:.3f} s')
        print(f'Total execution time: {total_seconds:.3f} s')
        print(f'Checkpoints: {directory.resolve()}')
        if args.json is not None:
            print(f'States exported to: {args.json}')


if __name__ == '__main__':
    main()
