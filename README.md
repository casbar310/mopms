# OPM and MOPM enumeration — supplementary code

These scripts implement the enumeration methods described in the manuscript: Ordinal proximity measures: Structural characterization, metrizability and enumeration by Silvia Prieto-Herráez, J. Manuel Cascón, Rocío de Andrés Calle, Universidad de Salamanca, SPAIN.


## Files

| Script | Description |
| --- | --- |
| `countOPMs.py` | Exact counting of OPMs by two independent methods. |
| `computeMOPMs.py` | Sequential incremental sign enumeration using essential hyperplanes, witness reuse and convex interpolation. |
| `computeMOPMs_parallel.py` | Parallel depth-first sign enumeration with independent prefix subproblems and checkpoints. |
| `computeMOPMs_exhaustive.py` | Independent bounded exhaustive search over positive integer weights. |

## Requirements

Python 3.9 or later. Install the LP dependencies with:

```bash
python -m pip install numpy scipy
```

The counting and bounded exhaustive scripts use only the standard library.
Keep both LP enumeration scripts in the same directory: the parallel script imports the sequential extension routine.

## Usage

```bash
python countOPMs.py
python computeMOPMs.py --g 5 --verbose 1
python computeMOPMs.py --g 5 --epsilon-tol 0.0001 --verbose 1 --json states_g5.json
python computeMOPMs_parallel.py --g 6 --workers 8 --prefix-depth 6 --verbose 1 --output results_g6
python computeMOPMs_parallel.py --g 7 --workers 24 --prefix-depth 12 --epsilon-tol 0.001 --verbose 1 --output results_g7
python computeMOPMs_exhaustive.py --g 5 --B 10 --verbose 1
```

## Numerical precision

Both LP scripts use HiGHS to maximize the common margin and accept a newly solved LP branch only if its computed optimal margin is strictly greater than `epsilon_tol`. The default is **0.001**. Set a different finite, strictly positive threshold at the command line with `--epsilon-tol VALUE` (or `--epsilon_tol VALUE`), using a decimal point.

A successful LP with `0 < epsilon* <= epsilon_tol` is rejected and produces a warning on standard error, including the margin, threshold and sign prefix, even with `--verbose 0`. A zero (or nonpositive) margin or a solver infeasibility report is treated as an ordinary numerical rejection without a warning. Unexpected solver failures stop the computation rather than silently discarding branches.

This threshold is applied to LP acceptance, not to branches already realized by an exactly verified rational witness or obtained by exact convex interpolation. These branches require no LP. Accepted LP witnesses are reconstructed as rational vectors and checked for strict positivity and exact signs; a failed check raises an error. Thus the retained witnesses certify realizability, but numerical rejections do not certify completeness. The conservative threshold may reject genuinely realizable branches with small positive margins. A run with warnings should be investigated and, if appropriate, repeated with a smaller threshold.

`--verbose 1` prints the threshold and warning count in the final summary. Both LP JSON exports include `epsilon_tol` and `numerical_warnings`. The parallel `run_summary.json` includes the warning total (prefix construction plus completed partitions), including restored checkpoint counts. The exhaustive integer search is independent of this threshold and gives a lower bound unless its bound B is known to be sufficient.

## Parallel execution and recovery

Use `--workers P` and `--prefix-depth Q` to configure the parallel search. `--output DIR` sets the checkpoint directory; the default is `results_g<G>`. Repeat the same command to resume completed partitions. Do not run simultaneous jobs in the same checkpoint directory. A change to the threshold, granularity, ordered normals, prefix depth or export mode requires a new output directory.  Worker count may be changed when resuming.

`--json FILE` exports numbered states, primitive positive integer weights and ranking vectors. Full state export may require substantial disk space. `--verbose 0` suppresses progress and summaries, but not numerical warnings. Use `python SCRIPT.py --help` for complete options.
