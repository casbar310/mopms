OPM AND MOPM ENUMERATION — SUPPLEMENTARY CODE
==============================================

These Python scripts reproduce the OPM counts and implement the MOPM enumeration methods described in the manuscript: Ordinal proximity measures: Structural characterization, metrizability and enumeration by Silvia Prieto-Herráez, J. Manuel Cascón, Rocío de Andrés Calle, Universidad de Salamanca, SPAIN.

FILES
-----
countOPMs.py                 Exact counting of OPMs (two independent methods).
computeMOPMs_aI.py           Algorithm I: baseline LP enumeration.
computeMOPMs_aII.py          Algorithm II: essential hyperplanes and witness reuse.
computeMOPMs_aIII.py         Algorithm III: convex interpolation.
computeMOPMs_aIV.py          Algorithm IV: parallel DFS with checkpoints.
computeMOPMs_exhaustive.py   Bounded exhaustive search over integer weights.

REQUIREMENTS
------------
Python 3.9 or later.
Install the LP dependencies with:
    python -m pip install numpy scipy

countOPMs.py and computeMOPMs_exhaustive.py use only the Python standard library.
Algorithm IV imports computeMOPMs_aIII.py; keep both scripts in the same folder.

BASIC USAGE
-----------
Run the following commands from the folder containing the scripts:

    python countOPMs.py
    python computeMOPMs_aI.py --g 4 --verbose 1
    python computeMOPMs_aII.py --g 4 --verbose 1
    python computeMOPMs_aIII.py --g 4 --verbose 1
    python computeMOPMs_aIV.py --g 5 --workers 4 --prefix-depth 3 --verbose 1
    python computeMOPMs_exhaustive.py --g 5 --B 10 --verbose 1

For scripts that support it, --json FILE exports states; Algorithm IV also
supports --output DIR for checkpoints. Larger granularities may require
substantial computation time and memory.

For full command-line options and methodological details, consult the
header of each script or run: python SCRIPT.py --help
