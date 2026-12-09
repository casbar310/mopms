
"""
Exact enumeration of ordinal proximity measures (OPMs).

This script computes the number of OPMs for granularities g = n + 1,
using two independent exact methods:

1. Direct enumeration based on the strict order polynomial Q_n(m)
   and the inclusion-exclusion formula.
2. Recursive computation of the distribution a_{n,k} using the
   binomial recurrence.

Here, a_{n,k} denotes the number of OPMs with exactly k distinct
ordinal levels, and N(n) = sum_k a_{n,k} is the total number of OPMs
for granularity g = n + 1.

All computations use exact rational arithmetic (Fraction), avoiding
floating-point rounding errors.

For each n = 1, ..., 10, the script verifies that both methods
produce identical distributions and displays:
    - The granularity g = n + 1.
    - The number a_{n,k} of OPMs for each number of levels k.
    - The total number N(n) of OPMs.

Requirements:
    Python 3.8 or later (standard library only).

Execution:
    python countOPM.py

No additional packages are required.
"""

from fractions import Fraction
from math import comb

def strict_order_polynomial(n, m):
    value = Fraction(1)
    for r in range(1, n + 1):
        for s in range(r, n + 1):
            value *= Fraction(2 * m + 2 - r - s, r + s)
    return value


def direct_distribution(n):
    p = n * (n + 1) // 2
    result = {}
    for k in range(n, p + 1):
        a = sum((-1)**(k-j) * comb(k, j) * strict_order_polynomial(n, j)
                for j in range(k+1))
        assert a.denominator == 1
        result[k] = int(a)
    return result


def recurrent_distribution(n):
    a = [Fraction(1)]  # a_{0,0}=1
    for degree in range(1, n + 1):
        for i in range(1, degree+1):
            b = [Fraction(0)] * (len(a)+1)
            for k in range(len(b)):
                current = a[k] if k < len(a) else 0
                previous = a[k-1] if k > 0 else 0
                b[k] = ((2*k+2-degree-i)*current + 2*k*previous)/(degree+i)
            a = b
    return {k: int(v) for k,v in enumerate(a) if v != 0}


if __name__ == '__main__':
    
    for n in range(1, 10):
        a = direct_distribution(n)
        b = recurrent_distribution(n)
        assert a == b

        print(f"\n{'=' * 60}")
        print(f"n = {n}, g = {n + 1}")
        print(f"{'=' * 60}")

        for k in sorted(a):
            print(f"  a[{k}] = {a[k]:,}")

        total = sum(a.values())
        print(f"\n  Total OPMs para g = {n + 1}: {total:,}")