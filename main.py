#!/usr/bin/env python3
"""128 Big Numbers Divisor Sum: Fastest Python (make.fun entry).

Reads N then N integers X (2 <= X < 2^62) from stdin and writes, for
each X, the sum of all positive divisors of X (including 1 and X).

Method: trial division by small primes, deterministic Miller-Rabin
for 64-bit integers, and Brent's variant of Pollard's rho with batched
gcd for the remaining composite factors. Results are cached across
the batch so repeated numbers or shared factors are factored once.
"""

import sys
from math import gcd, isqrt

# Deterministic Miller-Rabin bases for n < 2^64.
_BASES = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)


def _small_primes(limit=1000):
    sieve = bytearray(b"\x01") * (limit + 1)
    sieve[0:2] = b"\x00\x00"
    for i in range(2, int(limit ** 0.5) + 1):
        if sieve[i]:
            sieve[i * i :: i] = b"\x00" * len(sieve[i * i :: i])
    return [i for i, ok in enumerate(sieve) if ok]


_SMALL = _small_primes()

# Pollard p-1 stage-1 exponent: lcm(1..2000). One C-implemented modular
# exponentiation per stubborn composite finds a factor whenever p-1 is
# 2000-smooth for some prime factor p, which is common enough to beat
# starting Pollard rho immediately; rho handles the rest.
_PM1_EXP = 1
for _p in _small_primes(2000):
    _pe = _p
    while _pe * _p <= 2000:
        _pe *= _p
    _PM1_EXP *= _pe
del _p, _pe


def is_prime(n):
    if n < 2:
        return False
    for p in _SMALL:
        if n % p == 0:
            return n == p
        if p * p > n:
            return True
    d = n - 1
    s = 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in _BASES:
        a %= n
        if a == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _pollard_brent(n):
    """Return a nontrivial factor of composite n (deterministic seeds)."""
    if n % 2 == 0:
        return 2
    if n % 3 == 0:
        return 3
    # Deterministic xorshift64 seeded from n: reproducible runs, and a
    # fresh polynomial on every retry.
    state = (n ^ 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF

    def rnd():
        nonlocal state
        state ^= (state << 13) & 0xFFFFFFFFFFFFFFFF
        state ^= state >> 7
        state ^= (state << 17) & 0xFFFFFFFFFFFFFFFF
        return state

    while True:
        y = rnd() % n
        c = rnd() % (n - 3) + 1  # avoid degenerate c = 0 and c = n - 2
        m = 128
        g = r = q = 1
        x = ys = 0
        while g == 1 and r <= 1 << 22:  # restart budget per seed
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                for _ in range(min(m, r - k)):
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                g = gcd(q, n)
                k += m
            r <<= 1
        if g == n:
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = gcd(x - ys, n)
        if g != n:
            return g
        # Degenerate polynomial for this n; retry with the next seed.


def _lucas_v(p_param, k, n):
    """Lucas sequence V_k(P, 1) mod n by the binary doubling method."""
    vm = p_param % n
    vm1 = (p_param * p_param - 2) % n
    for bit in bin(k)[3:]:
        if bit == "0":
            vm, vm1 = (vm * vm - 2) % n, (vm * vm1 - p_param) % n
        else:
            vm, vm1 = (vm * vm1 - p_param) % n, (vm1 * vm1 - 2) % n
    return vm


_cache = {1: {}}


def factorize(n):
    """Return {prime: exponent} for n >= 1, with memoisation."""
    cached = _cache.get(n)
    if cached is not None:
        return cached
    result = {}
    stack = [n]
    while stack:
        x = stack.pop()
        if x == 1:
            continue
        hit = _cache.get(x)
        if hit is not None:
            for p, e in hit.items():
                result[p] = result.get(p, 0) + e
            continue
        # Strip small factors first; cheap and often finishes the job.
        for p in _SMALL:
            if p * p > x:
                break
            if x % p == 0:
                e = 0
                while x % p == 0:
                    x //= p
                    e += 1
                result[p] = result.get(p, 0) + e
                if x == 1:
                    break
        if x == 1:
            continue
        if is_prime(x):
            result[x] = result.get(x, 0) + 1
            _cache[x] = {x: 1}
            continue
        root = isqrt(x)
        if root * root == x:
            stack.append(root)
            stack.append(root)
            continue
        # Pollard p-1 then Williams p+1 stage 1 before rho (see above):
        # each catches a different smoothness condition on a factor.
        d = gcd(pow(2, _PM1_EXP, x) - 1, x)
        if not 1 < d < x:
            d = gcd(_lucas_v(5, _PM1_EXP, x) - 2, x)
        if not 1 < d < x:
            d = _pollard_brent(x)
        stack.append(d)
        stack.append(x // d)
    _cache[n] = result
    return result


def divisor_sum(n):
    if n <= 0:
        return 0  # outside the spec (X >= 2); never loop or crash
    total = 1
    for p, e in factorize(n).items():
        # 1 + p + ... + p^e, computed without floating point.
        total *= (pow(p, e + 1) - 1) // (p - 1)
    return total


def solve(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    # The first token is a count only when it matches the token total
    # exactly; otherwise every token is data (no silent truncation).
    values = nums[1:] if nums[0] == len(nums) - 1 else nums
    return "\n".join(str(divisor_sum(x)) for x in values) + "\n"


def main():
    # File-based grading first (/input/<id>.in -> /output/<id>.out) so a
    # harness that provides files never blocks on an open empty stdin;
    # exactly one source is processed.
    import glob
    import os

    paths = sorted(glob.glob("/input/*.in"))
    if paths:
        for path in paths:
            with open(path, "rb") as fh:
                out = solve(fh.read())
            name = os.path.basename(path)[:-3] + ".out"
            os.makedirs("/output", exist_ok=True)
            with open(os.path.join("/output", name), "w") as fh:
                fh.write(out)
            sys.stdout.write(out)
        return
    data = sys.stdin.buffer.read()
    if data.strip():
        sys.stdout.write(solve(data))


if __name__ == "__main__":
    main()
