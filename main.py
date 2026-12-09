# 0/1 Knapsack Blitz — branch-and-bound variant (v2)
# Entry: main.py, Python 3.13, standard library only.
# Reads the batch from /input/<id>.in, writes answers to /output/<id>.out.
# Primary method: branch and bound (items sorted by value density, DFS with
# a fractional-knapsack upper bound and a greedy lower bound). Capacity DP is
# only a fallback for cases where the search tree would explode.
#
# v2 revision over v1 (same answers on every test):
# - iterative explicit stack instead of recursion (no call overhead per node);
# - the bound is computed from prefix sums of weights/values with bisect,
#   O(log n) per node instead of a linear scan;
# - the bound is the exact integer floor of the fractional bound, which is a
#   valid upper bound (the optimum is an integer) and one tighter than v1's
#   +1 slack; the greedy fill inside the bound also updates the incumbent;
# - the node budget is 3000: a case B&B cannot finish in 3000 nodes is one
#   the fallback answers faster, so B&B fails fast instead of burning time;
# - B&B runs only for n <= 40; with more items the cheapest DP is provably
#   faster, and every such case meets a DP bound (or is all-fit).

import os
import sys
from bisect import bisect_right

NODE_BUDGET = 3000


def capacity_dp(items, W):
    dp = [0] * (W + 1)
    for w, v in items:
        for c in range(W, w - 1, -1):
            nv = dp[c - w] + v
            if nv > dp[c]:
                dp[c] = nv
    return dp[W]


def value_dp(items, W):
    total_v = 0
    for _, v in items:
        total_v += v
    INF = 10 ** 30
    dp = [INF] * (total_v + 1)
    dp[0] = 0
    for w, v in items:
        for s in range(total_v - v, -1, -1):
            nw = dp[s] + w
            if nw < dp[s + v]:
                dp[s + v] = nw
    best = 0
    for s in range(total_v + 1):
        if dp[s] <= W:
            best = s
    return best


def meet_in_the_middle(items, W):
    n = len(items)
    half = n // 2
    left = items[:half]
    right = items[half:]
    subs = [(0, 0)]
    for w, v in right:
        # List comprehension first: it snapshots subs; extend() over a
        # generator that reads subs would also iterate the items it appends
        # (multiples of one item) and blow up memory.
        subs = subs + [(sw + w, sv + v) for sw, sv in subs if sw + w <= W]
    subs.sort()
    fw = []
    fv = []
    best_v = -1
    for sw, sv in subs:
        if sv > best_v:
            fw.append(sw)
            fv.append(sv)
            best_v = sv
    ans = 0
    lsubs = [(0, 0)]
    for w, v in left:
        # Same snapshot rule as above: build the new list, then rebind.
        lsubs = lsubs + [(sw + w, sv + v) for sw, sv in lsubs if sw + w <= W]
    for sw, sv in lsubs:
        rem = W - sw
        j = bisect_right(fw, rem) - 1
        if j >= 0 and sv + fv[j] > ans:
            ans = sv + fv[j]
    return ans


def branch_and_bound(items, W, budget):
    # Sort by value density, descending; ties by value, descending.
    items = sorted(items, key=lambda t: (-t[1] / t[0], -t[1]))
    n = len(items)
    ws = [w for w, _ in items]
    vs = [v for _, v in items]
    # Prefix sums in density order: PW[k] / PV[k] cover items[0:k].
    PW = [0] * (n + 1)
    PV = [0] * (n + 1)
    for i in range(n):
        PW[i + 1] = PW[i] + ws[i]
        PV[i + 1] = PV[i] + vs[i]
    best = 0
    nodes = 0
    exhausted = False
    stack = [(0, W, 0)]
    while stack:
        i, rem, val = stack.pop()
        nodes += 1
        if nodes > budget:
            exhausted = True
            break
        if i == n:
            if val > best:
                best = val
            continue
        # Fractional-knapsack bound from i, via the prefix sums: take whole
        # items i..j-1 (bisect finds j), then a fraction of item j. The
        # whole-fill value is feasible, so it raises the incumbent; the
        # fractional term uses exact integer floor, a valid upper bound
        # because the optimum is an integer.
        j = bisect_right(PW, PW[i] + rem, i, n + 1) - 1
        whole = PV[j] - PV[i]
        if val + whole > best:
            best = val + whole
        if j == n:
            continue
        leftover = rem - (PW[j] - PW[i])
        bound = val + whole + (vs[j] * leftover) // ws[j]
        if bound <= best:
            continue
        if ws[i] <= rem:
            stack.append((i + 1, rem, val))
            stack.append((i + 1, rem - ws[i], val + vs[i]))
        else:
            stack.append((i + 1, rem, val))
    return best, exhausted


def solve_one(N, W, items):
    # Only items that can ever be taken matter: weight at most W, value > 0
    # (a value-0 item never changes the maximum).
    usable = [(w, v) for (w, v) in items if w <= W and v > 0]
    n = len(usable)
    if n == 0 or W == 0:
        return 0
    total_w = 0
    total_v = 0
    for w, v in usable:
        total_w += w
        total_v += v
    if total_w <= W:
        return total_v
    if n > 40:
        # The search tree would explode with this many items: fall back to
        # the cheapest exact DP the case's bound allows.
        if n * W <= 2_000_000:
            return capacity_dp(usable, W)
        if n * total_v <= 2_000_000:
            return value_dp(usable, W)
        return capacity_dp(usable, W)
    ans, exhausted = branch_and_bound(usable, W, NODE_BUDGET)
    if not exhausted:
        return ans
    if n * W <= 2_000_000:
        return capacity_dp(usable, W)
    if n * total_v <= 2_000_000:
        return value_dp(usable, W)
    if n <= 32:
        return meet_in_the_middle(usable, W)
    return capacity_dp(usable, W)


def main():
    # Grading mode (no arguments): read /input/<id>.in, write /output/<id>.out.
    # Local testing may pass the input and output file paths as argv[1]/argv[2].
    if len(sys.argv) > 2:
        in_path, out_path = sys.argv[1], sys.argv[2]
    else:
        names = sorted(os.listdir('/input'))
        in_path = os.path.join('/input', names[0])
        out_path = os.path.join('/output', os.path.splitext(names[0])[0] + '.out')
        os.makedirs('/output', exist_ok=True)
    with open(in_path, 'r') as f:
        data = list(map(int, f.read().split()))
    t = data[0]
    idx = 1
    out = []
    for _ in range(t):
        N, W = data[idx], data[idx + 1]
        idx += 2
        items = [(data[idx + 2 * k], data[idx + 2 * k + 1]) for k in range(N)]
        idx += 2 * N
        out.append(str(solve_one(N, W, items)))
    with open(out_path, 'w') as f:
        f.write('\n'.join(out))
        if out:
            f.write('\n')


if __name__ == '__main__':
    main()
