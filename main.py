"""Futoshiki Blitz solver.

Reads a batch of Futoshiki puzzles and writes the solved grids.

Input (per file, or stdin):
    T
    For each puzzle: "N K", then N lines of N integers (0 = empty),
    then K lines "r1 c1 r2 c2" meaning grid[r1][c1] < grid[r2][c2].
Output: N lines of space-separated integers per puzzle.

If the input directory (MAKEFUN_INPUT_DIR, default /input) holds .in
files, each is solved into the matching .out file in the output
directory (MAKEFUN_OUTPUT_DIR, default /output). Otherwise the batch
is read from stdin and written to stdout.

Method: every cell keeps a bitmask domain (bit v-1 set = value v still
possible). Inequality chains first tighten each domain to
[longest chain ending here, N - longest chain starting here].
Propagation then repeats three rules to a fixed point: a solved cell
removes its value from row/column peers; for a < b, b loses every
value <= min(a) and a loses every value >= max(b); and a value that
fits in only one cell of a row or column (hidden single) is placed
there. Search branches on whichever is tighter: a value that fits in
only two (or, failing that, three) cells of some row or column, or
the smallest remaining cell domain (MRV), recursing on a copy of the
domain list.
"""

import sys
from os import environ, listdir, makedirs

# Lookup tables for domain masks (N <= 8, so masks fit in a byte):
# population count, smallest/largest value present, and the masks
# keeping values above/below a bound.
_POP = [i.bit_count() for i in range(256)]
_MIN = [(i & -i).bit_length() for i in range(256)]
_MAX = [i.bit_length() for i in range(256)]
_KEEP_GT = [~((1 << v) - 1) for v in range(10)]
_KEEP_LT = [(1 << (v - 1)) - 1 if v else 0 for v in range(10)]
_STR = [str(v) for v in range(10)]

# Per-N structure cache: N -> (peers, units, cell_units, full_mask)
_STRUCTURE = {}


def structure(n):
    cached = _STRUCTURE.get(n)
    if cached is not None:
        return cached
    peers = []
    cell_units = []
    for r in range(n):
        for c in range(n):
            cell_peers = [r * n + cc for cc in range(n) if cc != c]
            cell_peers += [rr * n + c for rr in range(n) if rr != r]
            peers.append(cell_peers)
            cell_units.append((1 << r) | (1 << (n + c)))
    units = [[r * n + c for c in range(n)] for r in range(n)]
    units += [[r * n + c for r in range(n)] for c in range(n)]
    cached = (peers, units, cell_units, (1 << n) - 1)
    _STRUCTURE[n] = cached
    return cached


def propagate(dom, stack, peers, units, cell_units, full, succ, pred):
    """Run all pruning rules to a fixed point. False if contradictory.

    Only rows/columns whose cells shrank since the last scan are
    rescanned for hidden singles; other units cannot have gained one.
    """
    in_stack = bytearray(len(dom))
    pending = 0  # bitmask of units to rescan for hidden singles
    for i in stack:
        in_stack[i] = 1
        pending |= cell_units[i]
    while True:
        while stack:
            i = stack.pop()
            in_stack[i] = 0
            d = dom[i]
            if d == 0:
                return False
            # i < s  =>  s > min(dom[i])
            keep = _KEEP_GT[_MIN[d]]
            for s in succ[i]:
                nd = dom[s] & keep
                if nd != dom[s]:
                    if nd == 0:
                        return False
                    dom[s] = nd
                    pending |= cell_units[s]
                    if not in_stack[s]:
                        in_stack[s] = 1
                        stack.append(s)
            # p < i  =>  p < max(dom[i])
            keep = _KEEP_LT[_MAX[d]]
            for p in pred[i]:
                nd = dom[p] & keep
                if nd != dom[p]:
                    if nd == 0:
                        return False
                    dom[p] = nd
                    pending |= cell_units[p]
                    if not in_stack[p]:
                        in_stack[p] = 1
                        stack.append(p)
            if d & (d - 1) == 0:  # solved: peers lose this value
                bit = ~d
                for p in peers[i]:
                    if dom[p] & d:
                        nd = dom[p] & bit
                        if nd == 0:
                            return False
                        dom[p] = nd
                        pending |= cell_units[p]
                        if not in_stack[p]:
                            in_stack[p] = 1
                            stack.append(p)
        if not pending:
            return True
        # Hidden singles in the units that changed: a value possible
        # in exactly one cell of the unit is placed there.
        scan = pending
        pending = 0
        while scan:
            ui = (scan & -scan).bit_length() - 1
            scan &= scan - 1
            unit = units[ui]
            once = 0
            twice = 0
            for i in unit:
                d = dom[i]
                twice |= once & d
                once |= d
            if once != full:  # some value has nowhere to go
                return False
            singles = once & ~twice
            while singles:
                bit = singles & -singles
                singles ^= bit
                for i in unit:
                    if dom[i] & bit:
                        if dom[i] != bit:
                            dom[i] = bit
                            pending |= cell_units[i]
                            if not in_stack[i]:
                                in_stack[i] = 1
                                stack.append(i)
                        break


def search(dom, peers, units, cell_units, full, succ, pred):
    """Backtracking over propagated domains; returns solved dom.

    Branching prefers placing a value that fits in only two cells of
    some row or column (three if no two exists and every cell domain
    is larger), which prunes far harder than branching on a cell
    alone; otherwise it branches on the smallest cell domain.
    """
    best = -1
    best_size = 99
    best_dom = 0
    for i, d in enumerate(dom):
        size = _POP[d]
        if 1 < size < best_size:
            best = i
            best_size = size
            best_dom = d
    if best < 0:
        return dom
    branch = None
    for unit in units:
        once = twice = thrice = fourth = 0
        for i in unit:
            d = dom[i]
            fourth |= thrice & d
            thrice |= twice & d
            twice |= once & d
            once |= d
        cand = twice & ~thrice  # values fitting in exactly two cells
        if not cand and best_size > 3:
            cand = thrice & ~fourth  # exactly three cells
        if cand:
            bit = cand & -cand
            branch = (bit, [i for i in unit if dom[i] & bit])
            break
    if branch:
        bit, cells = branch
        for i in cells:
            trial = dom.copy()
            trial[i] = bit
            if propagate(trial, [i], peers, units, cell_units, full, succ, pred):
                solved = search(trial, peers, units, cell_units, full, succ, pred)
                if solved is not None:
                    return solved
        return None
    d = best_dom
    while d:
        bit = d & -d
        d ^= bit
        trial = dom.copy()
        trial[best] = bit
        if propagate(trial, [best], peers, units, cell_units, full, succ, pred):
            solved = search(trial, peers, units, cell_units, full, succ, pred)
            if solved is not None:
                return solved
    return None


def solve_one(n, grid, cons):
    peers, units, cell_units, full = structure(n)
    m = n * n
    succ = [[] for _ in range(m)]
    pred = [[] for _ in range(m)]
    edges = list(dict.fromkeys(cons))
    for a, b in edges:
        succ[a].append(b)
        pred[b].append(a)
    # Longest inequality chains bound each cell's value range.
    lo = [1] * m
    hi = [n] * m
    for _ in range(m):  # longest chain has at most m-1 edges
        changed = False
        for a, b in edges:
            if lo[b] <= lo[a]:
                lo[b] = lo[a] + 1
                changed = True
            if hi[a] >= hi[b]:
                hi[a] = hi[b] - 1
                changed = True
        if not changed:
            break
    dom = []
    for i, v in enumerate(grid):
        mask = ((1 << hi[i]) - 1) ^ ((1 << (lo[i] - 1)) - 1)
        if v:
            mask &= 1 << (v - 1)
        dom.append(mask)
    if not propagate(dom, list(range(m)), peers, units, cell_units, full, succ, pred):
        return None
    return search(dom, peers, units, cell_units, full, succ, pred)


def solve_batch(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    pos = 1
    out = []
    for _ in range(nums[0]):
        n = nums[pos]
        k = nums[pos + 1]
        pos += 2
        grid = nums[pos:pos + n * n]
        pos += n * n
        cons = []
        for _ in range(k):
            r1, c1, r2, c2 = nums[pos:pos + 4]
            pos += 4
            cons.append((r1 * n + c1, r2 * n + c2))
        sol = solve_one(n, grid, cons)
        for r in range(n):
            base = r * n
            out.append(" ".join(_STR[_MAX[sol[base + c]]]
                                 for c in range(n)))
    return "\n".join(out) + "\n" if out else ""


def main():
    in_dir = environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = [name for name in listdir(in_dir) if name.endswith(".in")]
    except OSError:
        names = []
    if names:
        makedirs(out_dir, exist_ok=True)
        for name in sorted(names):
            with open(in_dir + "/" + name, "rb") as f:
                data = f.read()
            with open(out_dir + "/" + name[:-3] + ".out", "w") as f:
                f.write(solve_batch(data))
    else:
        sys.stdout.write(solve_batch(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
