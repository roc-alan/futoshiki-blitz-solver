import sys
import os
import glob

sys.setrecursionlimit(10000)


def solve_one(n, grid, cons):
    # Inequality bounds from longest chains: lo[i] <= value <= hi[i]
    cells = n * n
    succ = [[] for _ in range(cells)]
    pred = [[] for _ in range(cells)]
    for a, b in cons:  # value[a] < value[b]
        succ[a].append(b)
        pred[b].append(a)

    lo = [1] * cells
    hi = [n] * cells
    # Relax bounds (graph is a DAG for valid puzzles; n passes are plenty)
    for _ in range(cells):
        changed = False
        for a, b in cons:
            if lo[b] < lo[a] + 1:
                lo[b] = lo[a] + 1
                changed = True
            if hi[a] > hi[b] - 1:
                hi[a] = hi[b] - 1
                changed = True
        if not changed:
            break

    row_mask = [0] * n
    col_mask = [0] * n
    flat = [0] * cells
    empties = []
    for r in range(n):
        for c in range(n):
            v = grid[r][c]
            i = r * n + c
            flat[i] = v
            if v:
                bit = 1 << v
                row_mask[r] |= bit
                col_mask[c] |= bit
            else:
                empties.append(i)

    full = (1 << (n + 1)) - 2  # bits 1..n

    # Candidate mask per empty cell from bounds
    bound_mask = []
    for i in range(cells):
        m = 0
        for v in range(lo[i], hi[i] + 1):
            m |= 1 << v
        bound_mask.append(m)

    def candidates(i):
        r, c = divmod(i, n)
        m = full & ~row_mask[r] & ~col_mask[c] & bound_mask[i]
        # Inequality against assigned neighbours
        for p in pred[i]:  # flat[p] < v
            pv = flat[p]
            if pv:
                m &= ~((1 << (pv + 1)) - 1)
        for s in succ[i]:  # v < flat[s]
            sv = flat[s]
            if sv:
                m &= (1 << sv) - 1
        return m

    def search(remaining):
        if not remaining:
            return True
        # MRV: pick the empty cell with fewest candidates
        best_idx = -1
        best_mask = 0
        best_count = 100
        for idx, i in enumerate(remaining):
            m = candidates(i)
            cnt = m.bit_count()
            if cnt == 0:
                return False
            if cnt < best_count:
                best_count = cnt
                best_idx = idx
                best_mask = m
                if cnt == 1:
                    break
        i = remaining[best_idx]
        r, c = divmod(i, n)
        rest = remaining[:best_idx] + remaining[best_idx + 1:]
        m = best_mask
        while m:
            bit = m & -m
            m ^= bit
            v = bit.bit_length() - 1
            flat[i] = v
            row_mask[r] |= bit
            col_mask[c] |= bit
            if search(rest):
                return True
            row_mask[r] &= ~bit
            col_mask[c] &= ~bit
            flat[i] = 0
        return False

    search(empties)
    return [flat[r * n:(r + 1) * n] for r in range(n)]


def solve_text(text):
    data = list(map(int, text.split()))
    if not data:
        return ""
    pos = 0
    t = data[pos]
    pos += 1
    out_lines = []
    for _ in range(t):
        n = data[pos]
        k = data[pos + 1]
        pos += 2
        grid = []
        for _ in range(n):
            grid.append(data[pos:pos + n])
            pos += n
        cons = []
        for _ in range(k):
            r1, c1, r2, c2 = data[pos:pos + 4]
            pos += 4
            cons.append((r1 * n + c1, r2 * n + c2))
        solved = solve_one(n, grid, cons)
        for row in solved:
            out_lines.append(" ".join(map(str, row)))
    return "\n".join(out_lines) + "\n"


def main():
    in_files = sorted(glob.glob("/input/*.in"))
    if in_files:
        os.makedirs("/output", exist_ok=True)
        for path in in_files:
            with open(path) as f:
                result = solve_text(f.read())
            name = os.path.splitext(os.path.basename(path))[0]
            with open(os.path.join("/output", name + ".out"), "w") as f:
                f.write(result)
    else:
        sys.stdout.write(solve_text(sys.stdin.read()))


if __name__ == "__main__":
    main()
