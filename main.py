import os


def max_clique(adj, n):
    # adj: adjacency bitmasks of the graph whose clique we want (the
    # complement of the input graph).  Bitset branch and bound: a greedy
    # colouring of the candidate set bounds every branch, because a
    # clique meets each colour class in at most one vertex.
    full = (1 << n) - 1

    # Two greedy cliques (lowest-index first, then highest-index first;
    # vertices arrive ordered by increasing degree in the input graph,
    # so the first pass prefers high-degree vertices here) give an
    # initial lower bound that prunes most of the search.
    best = 0
    cand = full
    while cand:
        lsb = cand & -cand
        best += 1
        cand &= adj[lsb.bit_length() - 1]
    size = 0
    cand = full
    while cand:
        size += 1
        cand &= adj[cand.bit_length() - 1]
    if size > best:
        best = size

    def expand(depth, cand, best):
        # Colour-sort the candidates.  Each entry packs a vertex with
        # its colour (vertex in the low 6 bits); colours are
        # non-decreasing along the list, so depth + colour bounds any
        # clique that takes that entry next with earlier ones removed.
        order = []
        append = order.append
        colour = 0
        uncoloured = cand
        while uncoloured:
            colour += 1
            packed_colour = colour << 6
            avail = uncoloured
            while avail:
                lsb = avail & -avail
                v = lsb.bit_length() - 1
                append(v | packed_colour)
                uncoloured ^= lsb
                avail ^= lsb
                avail &= ~adj[v]
        for i in range(len(order) - 1, -1, -1):
            entry = order[i]
            if depth + (entry >> 6) <= best:
                break
            v = entry & 63
            new_cand = cand & adj[v]
            if new_cand:
                found = expand(depth + 1, new_cand, best)
                if found > best:
                    best = found
            elif depth + 1 > best:
                best = depth + 1
            cand ^= 1 << v
        return best

    return expand(0, full, best)


def cover_size(n, adj):
    # adj: adjacency bitmasks of the input graph.  The answer is
    # n - (size of a maximum independent set), and a maximum independent
    # set is a maximum clique of the complement graph.  Independent
    # sets add over connected components, so split first.
    if n == 0:
        return 0
    remaining = (1 << n) - 1
    independent = 0
    while remaining:
        # Grow one connected component by flood fill on bitmasks.
        lsb = remaining & -remaining
        comp = lsb
        frontier = lsb
        while frontier:
            nxt = 0
            f = frontier
            while f:
                b = f & -f
                nxt |= adj[b.bit_length() - 1]
                f ^= b
            frontier = nxt & remaining & ~comp
            comp |= frontier
        remaining &= ~comp

        verts = []
        c = comp
        while c:
            b = c & -c
            verts.append(b.bit_length() - 1)
            c ^= b
        k = len(verts)
        if k == 1:
            independent += 1
            continue

        # Order vertices by increasing degree in the input graph
        # (decreasing degree in the complement); the colouring bound
        # is much tighter in that order on sparse graphs.
        verts.sort(key=lambda v: (adj[v] & comp).bit_count())
        full = (1 << k) - 1
        if verts == list(range(k)):
            comp_adj = [full ^ (1 << i) ^ adj[i] for i in range(k)]
        else:
            pos = {v: i for i, v in enumerate(verts)}
            comp_adj = [0] * k
            for i, v in enumerate(verts):
                neighbours = adj[v] & comp
                non_neighbours = comp ^ (1 << v) ^ neighbours
                # Build the complement mask by iterating over whichever
                # side is smaller: non-neighbours directly, or
                # neighbours and then complementing the result.
                if non_neighbours.bit_count() <= neighbours.bit_count():
                    mask = 0
                    rest = non_neighbours
                    while rest:
                        b = rest & -rest
                        mask |= 1 << pos[b.bit_length() - 1]
                        rest ^= b
                    comp_adj[i] = mask
                else:
                    mask = 0
                    rest = neighbours
                    while rest:
                        b = rest & -rest
                        mask |= 1 << pos[b.bit_length() - 1]
                        rest ^= b
                    comp_adj[i] = full ^ (1 << i) ^ mask
        independent += max_clique(comp_adj, k)
    return n - independent


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = os.listdir(input_dir)[0]
    with open(os.path.join(input_dir, name), "rb") as fh:
        data = fh.read()
    nums = list(map(int, data.split()))
    out = []
    idx = 1
    for _ in range(nums[0]):
        n = nums[idx]
        m = nums[idx + 1]
        idx += 2
        adj = [0] * n
        end = idx + 2 * m
        while idx < end:
            u = nums[idx]
            v = nums[idx + 1]
            idx += 2
            adj[u] |= 1 << v
            adj[v] |= 1 << u
        out.append(str(cover_size(n, adj)))
    os.makedirs(output_dir, exist_ok=True)
    stem = name[:-3] if name.endswith(".in") else name
    with open(os.path.join(output_dir, stem + ".out"), "w") as fh:
        fh.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
