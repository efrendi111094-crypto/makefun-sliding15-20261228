#!/usr/bin/env python3
"""Exact solver for the 4x4 sliding 15-puzzle: fewest moves per board.

Method: A* search guided by additive (disjoint) pattern databases.
The 15 tiles are split three ways into three groups of five.  For each
group a precomputed table (table.txt) holds, for every placement of the
group's five tiles (and, in the first two divisions, the blank), the
fewest moves of those five tiles needed to bring them home while the
other tiles are ignored, minus the group's Manhattan distance, halved
(the excess is always even).  The third division's tables keep the
minimum over blank placements.  The sum over the three disjoint
groups of one division is a lower bound on the moves still needed,
because every move slides exactly one tile and is therefore charged
to exactly one group; the largest of the three divisions' sums is the
A* heuristic.  The bound never overshoots, so the first time A*
reaches the solved board the number of moves made is provably the
fewest possible.

Input: the single .in file in $MAKEFUN_INPUT_DIR (default /input),
holding 1 to 14 boards back to back, four lines of four numbers each.
Output: the matching .out file in $MAKEFUN_OUTPUT_DIR (default
/output), one line per board with its fewest-move count.
"""

import base64
import heapq
import lzma
import os
import sys

# Three divisions of the tiles into three disjoint groups of five.
# Divisions 0 and 1 use full pattern tables (blank placement matters);
# division 2 uses blank-min tables.
DIVISIONS = (
    ((1, 5, 9, 13, 2), (6, 10, 14, 3, 7), (11, 15, 4, 8, 12)),
    ((1, 2, 5, 6, 9), (3, 4, 7, 8, 12), (10, 11, 13, 14, 15)),
    ((1, 2, 3, 4, 5), (6, 7, 8, 9, 10), (11, 12, 13, 14, 15)),
)

# (cell, bit shift) pairs beside each cell: where the blank can go.
NEIGHBORS = []
for _cell in range(16):
    _row, _col = divmod(_cell, 4)
    _ns = []
    if _row > 0:
        _ns.append(_cell - 4)
    if _row < 3:
        _ns.append(_cell + 4)
    if _col > 0:
        _ns.append(_cell - 1)
    if _col < 3:
        _ns.append(_cell + 1)
    NEIGHBORS.append(tuple((nb, 4 * nb) for nb in _ns))
NEIGHBORS = tuple(NEIGHBORS)

# MD[tile][cell]: Manhattan distance from cell to the tile's home cell.
MD = [[0] * 16 for _ in range(16)]
for _tile in range(1, 16):
    for _cell in range(16):
        MD[_tile][_cell] = (abs((_tile - 1) // 4 - _cell // 4)
                           + abs((_tile - 1) % 4 - _cell % 4))

# MD_DELTA[(tile << 8) | (a << 4) | b]: change in the tile's Manhattan
# distance when it slides from cell b into cell a.
MD_DELTA = [0] * 4096
for _tile in range(16):
    for _a in range(16):
        for _b in range(16):
            MD_DELTA[(_tile << 8) | (_a << 4) | _b] = (
                MD[_tile][_a] - MD[_tile][_b])

# Solved board packed four bits per cell: cell i holds tile i + 1,
# cell 15 holds the blank.
GOAL = 0
for _i in range(15):
    GOAL |= (_i + 1) << (4 * _i)

# Popcount and low-bit masks for rank computation.
POP = bytes(i.bit_count() for i in range(65536))
LOW = tuple((1 << i) - 1 for i in range(16))


def load_tables():
    """Read table.txt beside this file: nine base64/lzma blocks in
    division-major order.  Blocks 0-5 are 4-bit-packed full pattern
    tables indexed by the rank of (the group's five tile cells, the
    blank cell); blocks 6-8 are byte tables indexed by the rank of
    the five tile cells alone."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        'table.txt')
    blocks = []
    current = []
    with open(path, 'r', encoding='ascii') as handle:
        for line in handle:
            line = line.strip()
            if line.startswith('#'):
                if current:
                    blocks.append(''.join(current))
                    current = []
            elif line:
                current.append(line)
    if current:
        blocks.append(''.join(current))
    return [lzma.decompress(base64.b64decode(block)) for block in blocks]


def rank6(a, b, c, d, e, f):
    """Rank of the 6-permutation (a, b, c, d, e, f) of distinct cells
    0..15, matching the order the full tables were built in."""
    used = 1 << a
    idx = a * 360360
    idx += (b - POP[used & LOW[b]]) * 24024
    used |= 1 << b
    idx += (c - POP[used & LOW[c]]) * 1716
    used |= 1 << c
    idx += (d - POP[used & LOW[d]]) * 132
    used |= 1 << d
    idx += (e - POP[used & LOW[e]]) * 11
    used |= 1 << e
    idx += f - POP[used & LOW[f]]
    return idx


def rank5(a, b, c, d, e):
    """Rank of the 5-permutation (a, b, c, d, e) of distinct cells,
    matching the order the blank-min tables were built in."""
    used = 1 << a
    idx = a * 32760
    idx += (b - POP[used & LOW[b]]) * 2184
    used |= 1 << b
    idx += (c - POP[used & LOW[c]]) * 156
    used |= 1 << c
    idx += (d - POP[used & LOW[d]]) * 12
    used |= 1 << d
    idx += e - POP[used & LOW[e]]
    return idx


class Solver:
    """A* over board states with the three-division PDB heuristic.

    A node is stored as a tuple (board, pos, exc, hs): board packs the
    tiles four bits per cell; pos is a bytearray of length 16 giving
    each tile's cell (pos[0] is the blank); exc packs the nine table
    entries behind the heuristic (3 bits each) and hs the three
    division sums (7 bits each), so a child's heuristic is a small
    delta update of its parent's: sliding one tile changes only that
    tile's group in each division.  Moves made (g) ride in the heap
    key.
    """

    def __init__(self, tables):
        # Per division and tile: the table, group tiles, and exc shift
        # of the group that tile belongs to.
        self.tab = []
        self.tiles = []
        self.exc_shift = []
        for d in range(3):
            tab = [None] * 16
            tiles = [None] * 16
            exc_shift = [0] * 16
            for g, group in enumerate(DIVISIONS[d]):
                for tile in group:
                    tab[tile] = tables[d * 3 + g]
                    tiles[tile] = group
                    exc_shift[tile] = 3 * (d * 3 + g)
            self.tab.append(tab)
            self.tiles.append(tiles)
            self.exc_shift.append(exc_shift)
        self.tables = tables

    def solve(self, cells):
        """Fewest moves solving one board given as 16 tile numbers in
        row-major order."""
        pos = [0] * 16
        board = 0
        for cell, tile in enumerate(cells):
            pos[tile] = cell
            board |= tile << (4 * cell)
        blank = pos[0]
        if board == GOAL:
            return 0

        exc = 0
        hs = [0, 0, 0]
        for d in range(3):
            total = 0
            for g, group in enumerate(DIVISIONS[d]):
                md = 0
                for tile in group:
                    md += MD[tile][pos[tile]]
                if d < 2:
                    idx = rank6(pos[group[0]], pos[group[1]],
                                pos[group[2]], pos[group[3]],
                                pos[group[4]], blank)
                    table = self.tables[d * 3 + g]
                    entry = (table[idx >> 1] >> ((idx & 1) << 2)) & 15
                else:
                    idx = rank5(pos[group[0]], pos[group[1]],
                                pos[group[2]], pos[group[3]],
                                pos[group[4]])
                    entry = self.tables[d * 3 + g][idx]
                exc |= entry << (3 * (d * 3 + g))
                total += md + 2 * entry
            hs[d] = total
        hs_packed = hs[0] | (hs[1] << 7) | (hs[2] << 14)

        nodes = [(board, bytearray(pos), exc, hs_packed)]
        # Heap keys are single ints: f, then deeper g first, then the
        # node index.  Deeper-first tie-breaking reaches the goal with
        # far fewer expansions at the same f.
        heap = [(max(hs) << 40) | (127 << 33)]
        seen = {board: 0}
        push = heapq.heappush
        pop = heapq.heappop
        tab0, tiles0, shift0 = self.tab[0], self.tiles[0], self.exc_shift[0]
        tab1, tiles1, shift1 = self.tab[1], self.tiles[1], self.exc_shift[1]
        tab2, tiles2, shift2 = self.tab[2], self.tiles[2], self.exc_shift[2]
        neighbors = NEIGHBORS
        md_delta = MD_DELTA
        popcount = POP
        low = LOW
        seen_get = seen.get
        nodes_append = nodes.append
        next_nid = 1

        while heap:
            key = pop(heap)
            board, pos, exc, hs_packed = nodes[key & 8589934591]
            g = 127 - ((key >> 33) & 127)
            if seen_get(board, -1) < g:
                continue
            if board == GOAL:
                return g
            blank = pos[0]
            ng = g + 1
            blank_shift = 4 * blank
            key_base = (ng << 40) | ((127 - ng) << 33)
            for nb, nb_shift in neighbors[blank]:
                tile = (board >> nb_shift) & 15
                nboard = board ^ (tile << blank_shift) ^ (tile << nb_shift)
                old = seen_get(nboard)
                if old is not None and old <= ng:
                    continue
                seen[nboard] = ng
                npos = bytearray(pos)
                npos[tile] = blank
                npos[0] = nb
                md_change = md_delta[(tile << 8) | (blank << 4) | nb]

                # Division 0 (full table): update the tile's group.
                group = tiles0[tile]
                a = npos[group[0]]
                b = npos[group[1]]
                c = npos[group[2]]
                dd = npos[group[3]]
                e5 = npos[group[4]]
                used = 1 << a
                idx = a * 360360
                idx += (b - popcount[used & low[b]]) * 24024
                used |= 1 << b
                idx += (c - popcount[used & low[c]]) * 1716
                used |= 1 << c
                idx += (dd - popcount[used & low[dd]]) * 132
                used |= 1 << dd
                idx += (e5 - popcount[used & low[e5]]) * 11
                used |= 1 << e5
                idx += nb - popcount[used & low[nb]]
                table = tab0[tile]
                entry = (table[idx >> 1] >> ((idx & 1) << 2)) & 15
                shift = shift0[tile]
                d_entry = entry - ((exc >> shift) & 7)
                delta0 = md_change + 2 * d_entry
                nexc = exc + (d_entry << shift)

                # Division 1 (full table): same update.
                group = tiles1[tile]
                a = npos[group[0]]
                b = npos[group[1]]
                c = npos[group[2]]
                dd = npos[group[3]]
                e5 = npos[group[4]]
                used = 1 << a
                idx = a * 360360
                idx += (b - popcount[used & low[b]]) * 24024
                used |= 1 << b
                idx += (c - popcount[used & low[c]]) * 1716
                used |= 1 << c
                idx += (dd - popcount[used & low[dd]]) * 132
                used |= 1 << dd
                idx += (e5 - popcount[used & low[e5]]) * 11
                used |= 1 << e5
                idx += nb - popcount[used & low[nb]]
                table = tab1[tile]
                entry = (table[idx >> 1] >> ((idx & 1) << 2)) & 15
                shift = shift1[tile]
                d_entry = entry - ((exc >> shift) & 7)
                delta1 = md_change + 2 * d_entry
                nexc += d_entry << shift

                # Division 2 (blank-min table): rank of tiles only.
                group = tiles2[tile]
                a = npos[group[0]]
                b = npos[group[1]]
                c = npos[group[2]]
                dd = npos[group[3]]
                e5 = npos[group[4]]
                used = 1 << a
                idx = a * 32760
                idx += (b - popcount[used & low[b]]) * 2184
                used |= 1 << b
                idx += (c - popcount[used & low[c]]) * 156
                used |= 1 << c
                idx += (dd - popcount[used & low[dd]]) * 12
                used |= 1 << dd
                idx += e5 - popcount[used & low[e5]]
                entry = tab2[tile][idx]
                shift = shift2[tile]
                d_entry = entry - ((exc >> shift) & 7)
                delta2 = md_change + 2 * d_entry
                nexc += d_entry << shift

                nhs = hs_packed + delta0 + (delta1 << 7) + (delta2 << 14)
                h0 = nhs & 127
                h1 = (nhs >> 7) & 127
                h2 = nhs >> 14
                h = h0 if h0 > h1 else h1
                if h2 > h:
                    h = h2
                nodes_append((nboard, npos, nexc, nhs))
                push(heap, key_base + (h << 40) + next_nid)
                next_nid += 1
        raise ValueError('unsolvable board')


def main():
    input_dir = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    output_dir = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    names = [name for name in os.listdir(input_dir)
             if name.endswith('.in')]
    if len(names) != 1:
        raise ValueError('expected exactly one .in file, got %r' % names)
    name = names[0]
    with open(os.path.join(input_dir, name), 'r', encoding='ascii') as fh:
        numbers = [int(token) for token in fh.read().split()]
    if len(numbers) % 16 != 0:
        raise ValueError('input is not a whole number of boards')
    solver = Solver(load_tables())
    answers = []
    for start in range(0, len(numbers), 16):
        answers.append(str(solver.solve(numbers[start:start + 16])))
    out_name = name[:-3] + '.out'
    with open(os.path.join(output_dir, out_name), 'w',
              encoding='ascii', newline='\n') as fh:
        fh.write('\n'.join(answers) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
