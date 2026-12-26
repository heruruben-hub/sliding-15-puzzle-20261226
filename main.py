#!/usr/bin/env python3
"""Exact fastest solver for the 4x4 sliding 15-puzzle.

Reads the single file in /input (1 to 14 boards back to back, four lines
of four integers per board, 0 is the blank) and writes one line per board
to the matching file in /output: the fewest single-tile slides that solve
the board.

Method: A* search guided by additive (disjoint) pattern databases.
Two partitions of the 15 tiles into three groups of five are used; for
each group a precomputed table (table.txt, built by build_tables.py)
gives the fewest slides of that group's tiles that bring them home,
minimised over the blank cell.  Summed over a partition this never
exceeds the true number of slides, so the larger of the two partition
sums is an admissible heuristic and A* returns a proven optimum: the
goal is accepted only when it is taken from the frontier with the
smallest f = g + h, and boards are reopened whenever a shorter path to
them is found (the heuristic is admissible but not consistent).

The frontier is kept in buckets indexed by (f, g) -- deepest board first
within one f, which minimises expansions among boards tied at the
optimal f -- instead of a heap.  A board is one 64-bit integer, one
nibble per cell.  The Manhattan total and the table indices are updated
incrementally per slide: sliding a tile changes exactly one group index
in each partition.  The tables store corrections
(value - Manhattan sum) // 2, so a partition's heuristic is
manhattan_total + 2 * (sum of its three corrections); see
build_tables.py for how the tables were made.
"""

import base64
import os
import zlib

PARTITIONS = (
    ((1, 2, 5, 6, 3), (4, 8, 7, 12, 11), (13, 14, 15, 9, 10)),
    ((1, 2, 3, 4, 5), (6, 7, 8, 9, 10), (11, 12, 13, 14, 15)),
)
GROUP_SIZE = 16 ** 5

# MANHATTAN[tile * 16 + cell]: distance from cell to the tile's home cell.
MANHATTAN = [
    abs(cell // 4 - (tile - 1) // 4) + abs(cell % 4 - (tile - 1) % 4)
    for tile in range(16) for cell in range(16)
]

# NEIGHBOURS[blank]: (neighbour cell, its nibble shift, blank - neighbour)
# for each cell the blank can swap with.
NEIGHBOURS = []
for _cell in range(16):
    _r, _c = divmod(_cell, 4)
    _ns = []
    if _r > 0:
        _ns.append((_cell - 4, 4 * (_cell - 4), 4))
    if _r < 3:
        _ns.append((_cell + 4, 4 * (_cell + 4), -4))
    if _c > 0:
        _ns.append((_cell - 1, 4 * (_cell - 1), 1))
    if _c < 3:
        _ns.append((_cell + 1, 4 * (_cell + 1), -1))
    NEIGHBOURS.append(tuple(_ns))
NEIGHBOURS = tuple(NEIGHBOURS)

# TILE_INFO[tile]: (shift0, place0, offset0, shift1, place1, offset1) --
# where the tile's group index lives in each partition's packed index
# (three 20-bit fields), the base-16 place of the tile inside its group
# index, and the group's offset into the partition's table bytes.
TILE_INFO = [None] * 16
for _tile in range(1, 16):
    _info = []
    for _groups in PARTITIONS:
        for _g, _tiles in enumerate(_groups):
            if _tile in _tiles:
                _info.append((20 * _g, 16 ** _tiles.index(_tile),
                              _g * GROUP_SIZE))
    TILE_INFO[_tile] = (_info[0][0], _info[0][1], _info[0][2],
                        _info[1][0], _info[1][1], _info[1][2])

GOAL = sum((i + 1) << (4 * i) for i in range(15))


def load_tables():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "table.txt")
    with open(path, "rb") as fh:
        # table.txt is one long base64 line; strip any whitespace
        # (including the trailing newline) before decoding.
        encoded = b"".join(fh.read().split())
        raw = zlib.decompress(base64.b64decode(encoded))
    half = 3 * GROUP_SIZE
    return raw[:half], raw[half:]


def solve(board_tiles, table0, table1):
    """Fewest slides solving one board (list of 16 ints, 0 is the blank)."""
    board = 0
    pos = [0] * 16
    for i, tile in enumerate(board_tiles):
        board |= tile << (4 * i)
        pos[tile] = i
    blank = pos[0]
    manhattan = sum(MANHATTAN[tile * 16 + pos[tile]]
                    for tile in range(1, 16))
    packed = [0, 0]
    correction = [0, 0]
    tables = (table0, table1)
    for p, groups in enumerate(PARTITIONS):
        for g, tiles in enumerate(groups):
            idx = 0
            for k, tile in enumerate(tiles):
                idx += pos[tile] * (16 ** k)
            packed[p] |= idx << (20 * g)
            correction[p] += tables[p][g * GROUP_SIZE + idx]
    h = manhattan + 2 * max(correction)

    # Frontier buckets[f][g]: stack of
    # (board, blank, previous blank, manhattan, correction0, correction1,
    #  packed index0, packed index1).  Sized generously for the boards of
    # this bounty (answers of at most 60); grown on demand if ever needed.
    buckets = [[[] for _ in range(80)] for _ in range(128)]
    max_g = [-1] * 128
    buckets[h][0].append((board, blank, -1, manhattan,
                          correction[0], correction[1],
                          packed[0], packed[1]))
    max_g[h] = 0
    best_g = {board: 0}
    cur_f = h

    neighbours = NEIGHBOURS
    tile_info = TILE_INFO
    manh = MANHATTAN
    while True:
        while max_g[cur_f] < 0:
            cur_f += 1
        g = max_g[cur_f]
        stack = buckets[cur_f][g]
        if not stack:
            max_g[cur_f] = g - 1
            continue
        board, blank, prev, manhattan, corr0, corr1, pack0, pack1 = \
            stack.pop()
        if best_g[board] < g:
            continue  # stale entry; a shorter path was already expanded
        if board == GOAL:
            return g
        ng = g + 1
        shift_blank = 4 * blank
        for nb, shift_nb, delta in neighbours[blank]:
            if nb == prev:
                continue  # sliding straight back can never help
            tile = (board >> shift_nb) & 15
            child = board ^ (tile << shift_blank) ^ (tile << shift_nb)
            known = best_g.get(child)
            if known is not None and known <= ng:
                continue
            n_manhattan = (manhattan + manh[tile * 16 + blank]
                           - manh[tile * 16 + nb])
            sh0, place0, off0, sh1, place1, off1 = tile_info[tile]
            old0 = (pack0 >> sh0) & 1048575
            diff0 = delta * place0
            new0 = old0 + diff0
            n_corr0 = corr0 - table0[off0 + old0] + table0[off0 + new0]
            old1 = (pack1 >> sh1) & 1048575
            diff1 = delta * place1
            new1 = old1 + diff1
            n_corr1 = corr1 - table1[off1 + old1] + table1[off1 + new1]
            corr_max = n_corr0 if n_corr0 > n_corr1 else n_corr1
            nf = ng + n_manhattan + 2 * corr_max
            if nf >= len(buckets) or ng >= 80:
                # Outside the expected range: grow the bucket arrays.
                while nf >= len(buckets):
                    buckets.append([[] for _ in range(80)])
                    max_g.append(-1)
                if ng >= 80:
                    for row in buckets:
                        row.extend([] for _ in range(ng - 79))
            best_g[child] = ng
            buckets[nf][ng].append(
                (child, nb, blank, n_manhattan, n_corr0, n_corr1,
                 pack0 + (diff0 << sh0), pack1 + (diff1 << sh1)))
            if ng > max_g[nf]:
                max_g[nf] = ng
            if nf < cur_f:
                cur_f = nf


def main():
    table0, table1 = load_tables()
    names = [name for name in os.listdir("/input") if name.endswith(".in")]
    names.sort()
    name = names[0]
    with open(os.path.join("/input", name), "r", encoding="utf-8") as fh:
        numbers = [int(word) for word in fh.read().split()]
    answers = []
    for start in range(0, len(numbers), 16):
        answers.append(str(solve(numbers[start:start + 16],
                                 table0, table1)))
    os.makedirs("/output", exist_ok=True)
    out_name = name[:-3] + ".out"
    with open(os.path.join("/output", out_name), "w",
              encoding="utf-8") as fh:
        fh.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
