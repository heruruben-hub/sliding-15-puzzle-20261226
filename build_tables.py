#!/usr/bin/env python3
"""Build the additive (disjoint) pattern-database tables used by main.py.

Two partitions of the 15 tiles into three disjoint groups of five:

    corners: (1, 2, 5, 6, 3) (4, 8, 7, 12, 11) (13, 14, 15, 9, 10)
    bands:   (1, 2, 3, 4, 5) (6, 7, 8, 9, 10)  (11, 12, 13, 14, 15)

For one group, the abstract state is (blank position, positions of the
group's five tiles); every other tile is a don't-care.  A slide of a group
tile costs 1 and a slide of any other tile costs 0 (it only moves the
blank).  A 0-1 BFS from all goal states (group tiles home, blank on any
other cell) gives, for every abstract state, the fewest group-tile slides
that bring the group home.  Because each real slide moves exactly one
tile, which belongs to exactly one group of a partition, the sum of the
three group values of a partition never exceeds the true number of
slides: it is an admissible heuristic, and main.py uses the larger of the
two partitions' sums.

Storage: the blank position is dropped by taking, for each placement of
the five group tiles, the minimum value over all blank cells (a slightly
weaker but much smaller table).  A placement is indexed by one base-16
digit per tile position (16**5 entries, one byte each; placements whose
digits collide are unreachable and stored as 0).  What is stored is not
the value itself but the correction (value - Manhattan sum of the group
tiles) // 2: the value and the Manhattan sum always have the same parity
(each group slide flips the parity of the Manhattan sum), so the
correction is a small non-negative integer and the tables deflate well.
main.py reconstructs a partition's heuristic as

    manhattan_total + 2 * (correction_0 + correction_1 + correction_2)

with the Manhattan total maintained incrementally during the search.

The six group tables (corners first, then bands) are concatenated,
deflate-compressed and base64-encoded into table.txt as a single long
base64 line (plus one trailing newline), plain text so the repository
stays source-only.

Usage:
    python3 build_tables.py            # build all six groups, then pack
    python3 build_tables.py <0..5>     # build one group to table-part-<n>.bin
    python3 build_tables.py pack       # pack table-part-0..5.bin into table.txt

Building one group takes a few seconds; the six groups are independent
and can run in parallel.  This script only documents how table.txt was
made; the grader runs main.py alone.
"""

import base64
import sys
import zlib
from collections import deque

PARTITIONS = (
    ((1, 2, 5, 6, 3), (4, 8, 7, 12, 11), (13, 14, 15, 9, 10)),
    ((1, 2, 3, 4, 5), (6, 7, 8, 9, 10), (11, 12, 13, 14, 15)),
)
GROUPS = PARTITIONS[0] + PARTITIONS[1]
TABLE_SIZE = 16 ** 5

# Neighbour cells of each of the 16 cells (up/down/left/right, no wrap).
NEIGHBOURS = []
for _cell in range(16):
    _r, _c = divmod(_cell, 4)
    _ns = []
    if _r > 0:
        _ns.append(_cell - 4)
    if _r < 3:
        _ns.append(_cell + 4)
    if _c > 0:
        _ns.append(_cell - 1)
    if _c < 3:
        _ns.append(_cell + 1)
    NEIGHBOURS.append(tuple(_ns))
NEIGHBOURS = tuple(NEIGHBOURS)

# MANHATTAN[tile][cell]: distance from cell to the tile's home cell.
MANHATTAN = [
    [abs(cell // 4 - (tile - 1) // 4) + abs(cell % 4 - (tile - 1) % 4)
     for cell in range(16)]
    for tile in range(16)
]


def group_values(tiles):
    """Blank-free group values: one byte per placement of the five tiles.

    Index digit k (base 16) is the cell of tiles[k].  Computed by a 0-1
    BFS over (blank, tile positions) -- blank in digit 0, tiles in digits
    1..5 -- followed by a minimum over the blank digit.
    """
    dist = bytearray(b"\xff" * (16 ** 6))
    queue = deque()
    homes = [tile - 1 for tile in tiles]
    base = 0
    for k, home in enumerate(homes):
        base |= home << (4 * (k + 1))
    for blank in range(16):
        if blank in homes:
            continue
        idx = base | blank
        dist[idx] = 0
        queue.append(idx)

    neighbours = NEIGHBOURS
    pop = queue.popleft
    push = queue.append
    push_left = queue.appendleft
    while queue:
        idx = pop()
        d = dist[idx]
        blank = idx & 15
        p1 = (idx >> 4) & 15
        p2 = (idx >> 8) & 15
        p3 = (idx >> 12) & 15
        p4 = (idx >> 16) & 15
        p5 = (idx >> 20) & 15
        for nb in neighbours[blank]:
            if nb == p1:
                nidx = idx + (blank - nb) * 16 + (nb - blank)
                nd = d + 1
            elif nb == p2:
                nidx = idx + (blank - nb) * 256 + (nb - blank)
                nd = d + 1
            elif nb == p3:
                nidx = idx + (blank - nb) * 4096 + (nb - blank)
                nd = d + 1
            elif nb == p4:
                nidx = idx + (blank - nb) * 65536 + (nb - blank)
                nd = d + 1
            elif nb == p5:
                nidx = idx + (blank - nb) * 1048576 + (nb - blank)
                nd = d + 1
            else:
                # Sliding a non-group tile: only the blank digit moves.
                nidx = idx + (nb - blank)
                nd = d
            if nd < dist[nidx]:
                dist[nidx] = nd
                if nd == d:
                    push_left(nidx)
                else:
                    push(nidx)

    # Drop the blank: for each tile placement keep the minimum over blank
    # cells.  Slicing by blank digit gives one array per blank cell;
    # placements where a tile sits on the blank cell are impossible and
    # are poisoned with 255 so they never win the minimum.
    slices = []
    for blank in range(16):
        column = bytearray(dist[blank::16])
        for k in range(5):
            step = 16 ** (k + 1)
            block = 16 ** k
            for start in range(blank * block, TABLE_SIZE, step):
                column[start:start + block] = b"\xff" * block
        slices.append(bytes(column))
    return bytes(map(min, *slices))


def correction_table(tiles):
    """Stored table for one group: (value - Manhattan sum) // 2 per placement."""
    values = group_values(tiles)
    m0, m1, m2, m3, m4 = (MANHATTAN[tile] for tile in tiles)
    out = bytearray(TABLE_SIZE)
    for idx in range(TABLE_SIZE):
        p0 = idx & 15
        p1 = (idx >> 4) & 15
        p2 = (idx >> 8) & 15
        p3 = (idx >> 12) & 15
        p4 = (idx >> 16) & 15
        if (p0 == p1 or p0 == p2 or p0 == p3 or p0 == p4 or p1 == p2
                or p1 == p3 or p1 == p4 or p2 == p3 or p2 == p4
                or p3 == p4):
            continue  # colliding placement: unreachable, stored as 0
        manhattan = m0[p0] + m1[p1] + m2[p2] + m3[p3] + m4[p4]
        out[idx] = (values[idx] - manhattan) // 2
    return bytes(out)


def pack(parts):
    raw = b"".join(parts)
    assert len(raw) == 6 * TABLE_SIZE
    blob = base64.b64encode(zlib.compress(raw, 9)).decode("ascii")
    # One single base64 line, no wrapping, plus a trailing newline.
    with open("table.txt", "w", encoding="ascii") as fh:
        fh.write(blob + "\n")
    print("table.txt bytes:", len(blob) + 1)


def main(argv):
    if len(argv) > 1 and argv[1] == "pack":
        parts = []
        for n in range(6):
            with open("table-part-%d.bin" % n, "rb") as fh:
                parts.append(fh.read())
        pack(parts)
    elif len(argv) > 1:
        n = int(argv[1])
        table = correction_table(GROUPS[n])
        with open("table-part-%d.bin" % n, "wb") as fh:
            fh.write(table)
        print("group", n, GROUPS[n], "max correction", max(table))
    else:
        pack([correction_table(group) for group in GROUPS])


if __name__ == "__main__":
    main(sys.argv)
