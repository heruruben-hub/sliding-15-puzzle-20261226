# Sliding 15-Puzzle Blitz: Fastest Solver

[![make.fun](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012.svg)](https://make.fun)
[![rank](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/heruruben-hub/sliding-15-puzzle-20261226/rank.svg)](https://make.fun)
[![reward](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/heruruben-hub/sliding-15-puzzle-20261226/reward.svg)](https://make.fun)

Entry for the make.fun bounty
[Sliding 15-Puzzle Blitz: Fastest Solver](https://make.fun):
given a file of 4x4 sliding-puzzle boards, output the fewest single-tile
slides that solve each board, proven optimal by exact search, as fast as
possible in Python.

## Method

A* search guided by additive (disjoint) pattern databases:

- Two partitions of the 15 tiles into three groups of five:
  `(1,2,5,6,3) (4,8,7,12,11) (13,14,15,9,10)` and
  `(1,2,3,4,5) (6,7,8,9,10) (11,12,13,14,15)`.
- For each group, a precomputed table gives the fewest slides of that
  group's tiles that bring them home (minimised over the blank cell).
  Summed over a partition this is an admissible heuristic; the search
  uses the larger of the two partition sums.
- Tables store the correction `(value - Manhattan sum) // 2` per tile
  placement (base-16 index, one byte each), deflated and base64-encoded
  in `table.txt`. The heuristic is reconstructed as
  `manhattan_total + 2 * (sum of corrections)`, with the Manhattan total
  and the table indices updated incrementally per slide.
- The frontier is kept in buckets indexed by `(f, g)` (deepest board
  first within one `f`) instead of a heap, boards are single 64-bit
  integers (one nibble per cell), and boards are reopened whenever a
  shorter path to them is found, so the first time the goal leaves the
  frontier its distance is the proven optimum.

## Files

- `main.py` — the solver. Reads the single file in `/input`, writes the
  answers to the matching file in `/output`. Python 3 standard library
  only.
- `table.txt` — the six pattern-database tables, deflated and
  base64-encoded as a single long line of text.
- `build_tables.py` — regenerates `table.txt` from scratch (0-1 BFS per
  group; the six groups can be built in parallel). Not run by the
  grader.
- `LICENSE` — MIT.

## Regenerating the tables

```sh
for i in 0 1 2 3 4 5; do python3 build_tables.py $i & done; wait
python3 build_tables.py pack
```
