"""Protocol table for every head of a score file: python analysis/show.py <file.npz> [reference head]"""
import sys
from collections import defaultdict
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from ussn.scores import Scores, compare, table  # noqa: E402

s = Scores(sys.argv[1])
rows = defaultdict(list)
for j, n in enumerate(s.names):
    rows[n.split("/")[1]].append(s.data(j))
print(table(rows)[0])
if len(sys.argv) > 2:
    for n in rows:
        if n != sys.argv[2]:
            print(compare(rows[n], rows[sys.argv[2]], f"{n} - {sys.argv[2]}"))
