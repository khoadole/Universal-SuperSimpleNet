"""Copy the cited entries of the verified bibliography into the paper: python tools/make_bib.py [docs/paper/unified]"""
import re
import sys
from pathlib import Path

P = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/paper/unified")
tex = "".join(f.read_text() for d in ("sections", "tables") for f in sorted((P / d).glob("*.tex")))
cited = {k.strip() for g in re.findall(r"\\cite\{([^}]*)\}", tex) for k in g.split(",")}
bib = {re.match(r"@\w+\{([^,]+),", e).group(1): e for e in
       re.findall(r"@\w+\{.*?\n\}", Path("docs/research/references_candidates.bib").read_text(), re.S)}
assert cited <= set(bib), f"not in the verified list: {cited - set(bib)}"
(P / "references.bib").write_text("\n\n".join(bib[k] for k in sorted(cited)) + "\n")
print(len(cited), "references")
