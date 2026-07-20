"""Multi-scale labels for the report map. Ward clustering of the report t-SNE at
three zoom scales. Each cluster is summarised by its dominant substance category
and its most over-represented words (a rough theme), auto-labelled for v1.

Writes artifacts/text_clusters.json {"levels":[{"clusters":[{t,x,y,n,sub}]}]}.
"""

import json
from collections import Counter

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

from common import A

LEVELS = [12, 24, 44]   # coarse -> fine


def main() -> None:
    pts = json.loads((A / "map.json").read_text())
    xy = np.array([[p["tx"], p["ty"]] for p in pts])
    L = linkage(xy, method="ward")
    # global term frequency, for over-representation scoring
    gtf = Counter(t for p in pts for t in p["terms"])
    N = len(pts)

    levels = []
    for k in LEVELS:
        assign = fcluster(L, t=k, criterion="maxclust")
        clusters = []
        for c in np.unique(assign):
            idx = np.where(assign == c)[0]
            members = [pts[i] for i in idx]
            cat = Counter(m["category"] for m in members).most_common(1)[0][0]
            subc = Counter(m["substance"] for m in members)
            topsub = subc.most_common(1)[0][0]
            # over-represented words with a floor, so rare typos don't win
            ltf = Counter(t for m in members for t in m["terms"])
            lift = sorted((t for t in ltf if ltf[t] >= 3),
                          key=lambda t: -(ltf[t] / len(idx)) / (gtf[t] / N))
            clusters.append({
                "t": f"{cat} · {topsub}" if topsub != cat.lower() else cat,
                "cat": cat, "terms": lift[:12],
                "sub": ", ".join(f"{s} ({n})" for s, n in subc.most_common(4)),
                "x": round(float(xy[idx, 0].mean()), 2),
                "y": round(float(xy[idx, 1].mean()), 2),
                "n": int(len(idx)),
            })
        clusters.sort(key=lambda c: -c["n"])
        levels.append({"k": k, "clusters": clusters})
        print(f"k={k}: " + " | ".join(c["t"] for c in clusters[:6]))

    (A / "text_clusters.json").write_text(
        json.dumps({"levels": levels}, ensure_ascii=False))
    print("wrote text_clusters.json")


if __name__ == "__main__":
    main()
