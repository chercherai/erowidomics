"""Multi-scale labels for the concept (word) map. Ward clustering of the word
t-SNE at three zoom scales; each cluster is summarised by its highest-frequency
words. Client shows coarse labels zoomed out, finer ones as you zoom in.

Writes artifacts/concept_clusters.json {"levels":[{"clusters":[{t,x,y,n}]}]}.
"""

import json

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

from common import A

LEVELS = [16, 32, 64]   # target cluster counts, coarse -> fine


def main() -> None:
    terms = json.loads((A / "concepts.json").read_text())
    xy = np.array([[t["x"], t["y"]] for t in terms])
    df = np.array([t["df"] for t in terms])
    labels = [t["t"] for t in terms]
    L = linkage(xy, method="ward")

    levels = []
    for k in LEVELS:
        assign = fcluster(L, t=k, criterion="maxclust")
        clusters = []
        for c in np.unique(assign):
            idx = np.where(assign == c)[0]
            order = idx[np.argsort(df[idx])[::-1]]
            top = [labels[i] for i in order[:18]]
            clusters.append({
                "t": top[0], "terms": top,
                "x": round(float(xy[idx, 0].mean()), 2),
                "y": round(float(xy[idx, 1].mean()), 2),
                "n": int(len(idx)),
            })
        clusters.sort(key=lambda c: -c["n"])
        levels.append({"k": k, "clusters": clusters})
        print(f"k={k}: " + ", ".join(c["t"] for c in clusters[:10]))

    (A / "concept_clusters.json").write_text(
        json.dumps({"levels": levels}, ensure_ascii=False))
    print("wrote concept_clusters.json")


if __name__ == "__main__":
    main()
