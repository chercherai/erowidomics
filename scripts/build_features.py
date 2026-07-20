"""Report-level features: English TF-IDF -> SVD -> t-SNE 2D + top terms.

Writes:
  artifacts/map.json       — points for the report scatter (with metadata + terms)
  artifacts/doc_svd.npy    — 100-d report vectors
  artifacts/doc_index.json — uid row order of doc_svd.npy
"""

import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.manifold import TSNE
from sklearn.preprocessing import normalize

from common import A, read_reports, tokenize

REPO = Path(__file__).resolve().parent.parent


def main() -> None:
    docs = read_reports()
    print(f"{len(docs)} reports after min-length filter")
    texts = docs["text"].to_list()

    vec = TfidfVectorizer(
        analyzer=tokenize, sublinear_tf=True, min_df=5, max_df=0.5,
        max_features=20000,
    )
    X = vec.fit_transform(texts)
    print(f"tfidf matrix {X.shape}")

    svd = TruncatedSVD(n_components=100, random_state=42)
    Z = svd.fit_transform(X)
    print(f"svd explained variance: {svd.explained_variance_ratio_.sum():.3f}")

    Zn = normalize(Z)
    txy = TSNE(n_components=2, perplexity=30, init="pca", random_state=42,
               max_iter=1000).fit_transform(Zn)

    terms = np.array(vec.get_feature_names_out())
    Xcsr = X.tocsr()
    top_terms = []
    for i in range(X.shape[0]):
        row = Xcsr[i]
        if row.nnz == 0:
            top_terms.append([])
            continue
        # keep a generous set of each report's strongest terms — these are what
        # light up on the word map when the report is opened
        idx = row.indices[np.argsort(row.data)[::-1][:24]]
        top_terms.append(terms[idx].tolist())

    points = []
    for i, r in enumerate(docs.iter_rows(named=True)):
        points.append(dict(
            uid=r["uid"], substance=r["substance"], substance_key=r["substance_key"],
            category=r["category"], sentiment=r["sentiment"],
            year=r["year"], gender=r["gender"], age=r["age"], n=r["n_words"],
            tx=round(float(txy[i, 0]), 3), ty=round(float(txy[i, 1]), 3),
            terms=top_terms[i],
        ))
    (A / "map.json").write_text(json.dumps(points, ensure_ascii=False))
    np.save(A / "doc_svd.npy", Z)
    (A / "doc_index.json").write_text(json.dumps(docs["uid"].to_list()))
    print(f"wrote map.json ({len(points)} points), doc_svd.npy, doc_index.json")


if __name__ == "__main__":
    main()
