"""Concept map: LSA word vectors -> t-SNE. Every distinctive report word placed
by the company it keeps (god, geometry, nausea, music, cops, ego, ...).

Writes artifacts/concepts.json — [{t, df, x, y}].
"""

import json

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.manifold import TSNE
from sklearn.preprocessing import normalize

from common import A, read_reports, tokenize

MIN_DF = 15
MAX_TERMS = 3000


def main() -> None:
    docs = read_reports()
    vec = TfidfVectorizer(analyzer=tokenize, sublinear_tf=True, min_df=5,
                          max_df=0.5, max_features=20000)
    X = vec.fit_transform(docs["text"].to_list())
    svd = TruncatedSVD(n_components=100, random_state=42)
    svd.fit(X)

    terms = np.array(vec.get_feature_names_out())
    df = np.asarray((X > 0).sum(axis=0)).ravel()
    keep = np.where(df >= MIN_DF)[0]
    keep = keep[np.argsort(df[keep])[::-1][:MAX_TERMS]]
    print(f"{len(keep)} terms (df >= {MIN_DF})")

    T = svd.components_.T[keep] * svd.singular_values_   # V·S rows
    # square the components (sign-preserving) to exaggerate each term's dominant
    # latent dimensions — otherwise the word cloud collapses to one blob
    T = np.sign(T) * (T ** 2)
    xy = TSNE(n_components=2, perplexity=30, init="pca", random_state=42,
              max_iter=1000).fit_transform(normalize(T))

    out = [dict(t=str(terms[idx]), df=int(df[idx]),
                x=round(float(xy[i, 0]), 3), y=round(float(xy[i, 1]), 3))
           for i, idx in enumerate(keep)]
    (A / "concepts.json").write_text(json.dumps(out, ensure_ascii=False))
    print(f"wrote concepts.json ({len(out)} terms)")


if __name__ == "__main__":
    main()
