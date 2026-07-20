"""Word-report incidence bitmatrix linking the concept map to the report map.

Rows = words in concepts.json order; columns = reports in map.json order.
Row-major, 8 reports per byte, report j -> byte j>>3, bit j&7.

Writes artifacts/concept_bits.bin
"""

import json

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

from common import A, read_reports, tokenize


def main() -> None:
    uids = [p["uid"] for p in json.loads((A / "map.json").read_text())]
    terms = [c["t"] for c in json.loads((A / "concepts.json").read_text())]
    reports = read_reports()
    text = dict(zip(reports["uid"].to_list(), reports["text"].to_list()))
    corpus = [text.get(u, "") for u in uids]

    vec = CountVectorizer(analyzer=tokenize, binary=True, vocabulary=terms)
    X = vec.fit_transform(corpus)
    M = np.asarray(X.todense(), dtype=np.uint8).T          # terms x reports
    packed = np.packbits(M, axis=1, bitorder="little")
    (A / "concept_bits.bin").write_bytes(packed.tobytes())
    print(f"{len(terms)} terms x {len(uids)} reports -> {packed.shape[1]} bytes/row, "
          f"{packed.nbytes/1e6:.2f} MB, density {M.mean():.3f}")


if __name__ == "__main__":
    main()
