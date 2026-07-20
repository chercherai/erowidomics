"""Augment map.json points with title/author/year (searchable + tooltip)."""

import json

from common import A, read_reports


def main() -> None:
    reports = read_reports()
    meta = {r["uid"]: r for r in reports.iter_rows(named=True)}
    pts = json.loads((A / "map.json").read_text())
    for p in pts:
        m = meta.get(p["uid"])
        if m:
            p["te"] = m["title"]
            p["au"] = m["author"]
    (A / "map.json").write_text(json.dumps(pts, ensure_ascii=False))
    print(f"added titles to {len(pts)} points")


if __name__ == "__main__":
    main()
