"""Per-report JSON for the reader panel: site/reports/{uid}.json.

Report text is served plainly (user decision). Each file carries the metadata,
parsed dosage table, sentiment, and the Erowid source link.
"""

import json

from common import REPO, read_reports

OUT = REPO / "site" / "reports"


def main() -> None:
    reports = read_reports()
    OUT.mkdir(parents=True, exist_ok=True)
    n = 0
    for r in reports.iter_rows(named=True):
        try:
            dosage = json.loads(r["dosage"])
        except (ValueError, TypeError):
            dosage = []
        doc = dict(
            uid=r["uid"], title=r["title"], author=r["author"],
            substance=r["substance"], substance_key=r["substance_key"],
            category=r["category"], year=r["year"], gender=r["gender"],
            age=r["age"], sentiment=r["sentiment"], url=r["url"],
            dosage=dosage, text=r["text"],
        )
        (OUT / f"{r['uid']}.json").write_text(json.dumps(doc, ensure_ascii=False))
        n += 1
    print(f"wrote {n} report files to {OUT}")


if __name__ == "__main__":
    main()
