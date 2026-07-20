"""Curated filter tree over the reports. Each leaf term is a set of report
indices (into map.json order) that filters both maps at once.

Branches:
  Substances  — by canonical psychoactive category, then individual substance
  Sentiment   — tone bands from the VADER score
  Who & when  — gender, era (decade of publication)
  Themes      — curated word-sets (visuals, mystical, body load, fear, ...)

Writes artifacts/taxonomy.json {"order":[uid...], "tree":[...]}.
"""

import json
from collections import Counter, defaultdict

from common import A, read_reports, tokenize

# canonical category display order + marker colours (shared with the client)
CATEGORIES = ["Psychedelics", "Empathogens", "Dissociatives", "Cannabinoids",
              "Stimulants", "Depressants", "Opioids", "Deliriants", "Other"]
CAT_COLOR = {
    "Psychedelics": "#a78bfa", "Empathogens": "#f472b6", "Dissociatives": "#22d3ee",
    "Cannabinoids": "#4ade80", "Stimulants": "#f59e0b", "Depressants": "#60a5fa",
    "Opioids": "#f87171", "Deliriants": "#a3e635", "Other": "#9ca3af",
}

SENTIMENT_BANDS = [
    ("Very positive", 0.30, 1.01), ("Positive", 0.10, 0.30),
    ("Mixed / neutral", -0.10, 0.10), ("Negative", -0.30, -0.10),
    ("Very negative", -1.01, -0.30),
]

THEMES = {
    "Visuals & geometry": "visual visuals geometric geometry patterns fractal "
        "kaleidoscope tracers colors colours cev oev hallucinations distortions",
    "Mystical & ego": "god universe ego consciousness reality oneness divine "
        "infinite enlightenment spiritual mystical soul existence eternity",
    "Entities & beings": "entity entities beings elves presence alien creature "
        "spirits demons angels figures",
    "Body load": "nausea vomit vomiting stomach headache cramps dizzy dizziness "
        "sweat sweating heart chest muscle numbness tingling",
    "Fear & difficulty": "fear panic anxiety paranoia terror scared horrible "
        "nightmare hell frightening dread",
    "Euphoria & love": "euphoria euphoric bliss love happy joy ecstatic amazing "
        "beautiful peace warmth blissful",
    "Music & movement": "music dancing dance rave club party beat rhythm song sound",
    "Nature & setting": "nature forest trees ocean water sky stars grass outdoors "
        "sun moon garden",
    "Thought & insight": "thought thoughts insight understanding realization mind "
        "clarity introspection meaning",
    "Time & space": "time space dimension timeless dilation distortion warped",
}


def main() -> None:
    reports = read_reports()
    uids = [p["uid"] for p in json.loads((A / "map.json").read_text())]
    pos = {u: i for i, u in enumerate(uids)}
    rows = {r["uid"]: r for r in reports.iter_rows(named=True)}

    def idxs(pred):
        return sorted(pos[u] for u, r in rows.items() if u in pos and pred(r))

    tree = []

    # ---- Substances: category -> substance ----
    # group by the resolved (canonical) substance so variants/combos collapse,
    # keep substances with enough reports, and cap the long tail per category
    # (rare/one-off combinations still show on the map, just not as filter leaves)
    MIN_REPORTS, CAP = 8, 40
    by_cat = defaultdict(lambda: defaultdict(list))
    for u, r in rows.items():
        if u in pos:
            by_cat[r["category"]][r["substance_key"] or r["substance"]].append(pos[u])
    sub_subs, dropped = [], 0
    for cat in CATEGORIES:
        subs = by_cat.get(cat)
        if not subs:
            continue
        ranked = sorted(subs.items(), key=lambda kv: -len(kv[1]))
        kept = [(s, d) for s, d in ranked if len(d) >= MIN_REPORTS][:CAP]
        dropped += len(ranked) - len(kept)
        kept.sort(key=lambda x: x[0])   # display alphabetically
        terms = [{"t": s.replace("\n", " / "), "docs": sorted(d)} for s, d in kept]
        sub_subs.append({"h": cat, "dot": CAT_COLOR[cat], "terms": terms})
    tree.append({"h": "Substances", "subs": sub_subs})
    print(f"substances: showing top {CAP}/cat (>= {MIN_REPORTS} reports); "
          f"{dropped} rarer substance strings omitted from the tree")

    # ---- Sentiment ----
    tree.append({"h": "Sentiment", "subs": [{"h": "By tone", "terms": [
        {"t": name, "docs": idxs(lambda r, lo=lo, hi=hi: lo <= r["sentiment"] < hi)}
        for name, lo, hi in SENTIMENT_BANDS]}]})

    # ---- Who & when ----
    gender = Counter(r["gender"] for r in rows.values() if r["gender"])
    gterms = [{"t": g.title(), "docs": idxs(lambda r, g=g: r["gender"] == g)}
              for g, _ in gender.most_common() if g not in ("not specified", "not given")]
    decades = defaultdict(list)
    for u, r in rows.items():
        if u in pos and r["year"]:
            decades[(r["year"] // 10) * 10].append(pos[u])
    eterms = [{"t": f"{d}s", "docs": sorted(v)} for d, v in sorted(decades.items())]
    tree.append({"h": "Who & when", "subs": [
        {"h": "Gender", "terms": gterms},
        {"h": "Era", "terms": eterms},
    ]})

    # ---- Themes: reports containing >=2 distinct words of a curated set ----
    toks = {u: set(tokenize(r["text"])) for u, r in rows.items()}
    tterms = []
    for name, words in THEMES.items():
        wset = set(words.split())
        d = sorted(pos[u] for u in rows if u in pos and len(toks[u] & wset) >= 2)
        tterms.append({"t": name, "docs": d})
    tree.append({"h": "Themes", "subs": [{"h": "Experience themes", "terms": tterms}]})

    out = {"order": uids, "tree": tree, "colors": CAT_COLOR}
    (A / "taxonomy.json").write_text(json.dumps(out, ensure_ascii=False))
    total = sum(len(t["terms"]) for node in tree for t in node["subs"])
    print(f"wrote taxonomy.json: {len(tree)} branches, {total} leaf terms")
    for node in tree:
        print(f"  {node['h']}: " + ", ".join(
            f"{s['h']}({len(s['terms'])})" for s in node["subs"]))


if __name__ == "__main__":
    main()
