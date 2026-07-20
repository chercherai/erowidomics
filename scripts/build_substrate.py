"""Aligned substrate for the Erowid explorer.

Reads data/erowid-experiences.jsonl (1,664 reports) and
data/erowid-substances.jsonl (354 profiles). Produces:

  artifacts/reports.parquet — one row per report: uid, title, author,
      substance, substance_key (matched profile), category (canonical
      psychoactive class), year, gender, age, sentiment, url, dosage(JSON), text
  artifacts/substances.json — {substance_key: profile-subset} for the info panel,
      plus the canonical category of each

The substance a report is *about* is always known; the profile match and the
canonical category are best-effort (profile names vs common/other names differ,
and Erowid's psychoactive_class strings are inconsistent), so we classify mainly
off the substance name with the profile classes as backup.
"""

import ast
import html
import json
import re
from pathlib import Path

import polars as pl
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data"
A = REPO / "artifacts"

# canonical psychoactive categories, matched by keyword against the substance
# name first, then the profile's psychoactive_class / chemical_class strings.
# order matters — first hit wins, so put the more specific buckets first.
CATEGORIES = [
    ("Empathogens", r"mdma|ecstasy|empathogen|entactogen|mda\b|mde\b|6-apb|mbdb"),
    ("Dissociatives", r"dissociat|ketamine|\bdxm\b|\bpcp\b|nitrous|salvia|"
                      r"anaesthetic gas|methoxetamine|\bmxe\b|diethyl ether|nitrite"),
    ("Psychedelics", r"psychedelic|tryptamine|lsd|lysergi|psilocy|mushroom|"
                     r"\bdmt\b|mescaline|peyote|\b2c-|\b5-meo|ayahuasca|"
                     r"morning glory|hawaiian baby|ergine|\blsa\b|ibogaine|\bdo[bcim]\b"),
    ("Cannabinoids", r"cannabis|cannabinoid|marijuana|\bthc\b|hashish|\bweed\b|\bpot\b"),
    ("Stimulants", r"stimulant|amphetamine|cocaine|\bcrack\b|caffeine|xanthine|"
                   r"methylphenidate|\bkhat\b|cathinone|ephedrine|nicotine|\bmeth\b"),
    ("Opioids", r"opioid|opiate|morphine|codeine|heroin|oxycodone|hydrocodone|"
                r"fentanyl|kratom|tramadol|\bpoppy\b"),
    ("Deliriants", r"deliriant|anticholinergic|antihistamine|datura|belladonna|"
                   r"nutmeg|diphenhydramine|dramamine|dimenhydrinate|scopolamine|"
                   r"benzatropine|\bdph\b"),
    ("Depressants", r"depressant|sedative|benzodiazepine|barbiturate|tranquil|"
                    r"\bghb\b|\bgbl\b|alcohol|intoxicant|\bhypnotic\b|muscimol|"
                    r"amanita|kava|valerian"),
]
CAT_RE = [(name, re.compile(pat, re.I)) for name, pat in CATEGORIES]

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")

# many reports carry undecoded HTML numeric character references, with the
# classic Windows-1252-as-numeric-entity twist (e.g. &#x92; -> ' , &#x91; -> ' ,
# &#xF6; -> ö). html.unescape turns 0x80-0x9F into C1 control chars, so map those
# back to their intended CP1252 glyphs.
_CP1252 = {i: bytes([i]).decode("cp1252") for i in range(0x80, 0xA0)
           if i not in (0x81, 0x8d, 0x8f, 0x90, 0x9d)}


def clean_text(t: str) -> str:
    return html.unescape(t).translate(_CP1252) if t else t


def norm_list(v) -> list[str]:
    """Erowid list fields arrive as real lists, "['a','b']" strings, or "None"."""
    if not v or v in ("None", "[]", "none"):
        return []
    if isinstance(v, list):
        return [str(x) for x in v]
    if isinstance(v, str):
        s = v.strip()
        if s.startswith("["):
            try:
                return [str(x) for x in ast.literal_eval(s)]
            except (ValueError, SyntaxError):
                return [s]
        return [s]
    return [str(v)]


def classify(*texts: str) -> str:
    hay = " ".join(t for t in texts if t)
    for name, rx in CAT_RE:
        if rx.search(hay):
            return name
    return "Other"


CANNABIS = {"cannabis", "weed", "marijuana", "pot", "hash", "hashish", "thc",
            "mj", "ganja", "bud"}


def drop_cannabis(sub: str) -> str:
    """Cannabis is so commonly co-used that "X & cannabis" is really an X report —
    drop cannabis from a combination so it groups with the main substance. A pure
    cannabis report is left alone."""
    parts = [p.strip() for p in re.split(r"\s*&\s*", sub)]
    keep = [p for p in parts if p not in CANNABIS]
    return " & ".join(keep) if keep and len(keep) < len(parts) else sub


def resolve(sub: str, alias: dict[str, dict]) -> dict | None:
    """Match a report's substance to a profile, trying the full name then a
    stripped base ('salvia divinorum (5x extract)' -> 'salvia divinorum',
    'mushrooms - p. cubensis' -> 'mushrooms'), then a de-pluralised base."""
    s = sub.strip().lower()
    cands = [s]
    base = re.split(r"\s*[(\-&,/]", s, maxsplit=1)[0].strip()
    if base and base != s:
        cands.append(base)
    if base.endswith("s"):
        cands.append(base[:-1])
    for c in cands:
        if c in alias:
            return alias[c]
    return None


def build_alias_index(profiles: list[dict]) -> dict[str, dict]:
    idx = {}
    for p in profiles:
        keys = {p.get("name", "")}
        keys |= set(norm_list(p.get("common_names")))
        keys |= set(norm_list(p.get("other_names")))
        for k in keys:
            k = (k or "").strip().lower()
            if k:
                idx.setdefault(k, p)   # first profile to claim a name keeps it
    return idx


def sentiment(vader: SentimentIntensityAnalyzer, text: str) -> float:
    """Mean VADER compound over sentences — steadier than one score on a long
    report (whose compound saturates toward ±1)."""
    sents = [s for s in SENT_SPLIT.split(text) if s.strip()]
    if not sents:
        return 0.0
    scores = [vader.polarity_scores(s)["compound"] for s in sents[:400]]
    return round(sum(scores) / len(scores), 4)


def to_int(v):
    m = re.search(r"\d{1,4}", str(v or ""))
    return int(m.group()) if m else None


def main() -> None:
    exps = [json.loads(l) for l in
            open(DATA / "erowid-experiences.jsonl", encoding="utf-8", errors="replace")]
    profs = [json.loads(l) for l in
             open(DATA / "erowid-substances.jsonl", encoding="utf-8", errors="replace")]
    alias = build_alias_index(profs)
    vader = SentimentIntensityAnalyzer()

    # canonical category per profile (for the info panel + substances not seen
    # in any report but matched by name)
    prof_cat = {}
    for p in profs:
        key = (p.get("name") or "").strip().lower()
        prof_cat[key] = classify(p.get("name", ""),
                                 " ".join(norm_list(p.get("psychoactive_class"))),
                                 " ".join(norm_list(p.get("chemical_class"))))

    rows = []
    for e in exps:
        sub = (e.get("substance") or "").strip().lower()
        skey = drop_cannabis(sub)   # merge "X & cannabis" into X for grouping
        prof = resolve(skey, alias)
        pkey = (prof.get("name") or "").strip().lower() if prof else skey
        pcls = " ".join(norm_list(prof.get("psychoactive_class"))) if prof else ""
        pchem = " ".join(norm_list(prof.get("chemical_class"))) if prof else ""
        # classify on the canonical key (not the raw combo string) so a
        # substance lands in exactly one category — otherwise "mushrooms & mdma"
        # keys as mushrooms but would classify as Empathogens, duplicating the
        # mushrooms leaf across categories
        cat = classify(pkey, pcls, pchem)
        dv = e.get("dosage")
        if isinstance(dv, str):
            try:
                dv = ast.literal_eval(dv)
            except (ValueError, SyntaxError):
                dv = []
        dose = json.dumps(dv if isinstance(dv, list) else [])
        text = clean_text((e.get("text") or "").strip())
        rows.append(dict(
            uid=str(e["exp_id"]),
            title=clean_text((e.get("name") or "").strip()),
            author=clean_text(re.sub(r"^by\s+", "", (e.get("author") or "").strip(), flags=re.I)),
            substance=sub, substance_key=pkey, category=cat,
            year=to_int(e.get("year")),
            gender=(e.get("gender") or "").strip().lower() or None,
            age=to_int(e.get("age")),
            sentiment=sentiment(vader, text),
            url=e.get("url", ""),
            dosage=dose,
            text=text,
            n_words=len(text.split()),
        ))

    df = pl.DataFrame(rows, schema={
        "uid": pl.Utf8, "title": pl.Utf8, "author": pl.Utf8, "substance": pl.Utf8,
        "substance_key": pl.Utf8, "category": pl.Utf8, "year": pl.Int64,
        "gender": pl.Utf8, "age": pl.Int64, "sentiment": pl.Float64,
        "url": pl.Utf8, "dosage": pl.Utf8, "text": pl.Utf8, "n_words": pl.Int64,
    })
    A.mkdir(exist_ok=True)
    df.write_parquet(A / "reports.parquet")

    # substance info panel: subset of the profile fields worth showing, keyed by
    # the canonical name, plus category so the panel/legend agree
    keep = ["name", "url", "common_names", "chemical_class", "psychoactive_class",
            "effects", "summary", "description", "mechanism_of_action", "onset",
            "duration_total", "after_effects", "legal_status", "harm_reduction",
            "dangerous_interactions", "addiction_potential"]
    info = {}
    for p in profs:
        key = (p.get("name") or "").strip().lower()
        if not key:
            continue
        rec = {k: p.get(k) for k in keep if p.get(k) not in (None, "None", "", "[]")}
        rec["category"] = prof_cat.get(key, "Other")
        info[key] = rec
    (A / "substances.json").write_text(json.dumps(info, ensure_ascii=False))

    # report on coverage
    n = len(df)
    matched = df.filter(pl.col("substance") == pl.col("substance_key")).height
    print(f"{n} reports; {n - matched} matched to a profile alias, "
          f"{matched} kept raw substance name")
    print(df["category"].value_counts(sort=True))
    print(f"substances.json: {len(info)} profiles")
    print(f"sentiment range: {df['sentiment'].min():.3f} .. {df['sentiment'].max():.3f}, "
          f"mean {df['sentiment'].mean():.3f}")


if __name__ == "__main__":
    main()
