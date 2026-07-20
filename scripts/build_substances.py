"""Build the substance info panel data: brief public-knowledge descriptions +
PsychonautWiki links, replacing the (copyrighted) Erowid profiles.

Well-known substances get a curated one-liner and a deep PsychonautWiki link;
everything else gets a class-based one-liner and links to the PsychonautWiki
substance index. Keyed by substance_key, category from the substrate.

Writes artifacts/substances.json {key: {name, category, desc, pw}}.
"""

import json
import re

import polars as pl

from common import A
from substance_desc import CURATED

PW = "https://psychonautwiki.org/wiki/"
INDEX = PW + "Psychoactive_substance_index"

CAT_DESC = {
    "Psychedelics": "A psychedelic substance.",
    "Empathogens": "An empathogen / entactogen.",
    "Dissociatives": "A dissociative substance.",
    "Stimulants": "A stimulant.",
    "Depressants": "A depressant / sedative.",
    "Opioids": "An opioid.",
    "Cannabinoids": "A cannabis product or cannabinoid.",
    "Deliriants": "A deliriant.",
    "Other": "A psychoactive substance or technique.",
}

# regex on the key -> class-based one-liner, for common research-chemical families
PATTERNS = [
    (r"2c-[a-z]", "A psychedelic phenethylamine of the 2C-x family."),
    (r"\bdo[bcim]\b|\bdo[a-z]\b", "A long-lasting psychedelic amphetamine of the DOx family."),
    (r"nbome", "A highly potent NBOMe-series psychedelic, active in microgram doses and risky to dose."),
    (r"5-meo-|4-ho-|4-aco-|4-acetoxy|[dm]ipt|\bdet\b|\bdpt\b|tryptamine", "A psychedelic tryptamine."),
    (r"lsd|lad\b|lsz|ergine|lyserg", "A lysergamide psychedelic related to LSD."),
    (r"zolam$|zepam$|\bzolam\b|diazep", "A benzodiazepine sedative."),
    (r"racetam|piracetam|aniracetam|noopept|vinpocetine|hydergine", "A nootropic / cognitive supplement."),
    (r"cathinone|mephedrone|methcathinone|pvp|\bmdpv\b|bath salt", "A stimulant cathinone."),
    (r"nbome|dragonfly", "A very potent, risky psychedelic."),
    (r"opio|opiat|codeine|morphin|oxy|hydro|fentan|tramad|methadone|buprenor", "An opioid."),
    (r"benzo|barbitur", "A depressant / sedative."),
    (r"amphetamin|methylphenidate|phentermine|ephedr", "A stimulant."),
    (r"synthetic cannabinoid|spice|jwh|am-2201", "A synthetic cannabinoid ('spice')."),
]
COMPILED = [(re.compile(p, re.I), d) for p, d in PATTERNS]


def pretty(key: str) -> str:
    """Readable panel title from a substance_key (fix common acronyms)."""
    key = key.replace("\n", " / ")
    return re.sub(r"\b(lsd|mdma|dmt|dxm|ghb|gbl|lsa|pcp|mda|mxe|thc|ssri[s]?|maoi[s]?|"
                  r"2c-[a-z]|5-meo-[a-z]+|4-[a-z]+-[a-z]+|[0-9]+[a-z]-nbome|do[a-z]|"
                  r"al-lad|1p-lsd|jwh-\d+|am-\d+|mdpv|nbome|bzp|tma-\d)\b",
                  lambda m: m.group(0).upper(), key)


def describe(key: str, cat: str) -> tuple[str, str]:
    if key in CURATED:
        slug, desc = CURATED[key]
        return desc, PW + slug
    for rx, desc in COMPILED:
        if rx.search(key):
            return desc, INDEX
    return CAT_DESC.get(cat, CAT_DESC["Other"]), INDEX


def main() -> None:
    rp = pl.read_parquet(A / "reports.parquet")
    # one category per key (they're consistent now); count for reference
    keys = (rp.group_by("substance_key")
            .agg(pl.first("category").alias("category"), pl.len().alias("n")))
    info = {}
    for k, cat, n in keys.iter_rows():
        if not k:
            continue
        desc, pw = describe(k, cat)
        info[k] = {"name": pretty(k), "category": cat, "desc": desc, "pw": pw}
    (A / "substances.json").write_text(json.dumps(info, ensure_ascii=False))
    curated = sum(1 for k in info if k in CURATED)
    print(f"substances.json: {len(info)} substances, {curated} curated descriptions, "
          f"{len(info) - curated} class-based fallbacks")


if __name__ == "__main__":
    main()
