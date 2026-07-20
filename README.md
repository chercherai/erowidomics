# erowid

An interactive map of Erowid experience reports, at
<https://northinglab.com/erowid>. A four-panel instrument over 24,788 first-person
reports:

- **Filters** — a tree of substances (grouped by psychoactive class), sentiment
  bands, gender/era, and curated experience themes (visuals, mystical, body load,
  fear, euphoria, …). Selecting one filters both maps at once.
- **Reports map** — t-SNE of report vectors (English TF-IDF → SVD): every report
  placed by shared vocabulary, coloured by substance class or by sentiment.
- **Words map** — the same SVD space projected for words: every distinctive
  report word placed by the company it keeps (god, geometry, nausea, cops, ego…).
- **Reader** — the full report with its dosage table, metadata, matched Erowid
  substance profile (effects, onset, duration, harm reduction), and a link to the
  source on erowid.org.

The two maps are linked by a word–report incidence bitmatrix: click a word to see
which reports use it; select a filter to see its characteristic words.

This reuses the [buddhomics](https://buddhomics.cherch.org) pipeline
(substrate → features → concepts → incidence → clusters → taxonomy → texts),
retargeted from the Pali canon to Erowid.

## Data

**Reports** — 24,788 experience reports from Matti Vuorre's `tmasc` R package
(`Text Mining Altered States of Consciousness`, GPL-3), scraped from
[Erowid](https://erowid.org). The package is gone from GitHub/r-universe; this
copy was recovered from a Time Machine backup (`data/tmasc-pkg/`) and its
lazy-load dataset exported to JSONL.

**Substance profiles** — 354 profiles from
[`LeData/erowid-experiences`](https://huggingface.co/datasets/LeData/erowid-experiences)
(Hugging Face). The most-reported substances (LSD, cocaine, DMT) are absent from
this profile set, so those reports show a substance name without a full profile
panel (the substance still filters and maps normally).

Erowid content is copyrighted and licensed for noncommercial use.

Sentiment is mean [VADER](https://github.com/cjhutto/vaderSentiment) compound
over each report's sentences.

## Build

```sh
uv sync
uv run scripts/build_substrate.py       # reports.parquet + substances.json
uv run scripts/build_features.py         # report map (t-SNE)
uv run scripts/build_concepts.py         # word map
uv run scripts/build_concept_bits.py     # word–report incidence
uv run scripts/build_concept_clusters.py # word cluster labels
uv run scripts/build_text_clusters.py    # report cluster labels
uv run scripts/add_titles.py             # titles into map.json
uv run scripts/build_taxonomy.py         # filter tree
uv run scripts/build_texts.py            # per-report reader JSON
cp artifacts/{map,concepts,taxonomy,substances,text_clusters,concept_clusters}.json \
   artifacts/concept_bits.bin site/
rsync -az --delete site/ dreamhost:~/northinglab.com/erowid/
```

The site is a single dependency-free HTML/JS page rendering both maps on
`<canvas>`; the server is a dumb static host.
