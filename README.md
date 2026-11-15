# Lineage — claim family trees

Pick a claim. Lineage follows it back through the sources it cites, judges
each step, and shows where the claim **drifted**: a number changed, a hedge
was dropped, the group it applies to widened, or a correlation became a cause.

```
Claim: "Drinking two cups a day cuts heart disease risk by 30%."
Status: DRIFTED

[1] Daily Digest (news article, 2026-03-04)
    -> partly_supports (80%, heuristic)
       ! hedge_dropped: source hedges with "may"; the claim does not
       ! scope_widened: source is limited to "in some"; the claim is not
  [2] Health Policy Forum brief (think-tank report, 2025-11-12)
      -> partly_supports (70%, heuristic)
         ! number_changed: 30 is the edge of the source's range; its estimate is 12
    [3] Coffee intake and heart disease [original data] (observational study, 2019)
```

The example data in `examples/coffee/` is fictional.

## Status: v0.1 offline core + fetchers

Works now, with no API keys or network:

- **Claim parser** — one claim per sentence, citation markers, claim type. Optionally (`--extract llm`), a model splits compound sentences into single claims behind the same interface; see "Splitting compound sentences" below.
- **Passage finder** — ranks source chunks against the claim (BM25-style).
- **Mechanical drift checks** — numbers (including "used the edge of a range"), dropped hedges, widened scope, correlation → cause. Exact for what they cover.
- **Tracer** — follows citations recursively, stops at original data, reports dead ends, missing sources and circular citations.
- **Judges** behind one interface, each returning per-option probabilities:
  - `HeuristicJudge` — offline baseline (overlap + drift checks).
  - `ClassifierJudge` — for Jev or any classifier that returns option probabilities.
  - `LLMJudge` — frontier model via the Anthropic SDK, for escalation.
  - `CascadeJudge` — cheap judge first, escalate only when it is unsure.
- **Planted-distortion evaluation** — scores any judge per distortion type with 95% confidence intervals.
- **JSON export** of every tree. Each judgement records how it is known: source quote, mechanical check, model, or human.
- **Cost and call log** — every model call (LLM judge, classifier) is checked against optional spending caps *before* it is made and recorded after: component, model, tokens, estimated cost, time, outcome (ok / refusal / truncated / error), whether it was an escalation, and the claim it was about. See "Costs and spending caps" below.

Works with network access (`lineage/fetch/`, standard library only; optional extras improve it):

- **Web pages** — readable text from the main content. Citations come from inline links (share buttons and a wiki's links to its own articles are dropped) and from footnotes that point to a reference list (Wikipedia, arXiv HTML, journal pages); each reference entry is cited by its DOI, arXiv id or original URL in that order, preferring the original over an archived copy. Table rows become sentences that name their columns ("Avg. # Tokens per Response: 269.0"). `pip install -e '.[web]'` adds trafilatura for pages without footnotes.
- **Papers** — DOI and arXiv links resolved through OpenAlex, Semantic Scholar and arXiv: title, date, type, retraction status, and full text when open, in this order: arXiv's HTML (also for journal papers that have an arXiv version), the publisher's page, the open-access PDF (`pip install -e '.[pdf]'`); otherwise the abstract. Each source records whether it was read in full or as an abstract only.
- **Citations in PDF text** — the reference list is split into entries; numbered (`[3]`, `[2, 5]`, `[4-6]`) and author-year (`(Chiang et al., 2024)`, `Zheng et al. (2023b)`) citations are matched to them. Ambiguous ones are left uncited rather than guessed.
- **References without links** are matched only when the tracer follows them: a DOI or arXiv id in the entry's text, else Crossref, accepted only if nearly all of the returned title's words are in the entry and the years agree.
- **Local cache** (`~/.cache/lineage`, or `$LINEAGE_CACHE_DIR`) so each source is fetched once; 404s and blocked pages are remembered, network errors are retried.
- Polite by default: robots.txt respected for web pages, including Crawl-delay (arxiv.org asks for 15 s, so a first fetch of an arXiv paper is slow), at least 1 s between requests to the same host, one retry on rate limiting. No browser disguise: sites that block automated clients (e.g. iea.org returns 403) are reported as inaccessible.

Known weaknesses from live tests (Nov 11), see `SPRINT_LOG.md` for details:
- The heuristic judge decides by word overlap, so a claim matched to the right table row still gets `not_mentioned` (the row shares the number but few words). An LLM or classifier judge is needed for these.
- A number the article *calculated* from the source (e.g. "about 25% of TDP" from 1664 W ÷ 16 GPUs ÷ 400 W) has no verdict of its own.
- Compound sentences are judged as one claim unless `--extract llm` is used.
- Tables in PDFs are still flattened; tables in HTML are handled.
- Numbered citations in PDFs need a numbered reference list; superscript citation numbers in PDFs are not recognised.

Pictures and videos (`lineage/media/`, `pip install -e '.[ocr]'`, plus `brew install tesseract`; video also needs `ffmpeg`):

- **Images and carousels** — an image, or a folder of slides read in natural order. Text is read with local Tesseract (free) or, with `--ocr claude`, Claude's vision (paid; logged and capped).
- **Videos** — `ffmpeg` takes a frame at each scene change and at least every 2 s (`--every`); repeated on-screen captions are merged with their times. Spoken words are **not** read; that would need speech transcription.
- **Named sources** — "Source: …" lines become citations: a DOI, arXiv id or URL (including a bare `iea.org/…`) is followed; a bare name ("IEA 2025") is kept as a reference and matched only on a confident Crossref hit, else reported as unmatched. A slide's own sources apply to it; a sources-only slide applies to the whole post; `--source URL` adds a link for every claim.
- **Low-confidence OCR** — numbers Tesseract read with under 80% confidence (or Claude marked unclear) are listed; if one appears in a traced claim, the tree says so and any number flag based on it carries a warning, so a misread is not reported as drift.
- Local files only: nothing is downloaded from Instagram or TikTok.

Demo: `python examples/media/make_demo.py` builds a fictional carousel and video citing a real paper; `lineage doc examples/media/carousel` flags its two planted range-end quotes.

```bash
python -m lineage ocr slides/                              # what was read, sources found, shaky numbers
python -m lineage doc slides/ --source https://doi.org/... # every claim in a carousel
python -m lineage trace clip.mp4 "10% of electricity"      # one claim from a video's on-screen text
```

Not yet built: Jev API calls (the client is a placeholder until its API docs are available), speech in videos, the interface, the shared cache.

## Try it

```bash
python -m lineage trace examples/coffee article "two cups heart disease 30%"
python -m lineage trace examples/coffee article "two cups" --json
python -m lineage doc   examples/coffee article     # every claim in a document
python -m lineage eval                              # planted-distortion evaluation
python -m pytest -q
```

With network access:

```bash
python -m lineage fetch https://arxiv.org/abs/2211.02001            # what Lineage reads from a source
python -m lineage trace https://epoch.ai/gradient-updates/how-much-energy-does-chatgpt-use \
    "Chiang average response length of 269 tokens"
python -m lineage doc   <article-url>                                # every claim in a page
```

Options: `--refresh` (ignore the cache), `--cache-dir DIR`, `--abstract-only` (skip PDFs).
`LINEAGE_CONTACT_EMAIL` (optional) is sent to OpenAlex for its faster service; `S2_API_KEY` (optional) raises Semantic Scholar's rate limit.

Python 3.10+, no dependencies for the core. Extras: `llm` (anthropic, for `--judge llm`), `web` (trafilatura), `pdf` (pypdf), `dev` (pytest).

## Splitting compound sentences

```bash
python -m lineage trace <url> "image generation 2.91 Wh" --extract llm   # split only the matching sentence
python -m lineage doc   <url> --extract llm --budget 0.20                # split every compound sentence
```

- Only sentences likely to hold several claims are sent (30+ words, two or more numbers, or a semicolon); the rest stay one claim per sentence. With `trace`, only the sentence that matches your words is sent.
- The model (default `claude-sonnet-5-5`, effort `low`; `$LINEAGE_EXTRACT_MODEL`, `$LINEAGE_EXTRACT_EFFORT`) returns structured JSON. It may only split, never add.
- Each part is checked in code against its sentence: every number must appear in it, nearly all words must come from it, and a hedge attached to a number ("about 0.05 Wh") must stay with it. If any part fails, the whole sentence is kept, so splitting cannot itself introduce drift.
- Split claims keep the sentence's citations and record `extracted_by` and `from_sentence`; the tree notes the original sentence.
- Results are cached in `~/.cache/lineage/extract/`, so the same text is never paid for twice. Calls go through the call log and spending caps; on a refusal, cut-off or bad JSON, the sentences are kept and a warning is printed.

## Costs and spending caps

```bash
python -m lineage trace ... --judge llm --budget 0.50          # stop before this run spends more than $0.50
export LINEAGE_MONTHLY_BUDGET_USD=20                            # stop before this month's logged spend passes $20
python -m lineage costs                                         # totals: overall, per month, per component/model, per claim
python -m lineage costs --month 2026-11
```

- Calls are appended to `~/.cache/lineage/calls.jsonl` (or `--log FILE`, `$LINEAGE_LOG`), one JSON object per call.
- Before each call the worst case is assumed (the whole `max_tokens` of output), so a cap is never overshot. With a cap set, a model with no known price is refused.
- Prices are list prices in `lineage/data/prices.json`, which names its source and date. They are estimates, not a bill; edit the file or set `$LINEAGE_PRICES` when prices change.
- Jev's price is unknown until its docs arrive, so Jev calls are counted but not costed, and a budget blocks them.
- If the LLM judge refuses or is cut off, the call is still logged (it is still billed), and the cascade keeps the cheap judge's verdict.

## Telephone-game evaluation (sprint work)

**Question:** do checkers that compare a claim only with the source it cites miss
drift that happened earlier in the chain, and does tracing back to the original
catch it?

`lineage/data/telephone.json` holds 30 chains. Each starts from a sentence that
appears verbatim in a real paper's abstract (as served by OpenAlex), followed by
three retellings written for this test. There are three kinds:

- **upstream** (10): the drift is introduced at step 1 or 2, then repeated faithfully;
- **last step** (10): only the final retelling drifts;
- **faithful** (10): reworded at every step, facts kept.

Each chain is checked three ways: **one step** (final claim against the step it
cites), **every step** (each step against the one before), and **origin** (final
claim against the original passage, as Lineage does).

```
lineage telephone                    # free rule-based baseline
lineage telephone --judge llm:claude-haiku-5-5          # Anthropic API (paid; logged and capped)
lineage telephone --judge openrouter:claude-haiku-5-5   # the same model via OpenRouter ($OPENROUTER_API_KEY)
```

Results (`results/telephone_*.txt`; a chain counts as flagged when the verdict is
anything other than "supports"):

| chains flagged | judge | one step | every step | origin |
|---|---|---|---|---|
| upstream drift (should be flagged) | rules (free) | 1/10 | 8/10 | 8/10 |
| | Haiku 5.5 | 0/10 | 9/10 | 9/10 |
| | Sonnet 5.5 | 0/10 | 8/10 | 8/10 |
| last-step drift (should be flagged) | rules | 6/10 | 6/10 | 6/10 |
| | Haiku 5.5 | 9/10 | 9/10 | 8/10 |
| | Sonnet 5.5 | 9/10 | 9/10 | 7/10 |
| faithful (should not be) | rules | 0/10 | 1/10 | 1/10 |
| | Haiku 5.5 | 0/10 | 0/10 | 0/10 |
| | Sonnet 5.5 | 0/10 | 0/10 | 0/10 |

- **Checking one step misses upstream drift with every judge:** 0–1 of 10 caught.
  Checking against the origin catches 8–9 of 10 with the same number of checks.
  Checking every step catches the same chains at three times the checks.
- **Comparing with a distant original costs a little on last-step drift:** both
  models caught 9/10 one step back but 7–8/10 against the origin, missing scope
  widenings ("one tool" becoming "AI coding assistants"; one model becoming all
  vision-language models) after three rewordings.
- **What both models let through, though the rules caught one of them:** a dropped
  "suggests" (fasting-trials, caught by the rules) and a dropped "can" (screen time,
  missed by all three). Sonnet also passed the
  range-end claim (EU diet footprints "reach 1460") at the origin even though it
  tagged the number as changed.
- **Cost:** 120 calls per model; Haiku $0.012, Sonnet $0.17 (list-price estimates,
  run through OpenRouter on 2026-11-15).

Limitations, stated plainly:

- The retellings are synthetic and the drift was planted by the same person who
  wrote the rules, so the rule judge's absolute scores are optimistic.
- 10 chains per kind gives wide confidence intervals (8/10 is 49%–94%).
- The rule judge misses every scope widening in the set (5 chains: it only knows
  a short list of qualifiers), a hedge it doesn't know ("can"), and a real figure
  attached to the wrong group (sleep: the 11-hour risk given for 9 hours).
- Two bugs found by this set were fixed after the first run (a number followed by
  a comma was skipped; "higher… lower" on both sides was read as a contradiction).
  The first run is kept in `results/telephone_heuristic_v0.txt`; the fixes reduced
  false alarms on faithful chains from 3/10 to 1/10 at the origin.
- The models were run once each at default settings; repeated runs may differ.
- The model's own drift tags are not used to decide "flagged", only its verdict.

## About the evaluation numbers

The current distortion set (`lineage/data/distortions.json`, 45 cases) was
written alongside the mechanical rules, so the heuristic judge's high score
(44/45) shows the rules work as intended — **it is not evidence of real-world
accuracy.** A real evaluation needs (1) distortions written by someone who has
not seen the rules, and (2) real claims traced by hand. Both are next.

## Plugging in Jev

Fill in `JevClient.classify` in `lineage/judges.py` from Jev's API docs: it
must return a probability for each option. Then:

```bash
export JEV_API_KEY=... JEV_ENDPOINT=...
python -m lineage eval --judge jev
python -m lineage eval --judge cascade   # Jev first, LLM when unsure
```

## Layout

```
lineage/
  schema.py     claims, sources, nodes, links, trees
  parser.py     claim extraction and citation markers
  passages.py   finding the passage a claim came from
  drift.py      mechanical drift checks
  judges.py     heuristic, classifier (Jev), LLM and cascade judges
  tracer.py     corpus loading and recursive tracing
  render.py     text output
  eval.py       planted-distortion evaluation
  data/         evaluation items
  fetch/        network: http client, cache, web pages, papers, WebCorpus
examples/coffee fictional demo corpus
tests/          offline tests; fetch tests use saved fictional responses
```

## Pre-existing work notice (Apart AI x Epistemics sprint)

All code written before **13 November 2026** counts as pre-existing work for
the sprint (13–15 November 2026). That includes v0.1 and the fetchers added
on 11 November. `SPRINT_LOG.md` lists every change with its date, so
pre-existing work and sprint work can be told apart.

## Licence

MIT
