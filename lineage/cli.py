"""Command line: trace one claim, trace a whole document, or run the evaluation."""

from __future__ import annotations

import argparse
import sys

from . import calllog
from .judges import CascadeJudge, ClassifierJudge, HeuristicJudge, JevClient, LLMJudge
from .parser import extract_claims
from .render import LABELS, render
from .extract import make_extractor
from .tracer import Corpus, trace, trace_claim


def make_judge(name: str):
    if name == "heuristic":
        return HeuristicJudge()
    if name == "llm":
        return LLMJudge()
    if name.startswith("openrouter:"):  # e.g. openrouter:claude-haiku-5-5
        from .openrouter import OpenRouterClient
        model = name.split(":", 1)[1]
        return LLMJudge(model=model, name=f"{model} (via OpenRouter)", client=OpenRouterClient())
    if name.startswith("llm:"):  # a specific model, e.g. llm:claude-haiku-5-5
        model = name.split(":", 1)[1]
        return LLMJudge(model=model, name=model)
    if name == "jev":
        return ClassifierJudge(JevClient(), name="jev")
    if name == "cascade":
        return CascadeJudge(ClassifierJudge(JevClient(), name="jev"), LLMJudge())
    raise SystemExit(f"unknown judge: {name}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="lineage")
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("trace", help="trace one claim back through its sources",
                       description="lineage trace CORPUS_DIR DOC_ID CLAIM, or lineage trace URL CLAIM")
    t.add_argument("corpus", help="a local corpus folder, or the URL of a page or paper")
    t.add_argument("doc", help="document id in the corpus (or, with a URL, the claim)")
    t.add_argument("claim", nargs="?", help="words from the claim to trace")
    t.add_argument("--judge", default="heuristic")
    t.add_argument("--extract", default="rules", choices=["rules", "llm"],
                   help="how to find the claim: one per sentence (rules) or split compound sentences (llm)")
    t.add_argument("--json", action="store_true")
    _web_args(t)

    d = sub.add_parser("doc", help="trace every cited claim in a document",
                       description="lineage doc CORPUS_DIR DOC_ID, or lineage doc URL")
    d.add_argument("corpus", help="a local corpus folder, or the URL of a page or paper")
    d.add_argument("doc", nargs="?")
    d.add_argument("--judge", default="heuristic")
    d.add_argument("--extract", default="rules", choices=["rules", "llm"],
                   help="one claim per sentence (rules) or split compound sentences (llm)")
    _web_args(d)

    o = sub.add_parser("ocr", help="read an image, a folder of slides or a video and show what Lineage reads")
    o.add_argument("path")
    _web_args(o)

    f = sub.add_parser("fetch", help="fetch one URL and show what Lineage reads from it")
    f.add_argument("url")
    f.add_argument("--text", action="store_true", help="print the extracted text")
    _web_args(f)

    e = sub.add_parser("eval", help="planted-distortion evaluation")
    e.add_argument("--judge", default="heuristic")

    tg = sub.add_parser("telephone", help="telephone-game evaluation: one-step checking vs tracing to the origin")
    tg.add_argument("--judge", default="heuristic")
    tg.add_argument("--out", help="also write every judgement to this JSON file")

    for p in (t, d, e, tg):
        g = p.add_argument_group("model calls and spending")
        g.add_argument("--budget", type=float, help="stop before this run spends more than this many US$ "
                       "(default $LINEAGE_BUDGET_USD)")
        g.add_argument("--monthly-budget", type=float, help="stop before this month's logged spend passes "
                       "this many US$ (default $LINEAGE_MONTHLY_BUDGET_USD)")
        g.add_argument("--log", help="call log file (default ~/.cache/lineage/calls.jsonl or $LINEAGE_LOG)")

    co = sub.add_parser("costs", help="summarise logged model calls and their estimated cost")
    co.add_argument("--log", help="call log file (default ~/.cache/lineage/calls.jsonl or $LINEAGE_LOG)")
    co.add_argument("--month", help="only this month, e.g. 2026-11")
    co.add_argument("--run", help="only this run id")

    a = ap.parse_args(argv)
    if a.cmd == "costs":
        recs = calllog.read_log(a.log or calllog.DEFAULT_LOG)
        recs = [r for r in recs if (not a.month or r.ts.startswith(a.month)) and (not a.run or r.run == a.run)]
        print(calllog.format_summary(recs))
        return 0
    if a.cmd == "fetch":
        return _fetch_cmd(a)
    if a.cmd == "ocr":
        with calllog.use(calllog.CallLog.from_env(calllog.DEFAULT_LOG)):
            return _ocr_cmd(a)

    log = calllog.CallLog.from_env(a.log or calllog.DEFAULT_LOG,
                                   **{k: v for k, v in (("budget", a.budget),
                                                        ("monthly_budget", a.monthly_budget)) if v is not None})
    try:
        with calllog.use(log):
            return _run(a)
    except calllog.BudgetExceeded as ex:
        print(f"stopped: {ex}", file=sys.stderr)
        return 2
    finally:
        parts = []
        if log.records:
            parts.append(f"model calls: {len(log.records)}, estimated cost ${log.spent:.4f} "
                         f"(run {log.run_id}; see `lineage costs`)")
        if corpus := getattr(a, "_web", None):
            parts.append(f"network requests: {corpus.client.requests}, cache hits: {corpus.cache.hits}")
        if parts:
            print("\n[" + "; ".join(parts) + "]", file=sys.stderr)


def _run(a) -> int:
    if a.cmd == "eval":
        from .eval import run
        print(run(make_judge(a.judge)))
        return 0
    if a.cmd == "telephone":
        from .telephone import run as run_telephone
        print(run_telephone(make_judge(a.judge), a.out))
        return 0

    media = not _is_url(a.corpus) and _is_media(a.corpus)
    if _is_url(a.corpus) or media:
        if a.cmd == "trace":
            if a.claim is not None:
                raise SystemExit("with a URL, image or video, give only the claim: lineage trace PATH CLAIM")
            a.claim = a.doc
        corpus, a.doc = _media_corpus(a) if media else _web_corpus(a)
        a._web = corpus
    else:
        if a.doc is None or (a.cmd == "trace" and a.claim is None):
            raise SystemExit("usage: lineage %s CORPUS_DIR DOC_ID%s" % (a.cmd, " CLAIM" if a.cmd == "trace" else ""))
        corpus = Corpus.from_dir(a.corpus)
    judge = make_judge(a.judge)
    extractor = make_extractor(a.extract)
    try:
        if a.cmd == "trace":
            tree = trace(corpus, a.doc, a.claim, judge, extractor=extractor)
            print(tree.to_json(indent=2) if a.json else render(tree))
            return 0

        doc = corpus.get(a.doc)
        counts: dict[str, int] = {}
        for c in extractor.extract(doc.text, a.doc):
            if c.kind.value == "opinion":
                continue
            status = trace_claim(corpus, a.doc, c, judge).status if c.citations else "no_source"
            counts[status] = counts.get(status, 0) + 1
            mark = " (split)" if c.from_sentence else ""
            print(f"[{LABELS[status]:>13}] {c.text}{mark}")
        print("\n" + ", ".join(f"{n} {LABELS[k].lower()}" for k, n in counts.items()))
        return 0
    finally:
        for w in getattr(extractor, "warnings", []):
            print(f"warning: {w}", file=sys.stderr)


def _is_url(s: str) -> bool:
    return s.startswith(("http://", "https://"))


def _web_args(p):
    m = p.add_argument_group("pictures and videos")
    m.add_argument("--ocr", default="tesseract", choices=["tesseract", "claude"],
                   help="read text with local Tesseract (free) or Claude's vision (paid, logged)")
    m.add_argument("--source", action="append", default=[],
                   help="a link to the source the post relies on (repeatable)")
    m.add_argument("--every", type=float, default=2.0, help="video: read a frame at least every N seconds")
    g = p.add_argument_group("fetching (for URLs)")
    g.add_argument("--refresh", action="store_true", help="ignore the cache and fetch again")
    g.add_argument("--cache-dir", help="cache folder (default ~/.cache/lineage or $LINEAGE_CACHE_DIR)")
    g.add_argument("--abstract-only", action="store_true", help="do not download paper PDFs")


def _is_media(arg: str) -> bool:
    try:
        from .media import is_media_path
    except ImportError:
        return False
    return is_media_path(arg)


def _media_corpus(a):
    from .fetch import Cache, WebCorpus
    from .media import load_post, make_engine

    corpus = WebCorpus(cache=Cache(a.cache_dir, refresh=a.refresh), full_text=not a.abstract_only)
    try:
        data = load_post(a.corpus, make_engine(a.ocr), user_sources=a.source, every=a.every)
    except RuntimeError as e:
        raise SystemExit(str(e))
    if not data["text"]:
        raise SystemExit(f"no text found in {a.corpus}")
    return corpus, corpus.add_document(data)


def _ocr_cmd(a) -> int:
    from .media import load_post, make_engine

    try:
        data = load_post(a.path, make_engine(a.ocr), user_sources=a.source, every=a.every)
    except RuntimeError as e:
        raise SystemExit(str(e))
    conf = data["mean_confidence"]
    print(f"{data['title']}  ({data['kind']}, read with {a.ocr}"
          f"{f', mean word confidence {conf:.0f}%' if conf is not None else ''})")
    for u in data["units"]:
        print(f"\n[{u['label']}]\n{u['text'] or '(no text)'}")
    if data["uncertain"]:
        print("\nRead with low confidence: " + ", ".join(data["uncertain"]))
    print("\nSources found: " + (", ".join(l.removeprefix("ref:") + (" (name only)" if l.startswith("ref:") else "")
                                           for l in data["links"]) or "none"))
    claims = extract_claims(data["text"], "post")
    print(f"{len(claims)} claims, {sum(1 for c in claims if c.citations)} with a source")
    return 0


def _web_corpus(a):
    from .fetch import Cache, FetchError, WebCorpus

    corpus = WebCorpus(cache=Cache(a.cache_dir, refresh=a.refresh), full_text=not a.abstract_only)
    try:
        sid = corpus.add(a.corpus)
    except FetchError as e:
        raise SystemExit(f"could not fetch {e.url}: {e.reason}")
    return corpus, sid


def _fetch_cmd(a) -> int:
    corpus, sid = _web_corpus(argparse.Namespace(**{**vars(a), "corpus": a.url}))
    doc = corpus.get(sid)
    s = doc.source
    claims = extract_claims(doc.text, sid)
    cited = sorted({c for cl in claims for c in cl.citations})
    print(f"{s.title}\n  {s.url}\n  kind: {s.kind}   date: {s.date or 'undated'}   "
          f"text: {s.text_scope}, {len(doc.text.split())} words{'   RETRACTED' if s.retracted else ''}")
    print(f"  {len(claims)} claims, {sum(1 for c in claims if c.citations)} with citations, {len(cited)} cited sources")
    for c in cited:
        print(f"    [{c}] {corpus.describe(c)}")
    if a.text:
        print("\n" + doc.text)
    print(f"\n(network requests: {corpus.client.requests}, cache hits: {corpus.cache.hits})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
