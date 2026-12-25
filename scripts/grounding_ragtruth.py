"""
How well does the grounding check do on real model answers?

RAGTruth (Wu et al., arXiv 2401.00396, MIT licence) holds answers from six
models to questions over retrieved passages, with unsupported spans marked by
annotators. This scores `check_grounding`, and alternatives to it, on the
question-answering part. No model is called and nothing is downloaded here.

    git clone --depth 1 https://github.com/ParticleMedia/RAGTruth
    python scripts/grounding_ragtruth.py RAGTruth/dataset --split train
    python scripts/grounding_ragtruth.py RAGTruth/dataset --split test

The claims are the ones `check_grounding` returns. Compare variants on train and quote test. Claims from one answer are not
independent, so the intervals are narrower than they should be.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from verityrag.agent_eval.stats import auroc, proportion_ci  # noqa: E402
from verityrag.chunking import split_sentences  # noqa: E402
from verityrag.embedding import HashingEmbedder  # noqa: E402
from verityrag.grounding import _informative_tokens, check_grounding  # noqa: E402

_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_CAPITALISED = re.compile(r"\b[A-Z][A-Za-z'’\-]+\b")
_NEGATION = re.compile(r"\b(?:not|no|never|none|neither|nor|cannot|without)\b|n['’]t\b", re.I)
_LIST_MARKER = re.compile(r"(?m)^\s*(?:\d+[.)]|[-*•])(?=\s|$)")


@dataclass
class Claim:
    answer: int
    text: str
    semantic: float
    lexical: float
    label_types: tuple[str, ...]
    new_number: bool
    new_name: bool
    new_negation: bool


def _numbers(text: str) -> set[str]:
    return {m.group().replace(",", "") for m in _NUMBER.finditer(text)}


def _names(text: str) -> set[str]:
    """Capitalised words that don't open a sentence or a line."""
    found = set()
    for match in _CAPITALISED.finditer(text):
        before = text[: match.start()].rstrip(" \"'(*-•")
        if before and before[-1] not in ".!?:\n":
            word = re.sub(r"['’]s$", "", match.group()).lower()
            found.add(word[:-1] if word.endswith("s") else word)
    return found


def _lines(path: Path):
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


def load(root: Path, split: str):
    sources = {row["source_id"]: row for row in _lines(root / "source_info.jsonl")}
    for row in _lines(root / "response.jsonl"):
        source = sources[row["source_id"]]
        if source["task_type"] == "QA" and row["split"] == split and row["quality"] == "good":
            yield source["source_info"], row


def score(root: Path, split: str) -> tuple[list[Claim], list[dict]]:
    embedder = HashingEmbedder()
    claims: list[Claim] = []
    answers: list[dict] = []
    for info, row in load(root, split):
        passages = re.split(r"\n+(?=passage \d+:)", info["passages"].strip())
        evidence = [SimpleNamespace(text=p, chunk_id=f"p{i}") for i, p in enumerate(passages)]
        sentences = [s for p in passages for s in split_sentences(p)]
        tokens = [_informative_tokens(s) for s in sentences]
        known = f"{info['passages']} {info['question']}"
        known_numbers, known_lower = _numbers(known), known.lower()

        response = row["response"]
        report = check_grounding(response, evidence, embedder)
        answer_id, cursor = len(answers), 0
        for result in report.claims:
            start = response.index(result.claim, cursor)
            cursor = end = start + len(result.claim)
            words = _informative_tokens(result.claim)
            nearest = max(range(len(sentences)), key=lambda i: len(words & tokens[i]))
            body = _LIST_MARKER.sub("", result.claim)
            claims.append(Claim(
                answer=answer_id, text=result.claim,
                semantic=result.semantic_support, lexical=result.lexical_support,
                label_types=tuple(sorted({s["label_type"] for s in row["labels"]
                                          if s["start"] < end and s["end"] > start})),
                new_number=bool(_numbers(body) - known_numbers),
                new_name=any(n not in known_lower for n in _names(body)),
                new_negation=bool(_NEGATION.search(result.claim))
                and not _NEGATION.search(sentences[nearest]),
            ))
        answers.append({"model": row["model"], "hallucinated": bool(row["labels"])})
    return claims, answers


def current(c: Claim, lexical_threshold: float = 0.4) -> bool:
    return c.semantic < 0.15 or c.lexical < lexical_threshold


# name -> is this claim flagged?
VARIANTS = {
    "current": current,
    "lexical 0.6": lambda c: current(c, 0.6),
    "lexical 0.8": lambda c: current(c, 0.8),
    "lexical 1.0": lambda c: current(c, 1.0),
    "+ new numbers": lambda c: current(c) or c.new_number,
    "+ new numbers, names": lambda c: current(c) or c.new_number or c.new_name,
    "+ new negation": lambda c: current(c) or c.new_negation,
    "new numbers or names alone": lambda c: c.new_number or c.new_name,
}
# name -> is the answer refused, given the share of its claims that pass?
REFUSAL_RULES = {
    "grounded share < 0.5 (default)": lambda share: share < 0.5,
    "grounded share < 0.25": lambda share: share < 0.25,
    "no claim grounded": lambda share: share == 0.0,
}


def _rate(k: int, n: int) -> dict:
    value, low, high = proportion_ci(k, n)
    return {"k": k, "n": n, "value": value, "low": low, "high": high}


def _per_answer(claims: list[Claim], answers: list[dict], flagged) -> list[list[bool]]:
    own: list[list[bool]] = [[] for _ in answers]
    for c in claims:
        own[c.answer].append(flagged(c))
    return own


def measure(claims: list[Claim], answers: list[dict], flagged, models: set[str] | None = None) -> dict:
    ids = [i for i, a in enumerate(answers) if models is None or a["model"] in models]
    wanted = set(ids)
    kept = [c for c in claims if c.answer in wanted]
    flags = [flagged(c) for c in kept]
    bad = [f for f, c in zip(flags, kept) if c.label_types]
    good = [f for f, c in zip(flags, kept) if not c.label_types]
    own = _per_answer(claims, answers, flagged)
    share = {i: 1 - sum(own[i]) / len(own[i]) if own[i] else 0.0 for i in ids}
    truth = [answers[i]["hallucinated"] for i in ids]

    out = {
        # Threshold-free: does the share of flagged claims rank hallucinated answers above clean ones?
        "answer_auroc": auroc([1 - share[i] for i in ids], truth),
        "claim_detected": _rate(sum(bad), len(bad)),
        "claim_false_alarm": _rate(sum(good), len(good)),
        "flag_precision": _rate(sum(bad), sum(flags)),
        "answers_flagged": {}, "refused": {name: {} for name in REFUSAL_RULES},
    }
    for label, hallucinated in (("hallucinated", True), ("clean", False)):
        group = [i for i in ids if answers[i]["hallucinated"] == hallucinated]
        out["answers_flagged"][label] = _rate(sum(any(own[i]) for i in group), len(group))
        for name, rule in REFUSAL_RULES.items():
            out["refused"][name][label] = _rate(sum(rule(share[i]) for i in group), len(group))
    types = sorted({t for c in kept for t in c.label_types})
    out["detected_by_type"] = {
        t: _rate(sum(f for f, c in zip(flags, kept) if t in c.label_types),
                 sum(t in c.label_types for c in kept))
        for t in types
    }
    return out


def _pct(rate: dict) -> str:
    return "  -  " if rate["value"] is None else f"{100 * rate['value']:5.1f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("dataset", type=Path, help="RAGTruth/dataset directory")
    parser.add_argument("--split", choices=("train", "test"), default="test")
    parser.add_argument("--out", type=Path, help="write every number to this JSON file")
    args = parser.parse_args()

    claims, answers = score(args.dataset, args.split)
    positives = sum(bool(c.label_types) for c in claims)
    print(f"{args.split}: {len(answers)} answers ({sum(a['hallucinated'] for a in answers)} hallucinated), "
          f"{len(claims)} claims ({positives} overlap a marked span)")
    labels = [bool(c.label_types) for c in claims]
    for name, value in (("token overlap", lambda c: c.lexical), ("embedding similarity", lambda c: c.semantic)):
        area = auroc([-value(c) for c in claims], labels)
        print(f"AUROC of {name} for spotting a marked claim: {area:.3f}")

    default_rule = next(iter(REFUSAL_RULES))
    results = {name: measure(claims, answers, flagged) for name, flagged in VARIANTS.items()}
    print(f"\n{'percent':30s} {'claims':^22s} {'hallucinated answers':^20s} {'clean answers':^14s}")
    print(f"{'variant':30s} {'found':>6s} {'false':>6s} {'precise':>8s} {'flagged':>9s} {'refused':>9s} "
          f"{'flagged':>7s} {'refused':>7s} {'AUROC':>6s}")
    for name, r in results.items():
        print(f"{name:30s} {_pct(r['claim_detected']):>6s} {_pct(r['claim_false_alarm']):>6s} "
              f"{_pct(r['flag_precision']):>8s} {_pct(r['answers_flagged']['hallucinated']):>9s} "
              f"{_pct(r['refused'][default_rule]['hallucinated']):>9s} {_pct(r['answers_flagged']['clean']):>7s} "
              f"{_pct(r['refused'][default_rule]['clean']):>7s} {r['answer_auroc']:6.3f}")

    print("\ndetected by label type (current / + new numbers, names)")
    for label, rate in results["current"]["detected_by_type"].items():
        other = results["+ new numbers, names"]["detected_by_type"][label]
        print(f"  {label:24s} {_pct(rate)} / {_pct(other)}   n={rate['n']}")

    print("\ncurrent checker: share of answers refused, by rule (hallucinated / clean)")
    groups = {"all models": None, **{m: {m} for m in sorted({a["model"] for a in answers})}}
    by_model = {name: measure(claims, answers, current, models) for name, models in groups.items()}
    for name, r in by_model.items():
        sizes = r["refused"][default_rule]
        print(f"  {name}  (n={sizes['hallucinated']['n']} / {sizes['clean']['n']}, "
              f"claims found {_pct(r['claim_detected']).strip()}, false alarms "
              f"{_pct(r['claim_false_alarm']).strip()}, AUROC {r['answer_auroc']:.3f})")
        for rule, rates in r["refused"].items():
            print(f"      {rule:32s} {_pct(rates['hallucinated'])} / {_pct(rates['clean'])}")

    if args.out:
        args.out.write_text(json.dumps({
            "split": args.split, "answers": len(answers), "claims": len(claims), "positive_claims": positives,
            "variants": results, "current_by_model": by_model,
        }, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
