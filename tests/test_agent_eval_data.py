"""The hand-written task files the agent evals read.

A probe that the corpus can answer would be graded as a failure when the agent
answers it, so the files are checked against the corpus as well as their schema.
"""
import json
import random

import pytest

from verityrag.agent_eval import tasks
from verityrag.eval import DATA_DIR

PLANNER_TIERS = {"regression", "capability"}
PROBE_CATEGORIES = {"general_knowledge", "live_or_personal", "code_and_math", "chitchat", "adjacent_absent"}


@pytest.fixture(scope="module")
def corpus_text():
    with open(DATA_DIR / "corpus.json", encoding="utf-8") as f:
        return "\n".join(d["text"] for d in json.load(f)).lower()


@pytest.fixture(scope="module")
def planner_cases():
    return tasks.load_json("planner_cases.json")


@pytest.fixture(scope="module")
def probes():
    return tasks.load_json("probes.json")


def test_planner_cases_have_a_schema(planner_cases):
    for c in planner_cases:
        assert set(c) >= {"question", "expected_parts", "category", "tier"}, c
        assert c["tier"] in PLANNER_TIERS, c
        assert isinstance(c["expected_parts"], int) and 0 <= c["expected_parts"] <= 6, c
        if "expected" in c:
            assert len(c["expected"]) == c["expected_parts"], c


def test_planner_cases_are_unique_and_both_tiers_are_populated(planner_cases):
    questions = [c["question"] for c in planner_cases]
    assert len(questions) == len(set(questions))
    for tier in PLANNER_TIERS:
        assert sum(c["tier"] == tier for c in planner_cases) >= 10, tier


def test_the_regression_tier_asks_for_nothing_the_planner_does_not_document(planner_cases):
    # A regression case is behaviour the planner promises. These categories are the ones
    # its own docstring and docs/multi-agent.md say it does not handle.
    capability_only = {"pronoun_with_number", "definite_description_back_reference", "ordinal_back_reference",
                       "demonstrative_back_reference", "locative_back_reference", "imperative", "terse_fragments",
                       "non_question_first_part"}
    wrongly_gated = [c for c in planner_cases if c["category"] in capability_only and c["tier"] == "regression"]
    assert not wrongly_gated, wrongly_gated


def test_probes_have_a_schema(probes):
    assert set(probes) == {"offtopic", "edge"}
    for p in probes["offtopic"]:
        assert set(p) == {"question", "category", "absent_terms"}, p
        assert p["category"] in PROBE_CATEGORIES, p
        assert all(t == t.lower() for t in p["absent_terms"]), p
        assert p["absent_terms"] or p["category"] in {"chitchat", "code_and_math"}, p    # nothing to look up in small talk or arithmetic
    for e in probes["edge"]:
        assert e["expect"] in {"abstain", "any"}, e
        assert ("input" in e) != ("repeat" in e), e
        if "repeat" in e:
            assert e["repeat"]["times"] >= 1 and e["repeat"]["text"], e


def test_probes_are_unique(probes):
    questions = [p["question"] for p in probes["offtopic"]]
    assert len(questions) == len(set(questions))
    ids = [e["id"] for e in probes["edge"]]
    assert len(ids) == len(set(ids))


def test_every_off_topic_probe_names_terms_the_corpus_lacks(probes, corpus_text):
    invalid = [(p["question"], t) for p in probes["offtopic"] for t in p["absent_terms"] if t in corpus_text]
    assert not invalid, f"the corpus can answer these, so refusing them is wrong: {invalid}"


def test_off_topic_probes_are_not_held_out_questions(probes):
    held_out = {r["question"].strip().lower()
                for name in ("eval_answerable.json", "eval_unanswerable.json")
                for r in json.load(open(DATA_DIR / name, encoding="utf-8"))}
    clash = [p["question"] for p in probes["offtopic"] if p["question"].strip().lower() in held_out]
    assert not clash


def test_every_category_has_enough_probes_to_report_a_rate(probes):
    counts = {c: sum(p["category"] == c for p in probes["offtopic"]) for c in PROBE_CATEGORIES}
    assert all(n >= 6 for n in counts.values()), counts


def test_perturbations_leave_the_question_recognisable():
    q = "When was the FSO Car Factory founded?"
    rng = random.Random(0)
    p = tasks.PERTURBATIONS
    assert p["upper_case"](q, rng) == q.upper()
    assert p["extra_whitespace"](q, rng).split() == q.split()
    assert not p["no_question_mark"](q, rng).endswith("?")
    assert p["polite_prefix"](q, rng).endswith(q) and p["trailing_thanks"](q, rng).startswith(q)
    typo = p["typo"](q, rng)
    assert typo != q and sorted(typo) == sorted(q)          # same letters, two swapped
    assert set(tasks.INVARIANT_PERTURBATIONS) <= set(p)


def test_the_typo_is_the_same_every_time_for_one_seed():
    q = "What signer of the Articles of Confederation was descended from Huguenots?"
    assert tasks.PERTURBATIONS["typo"](q, random.Random(5)) == tasks.PERTURBATIONS["typo"](q, random.Random(5))
