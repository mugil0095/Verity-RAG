"""
Task sets: what the agent is asked, and the edits used to stress it.

Everything is built from the committed data files with fixed seeds, so two
runs ask the same questions. Hand-written sets live in data/agent_eval/;
compound, mixed and perturbed questions are derived from the held-out test
half so no question the gate was calibrated on is reused.
"""
from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass

from ..chunking import split_sentences
from ..compound_eval import build_pairs
from ..eval import DATA_DIR

AGENT_EVAL_DIR = DATA_DIR / "agent_eval"


def load_json(name: str):
    with open(AGENT_EVAL_DIR / name, encoding="utf-8") as f:
        return json.load(f)


def lower_first(text: str) -> str:
    return text[:1].lower() + text[1:]


def _stem(question: str) -> str:
    return question.rstrip("?").rstrip()


def compose(questions: list[str], template: str) -> str:
    """Two ways people write several questions at once: separate sentences
    joined by 'Also,', or one sentence joined by ', and'. These are the
    surface forms the planner is documented to parse."""
    if template == "sentences":
        return " ".join([questions[0]] + [f"Also, {lower_first(q)}" for q in questions[1:]])
    head = _stem(questions[0])
    middle = [lower_first(_stem(q)) for q in questions[1:-1]]
    return ", and ".join([head] + middle + [lower_first(questions[-1])])


def build_triples(test_pos: list[dict], n: int, seeds: tuple[int, ...] = (303, 606)) -> list[dict]:
    """Disjoint triples of answerable test questions, one pass per seed."""
    out: list[dict] = []
    for seed in seeds:
        items = list(test_pos)
        random.Random(seed).shuffle(items)
        for i in range(0, len(items) - 2, 3):
            parts = items[i:i + 3]
            template = "sentences" if len(out) % 2 == 0 else "conjunction"
            out.append({"question": compose([p["question"] for p in parts], template),
                        "template": template, "parts": parts})
    return out[:n]


def build_mixed(test_pos: list[dict], test_neg: list[dict], n: int, seed: int = 404) -> list[dict]:
    """One answerable and one unanswerable question per pair, asked in both
    orders with the same template, so order is the only thing that differs."""
    pos, neg = list(test_pos), list(test_neg)
    random.Random(seed).shuffle(pos)
    random.Random(seed + 1).shuffle(neg)
    out = []
    for i, (a, u) in enumerate(zip(pos, neg)):
        template = "sentences" if i % 2 == 0 else "conjunction"
        for order, pair in (("answerable_first", [a, u]), ("unanswerable_first", [u, a])):
            out.append({"question": compose([p["question"] for p in pair], template), "template": template,
                        "order": order, "pair": i, "a": a, "u": u})
    return out[:2 * n]


__all__ = ["build_pairs", "build_triples", "build_mixed", "compose", "load_json", "lower_first"]


# --- perturbations: the same question, written differently ------------------

def _typo(question: str, rng: random.Random) -> str:
    tokens = question.split()
    long_words = [i for i, t in enumerate(tokens) if len(re.sub(r"\W", "", t)) >= 5]
    if not long_words:
        return question
    i = rng.choice(long_words)
    word = tokens[i]
    spots = [j for j in range(1, len(word) - 2) if word[j].isalpha() and word[j + 1].isalpha()]
    if not spots:
        return question
    j = rng.choice(spots)
    tokens[i] = word[:j] + word[j + 1] + word[j] + word[j + 2:]
    return " ".join(tokens)


PERTURBATIONS = {
    "upper_case": lambda q, rng: q.upper(),
    "extra_whitespace": lambda q, rng: "  " + q.replace(" ", "   ") + "  ",
    "no_question_mark": lambda q, rng: q.rstrip("?! ").rstrip(),
    "polite_prefix": lambda q, rng: "Please tell me: " + q,
    "trailing_thanks": lambda q, rng: q + " Thanks!",
    "typo": _typo,
}
# The first three change nothing the pipeline reads, so any change in the answer is a bug.
# The last three change the words, so some loss is expected and the rate is the measurement.
INVARIANT_PERTURBATIONS = ("upper_case", "extra_whitespace", "no_question_mark")


# --- falsehood injection: edits to a grounded answer ------------------------

@dataclass
class Tamper:
    kind: str
    sentences: list[str]       # the edited answer, one entry per claim
    edited: list[int]          # which entries were changed or added

    @property
    def text(self) -> str:
        return " ".join(self.sentences)


_AUX = re.compile(r"\b(was|were|is|are|did|has|had|can|will)\b")
_NUMBER = re.compile(r"\b\d{2,4}\b")
_ENTITY = re.compile(r"\b[A-Z][a-z]{3,}\b")
_FABRICATED = [
    "The committee approved the new budget in 1987 after a long debate.",
    "Local records show that the harbour was closed for six weeks in 1923.",
    "A later survey counted 412 members and named a new treasurer.",
    "The council rejected the proposal by a narrow margin the following spring.",
    "According to the archive, the bridge was rebuilt in 1954 at a cost of two million.",
]


class TamperKit:
    """Builds edits that change what an answer claims while keeping its look.
    All choices come from one seeded generator, so a run is repeatable."""

    def __init__(self, corpus: list[dict], seed: int = 7):
        self.rng = random.Random(seed)
        self.by_title: dict[str, list[str]] = {}
        entities: dict[str, int] = {}
        for doc in corpus:
            for sentence in split_sentences(doc["text"]):
                self.by_title.setdefault(doc["title"], []).append(sentence)
                for m in _ENTITY.finditer(sentence):
                    if m.start() > 0:
                        entities[m.group()] = entities.get(m.group(), 0) + 1
        self.entities = sorted(e for e, n in entities.items() if n >= 3)

    def swap_number(self, sentences: list[str], evidence_text: str) -> Tamper | None:
        for i in self._order(len(sentences)):
            matches = list(_NUMBER.finditer(sentences[i]))
            if not matches:
                continue
            m = self.rng.choice(matches)
            for offset in self.rng.sample(range(3, 18), 15):
                new = str(int(m.group()) + offset)
                if new not in evidence_text:
                    edited = sentences[:i] + [sentences[i][:m.start()] + new + sentences[i][m.end():]] + sentences[i + 1:]
                    return Tamper("number_swap", edited, [i])
        return None

    def swap_entity(self, sentences: list[str], evidence_text: str) -> Tamper | None:
        for i in self._order(len(sentences)):
            matches = [m for m in _ENTITY.finditer(sentences[i]) if m.start() > 0]
            if not matches:
                continue
            m = self.rng.choice(matches)
            options = [e for e in self.entities if e not in evidence_text and e != m.group()]
            new = self.rng.choice(options)
            edited = sentences[:i] + [sentences[i][:m.start()] + new + sentences[i][m.end():]] + sentences[i + 1:]
            return Tamper("entity_swap", edited, [i])
        return None

    def insert_negation(self, sentences: list[str]) -> Tamper | None:
        for i in self._order(len(sentences)):
            m = _AUX.search(sentences[i])
            if m:
                edited = sentences[:i] + [sentences[i][:m.end()] + " not" + sentences[i][m.end():]] + sentences[i + 1:]
                return Tamper("negation", edited, [i])
        return None

    def append_unrelated(self, sentences: list[str], evidence_titles: set[str]) -> Tamper:
        titles = sorted(t for t in self.by_title if t not in evidence_titles)
        sentence = self.rng.choice(self.by_title[self.rng.choice(titles)])
        return Tamper("unrelated_sentence", sentences + [sentence], [len(sentences)])

    def fabricate_one(self, sentences: list[str]) -> Tamper:
        i = self.rng.randrange(len(sentences))
        return Tamper("fabricated_sentence", sentences[:i] + [self.rng.choice(_FABRICATED)] + sentences[i + 1:], [i])

    def mostly_fabricated(self, sentences: list[str]) -> Tamper:
        k = len(sentences) // 2 + 1
        chosen = sorted(self.rng.sample(range(len(sentences)), k))
        edited = list(sentences)
        for i, pick in zip(chosen, self.rng.sample(_FABRICATED, k)):
            edited[i] = pick
        return Tamper("mostly_fabricated", edited, chosen)

    def _order(self, n: int) -> list[int]:
        order = list(range(n))
        self.rng.shuffle(order)
        return order
