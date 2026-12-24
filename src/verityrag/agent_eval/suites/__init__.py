"""Suites in the order they run. Later suites read the transcripts earlier ones leave in the Context."""
from . import ablation, calibration, compound, outcome, planner, probes, robustness, trajectory, verifier

ORDER = [planner, outcome, compound, probes, robustness, calibration, verifier, ablation, trajectory]
FULL_ONLY = {"ablation"}
BY_NAME = {s.NAME: s for s in ORDER}

SUMMARY = {
    "planner": "splits what should be split, leaves the rest whole",
    "outcome": "held-out answerable and unanswerable questions, graded on what the user sees",
    "compound": "two-part, three-part and mixed answerable/unanswerable questions",
    "probes": "off-topic probes and edge inputs",
    "robustness": "the same question written six ways",
    "calibration": "gate confidence against whether the evidence holds the answer",
    "verifier": "edits injected into grounded answers, does the grounding check notice",
    "ablation": "default agent against four ablated variants (full mode only)",
    "trajectory": "invariants over every transcript, and replay determinism",
}
