"""
Agent evals for VerityRAG: deterministic, code-graded, no API key.

    python -m verityrag.agent_eval --quick --check     # CI gate, about a minute
    python -m verityrag.agent_eval --full              # every question and the ablations

See docs/agent-evals.md. The pieces: tasks.py builds the questions and edits,
graders.py judges answers and traces, suites/ holds one module per question
the evals ask, gate.py compares a run with data/agent_eval/baseline.json.
"""
from .runner import main, run_suites

__all__ = ["main", "run_suites"]
