"""
Run state shared by the suites: pipelines built once, every question asked
once, every answer kept with its full trace.

Keeping the transcripts is the point. A metric says a number moved; the
stored Run says which question moved it and what the agent did.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from ..agent import AgentController, AgentResult, Retrieval
from ..chunking import split_sentences
from ..eval import EvalSetup, _load, build_eval_setup
from .stats import proportion_ci

# Pipelines the ablations need. Variants that only flip a switch share a pipeline.
SETUPS = {
    "full": dict(use_reranker=True, calibrate=True),
    "uncalibrated": dict(use_reranker=True, calibrate=False),
    "no_reranker": dict(use_reranker=False, calibrate=True),
}


@dataclass(frozen=True)
class Variant:
    setup: str = "full"
    multi_agent: bool = True
    max_hops: int | None = None   # None keeps the pipeline's own value; 0 turns reformulation off

    def hops(self, default: int) -> int:
        return default if self.max_hops is None else self.max_hops


VARIANTS = {
    "default": Variant(),
    "single_agent": Variant(multi_agent=False),
    "one_hop": Variant(max_hops=1),
    "no_reformulation": Variant(max_hops=0),
    "uncalibrated_gate": Variant(setup="uncalibrated"),
    "no_reranker": Variant(setup="no_reranker"),
}

SIZES = {
    "quick": dict(triples=20, mixed_pairs=25, robustness=30, verifier=50, determinism=25),
    "full": dict(triples=50, mixed_pairs=75, robustness=75, verifier=150, determinism=60),
}


@dataclass
class Metric:
    name: str
    value: float | None
    n: int | None = None
    k: int | None = None
    lo: float | None = None
    hi: float | None = None
    better: str = "higher"        # "higher" | "lower" | "info" (info is reported, never gated)
    tier: str = "regression"      # "regression": should hold. "capability": headroom is expected.
    note: str = ""

    @classmethod
    def rate(cls, name: str, k: int, n: int, better: str = "higher", tier: str = "regression", note: str = ""):
        value, lo, hi = proportion_ci(k, n)
        return cls(name, value, n, k, lo, hi, better, tier, note)

    @classmethod
    def scalar(cls, name: str, value: float | None, better: str = "info", tier: str = "regression",
               note: str = "", n: int | None = None, ci: tuple[float, float] | None = None):
        lo, hi = ci if ci else (None, None)
        return cls(name, value, n, None, lo, hi, better, tier, note)

    @classmethod
    def count(cls, name: str, k: int, n: int | None = None, note: str = ""):
        """A count that should be zero, such as invariant violations."""
        return cls(name, float(k), n, k, None, None, "lower", "regression", note)


@dataclass
class SuiteResult:
    name: str
    metrics: list[Metric] = field(default_factory=list)
    failures: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    extra: dict = field(default_factory=dict)   # curves and sweeps for the report, never gated
    seconds: float = 0.0


@dataclass
class Run:
    question: str
    result: AgentResult | None
    retrievals: list[tuple[str, Retrieval]]
    latency_s: float
    error: str | None = None


class _Recorder:
    """Wraps AgentController.retrieve on one instance so each query keeps the
    Retrieval objects it produced (candidates, gate decision), which the
    production result does not expose. Nothing else about the agent changes."""

    def __init__(self, agent: AgentController):
        self.calls: list[tuple[str, Retrieval]] = []
        self._original = agent.retrieve
        agent.retrieve = self  # type: ignore[method-assign]

    def __call__(self, query: str) -> Retrieval:
        retrieval = self._original(query)
        self.calls.append((query, retrieval))
        return retrieval


@dataclass
class Built:
    setup: EvalSetup
    recorder: _Recorder
    default_hops: int
    index_ids: set[str]
    sentences: list[str]          # every sentence in the index, longest first
    seconds: float


class Context:
    def __init__(self, mode: str = "quick", trials: int = 1, verbose: bool = True):
        if mode not in SIZES:
            raise ValueError(f"mode must be one of {sorted(SIZES)}")
        self.mode, self.trials, self.verbose = mode, trials, verbose
        self.sizes = SIZES[mode]
        self._built: dict[str, Built] = {}
        self._runs: dict[tuple, Run] = {}
        self._corpus: list[dict] | None = None

    def log(self, message: str) -> None:
        if self.verbose:
            print(message, flush=True)

    def corpus(self) -> list[dict]:
        if self._corpus is None:
            self._corpus = _load("corpus.json")
        return self._corpus

    def build(self, key: str = "full") -> Built:
        if key not in self._built:
            self.log(f"  building pipeline '{key}'")
            t0 = time.time()
            setup = build_eval_setup(verbose=False, **SETUPS[key])
            agent = setup.pipeline.agent
            snapshot = setup.pipeline.index.snapshot()
            self._built[key] = Built(
                setup=setup, recorder=_Recorder(agent), default_hops=agent.max_hops,
                index_ids={ic.chunk.chunk_id for ic in snapshot},
                sentences=sorted({s for ic in snapshot for s in split_sentences(ic.chunk.text)}, key=len, reverse=True),
                seconds=time.time() - t0)
        return self._built[key]

    @property
    def default(self) -> Built:
        return self.build("full")

    @property
    def test_pos(self) -> list[dict]:
        return self.default.setup.test_pos

    @property
    def test_neg(self) -> list[dict]:
        return self.default.setup.test_neg

    def ask(self, question: str, variant: str = "default", trial: int = 0) -> Run:
        """Ask through the production entry point, VerityRAGPipeline.query,
        and keep everything. A crash is recorded on the Run, not raised."""
        key = (variant, question, trial)
        if key not in self._runs:
            spec = VARIANTS[variant]
            built = self.build(spec.setup)
            pipeline = built.setup.pipeline
            pipeline.multi_agent = spec.multi_agent
            pipeline.agent.max_hops = spec.hops(built.default_hops)
            built.recorder.calls.clear()
            t0 = time.perf_counter()
            try:
                result, error = pipeline.query(question), None
            except Exception as exc:  # noqa: BLE001 - a crash is a result to grade
                result, error = None, f"{type(exc).__name__}: {exc}"
            self._runs[key] = Run(question, result, list(built.recorder.calls), time.perf_counter() - t0, error)
        return self._runs[key]

    def history(self) -> list[tuple[str, int, Run]]:
        """Every question asked so far as (variant, trial, run)."""
        return [(v, t, r) for (v, _q, t), r in self._runs.items()]
