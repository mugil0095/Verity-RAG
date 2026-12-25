# Agent evals

`python -m verityrag.agent_eval` grades the agent loop, the multi-agent path and the grounding check. The tasks are the 150 held-out questions, bundles and rewordings built from them, edited answers, and 78 hand-written probes. A full run produces 2,958 transcripts and checks each one against 13 invariants. The run needs no API key, because every grader is code. A quick run takes about 80 seconds on two cores and a full run about 4 minutes, and CI runs the quick one on pushes and pull requests to `master`.

`python -m verityrag.eval` prints coverage and guard rate once. This package asks what that pair of numbers leaves out: where the misses come from, whether the agent keeps its own rules, what happens when a question is worded differently, and whether the last change made anything worse.

## Running it

```
python -m verityrag.agent_eval --quick                     # about 80 s, every suite but the ablation
python -m verityrag.agent_eval --full                      # about 4 min, larger samples plus the ablation
python -m verityrag.agent_eval --quick --check             # compare with data/agent_eval/baseline.json, exit 1 on a regression
python -m verityrag.agent_eval --suite planner probes      # a subset
python -m verityrag.agent_eval --quick --update-baseline   # after a change you meant to make
python -m verityrag.agent_eval --trials 3                  # repeats every outcome task, for a generator that varies
```

The run writes `agent_eval_report/report.md` (the tables), `report.json` (everything, with the risk-coverage and reliability curves) and `failures.jsonl`. Each line of `failures.jsonl` is one failed task with the question, what was expected, what came back and the titles of the evidence behind it. Reading that file is the fastest way to learn why a number moved, and the post's advice to read transcripts is the reason it exists.

## What it grades

| suite | question | tasks (full run) |
|---|---|---|
| planner | Does the planner split what should be split and nothing else? | 59 hand-written cases, 300 held-out singles, 74 pairs, 50 triples |
| outcome | Does the user get the right answer, or a refusal when there is none? | 75 answerable, 75 unanswerable |
| compound | Do bundled questions work through the multi-agent path? | 74 pairs, 50 triples, 150 mixed pairs |
| probes | Does the agent refuse what the corpus can't answer and survive odd input? | 62 off-topic probes, 16 edge inputs |
| robustness | Does rewording change the answer? | 6 edits of each of 150 questions |
| calibration | Does the gate's confidence rank questions by whether the evidence can answer them? | 150 questions |
| verifier | Does the grounding check notice an edited answer? | 6 kinds of edit on 145 grounded answers |
| ablation (full run only) | What does each component buy? | 5 variants, same tasks, paired tests |
| trajectory | Did the agent keep its own rules on every transcript? | every question the other suites asked, 2,958 in a full run |

The mixed pairs hold one answerable and one unanswerable question, in both orders. Off-topic probes cover general knowledge, live data, code, small talk, and questions about a covered topic that ask for a missing fact ("What was Nikola Tesla's blood type?"). Each probe lists terms that must not occur anywhere in the corpus, and `tests/test_agent_eval_data.py` fails if one does.

## Grading without a model

Anthropic Engineering's "Demystifying evals for AI agents" (Jan 9, 2026, https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents) names three grader types: code-based, model-based and human. The package uses the first. Anyone with the repo can reproduce every number, a run costs nothing, and each grader is short enough to test by feeding it a result built to fail. `tests/test_agent_eval_graders.py` builds one result that violates each of the 13 trace invariants and requires the grader to name it.

An answerable question passes when the agent answers and the gold text appears in the answer after SQuAD-style normalising (lower case, no punctuation, no articles). An unanswerable question passes when the agent abstains. The README's coverage and guard numbers use a plainer substring rule, which this package also reports; both rules count 47 of the 70 answered questions.

Trace graders check invariants only, so an agent that finds a better path stays green. A question the sufficiency gate refused must not reach the generator (with a paid LLM each generate step is a billed call). A shipped answer must have cleared the grounding bar. The note on a partial answer must name the parts that were withheld. Reading each step as a letter (P plan, R retrieve, F reformulate, G generate, M merge, A answer, B abstain), a single question must match `R(FR)*G?[AB]` and a split one `P(R(FR)*G?[AB])+M?[AB]`.

## Regression and capability metrics

The same post separates capability evals from regression evals and says a capability eval with a high pass rate can graduate into the regression suite. Every metric here has one of the two tiers. A regression metric is behaviour the code documents and should keep: invariant violations at 0, upper-casing a question changing nothing, the planner's 38 documented cases. A capability metric has room above it: refusing off-topic probes (59.7% today), flagging edited claims (0% for number swaps).

`--check` fails when a gated metric moves the wrong way by more than its tolerance. Counts that should stay at 0 have none. A rate gets the larger of 3 points and 1.5 questions, so one flipped question never fails a run. Improvements pass and are listed. A run is deterministic, so a moved number almost always means the code changed. To accept a change you meant to make, rerun with `--update-baseline` and commit `data/agent_eval/baseline.json`; the diff lists every metric that moved.

The baseline records the Python and library versions it was made on. When a check fails and the stack differs, the report says so before it lists the regressions. Latency is reported and never gated.

`--trials k` adds pass@1, pass@k (solved at least once) and pass^k (solved every time), the definitions from the same post. With the extractive generator all three equal the decision accuracy of 70.0%, because the same question always gets the same answer. They separate once an LLM generator is plugged in.

## What the evals found

The numbers come from a full run on the default stack: hashing embedder, extractive generator, calibrated gate, 75 answerable and 75 unanswerable held-out questions. Intervals are 95% Wilson.

### The rewrite loop trades refusals for answers

On seed 13, the split behind the other numbers here, the ablation makes rewriting look like pure cost. Turning it off (`max_hops=0`) keeps answerable accuracy at 47/75 and raises the guard rate from 58/75 (77.3%) to 66/75 (88.0%), with exact McNemar p = 0.008. Of 1,467 default-path transcripts, 101 (6.9%) contain a rewrite.

`scripts/split_sensitivity.py` repeats the comparison over calibration seeds 1 to 20. Rewriting rescues at least one answer on 16 of them, so seed 13 sits in a minority of 4. Summed over the 20 splits, whose test halves overlap, it rescues 45 answers, loses none and gives up 93 refusals. An average split trades 4.65 refusals for 2.25 right answers. Whether that trade is worth it depends on which error costs more to a user, so the agent keeps its default of `max_hops=2`.

A transcript shows the mechanism. "What person argues that civil disobedience is used to describe everything?" scores 0.115 on the first retrieval and is refused. The loop then appends terms from the best chunk it found and searches for "person argues that civil disobedience used first commercial steam powered". That query matches the Steam_engine article at 0.244, the gate passes it with p = 0.89, and the extractive generator answers from a passage about steam. `pipeline.calibrate_sufficiency` fits the gate on first-hop evidence only, so it probably scores rewritten evidence it never saw.

On seed 13, `max_hops=1` makes the same decisions as the default on every task, so the second rewrite never matters there. The other splits weren't checked for it.

### What the 77.3% guard rate measures

The calibrated gate does all the refusing. The shipped uncalibrated gate withholds 0 of the 75 unanswerable questions, and the calibrated one withholds 58 (McNemar p = 7e-18). Those 75 questions come from topics whose article was left out of the corpus. A question about a topic the corpus covers that asks for a fact it lacks is a different problem: the 22 such probes are withheld 2 times (9.1%, interval 3-28%). The other 40 off-topic probes are withheld 35 times (87.5%). So 77.3% holds for a missing topic and overstates the missing-fact case, where 20 of 22 probes got an answer from the nearest passage.

The split moves these headline numbers a lot. Across the 20 seeds the guard rate runs from 46/75 to 67/75 (median 56), answerable accuracy from 41/75 to 55/75 (median 46), and missing-fact refusals from 0/22 to 5/22 (median 1). Seed 13's 58/75 is one draw from that range, and the test halves of different seeds overlap.

### Where the answerable misses come from

The agent puts the gold text in its answer for 47 of 75 answerable questions (62.7%). Of the 28 that fail, 16 never had the gold text in the 6 chunks the agent kept (13 answered wrongly, 3 abstained) and 12 had it (10 answered wrongly, 2 abstained). Retrieval recall is 78.7% (59/75), and the extractive generator picks a sentence containing the gold text for 47 of those 59 (79.7%).

The gate ranks questions by whether the evidence holds the answer with AUROC 0.839 (0.767-0.900), against 0.806 for the single-threshold rule and 0.825 for the raw top-1 dense score. The rule's score sits inside the gate's interval, so 150 questions can't separate them. At 10% risk the gate covers 0.7% of questions, and the area under its risk-coverage curve is 0.367 against 0.184 for a perfect ranker. The calibrated probabilities have Brier score 0.177 and calibration error 0.159.

### The verifier misses one-word edits

The grounding check flags a claim when its embedding similarity to the evidence is under 0.15 or its token overlap is under 0.4, and it withholds an answer when fewer than half the claims pass. The verifier suite edits 145 real grounded answers and runs the check on the edited text. A number moved by 3 to 17 was flagged 0 times in 90, a swapped proper noun 0 in 137 and an inserted "not" 0 in 135. A reference check built from exact-token rules flags 90/90, 137/137 and 134/135 of the same edits, so the edits are findable. Probably one changed token in a ten-token claim leaves the overlap at 0.9, far above the 0.4 bar.

A whole invented sentence is flagged every time (145/145), and the answer still ships: 0 of 145 single fabrications push the answer under the 0.5 bar, because the other claims pass. Only edits that replace more than half the answer block it (145/145). The check raises 0 false alarms on 432 clean claims.

Raising `lexical_threshold` from 0.4 to 1.0 flags every number and entity swap and 87% of negations, with 3 false alarms in 432 claims (0.7%). Those 432 claims are verbatim quotes. An LLM paraphrases, and on real model answers the same threshold refuses 94.1% of the clean ones (next section). With the extractive generator none of this fires: the grounding score is 1.0 on 1,078 of 1,078 answers, as the README already says about the guard.

### The same check on real model answers

`scripts/grounding_ragtruth.py` runs the check on text that models wrote. The script uses the question-answering part of [RAGTruth](https://github.com/ParticleMedia/RAGTruth) (Wu et al., [arXiv 2401.00396](https://arxiv.org/abs/2401.00396), MIT). Six 2023 models answered from MS MARCO passages, and annotators marked the spans those passages don't support. No model is called, and the official test split has 875 answers tagged good quality, 160 of them with a marked span.

The first run found a bug. The sentence splitter cuts "2. Unscrew the window." into "2." and the sentence, and the check counted "2." as an unsupported claim. On the test split 943 of 5,797 claims were such numbers, so a numbered answer with one weak sentence usually fell below the 0.5 bar. `check_grounding` now drops list numbers when an answer has two or more. A lone one stays, since a reply can open with the figure the question asked for.

| test split | marked answers refused | clean answers refused | answer AUROC |
|---|---|---|---|
| before the fix (3427fe2) | 117 of 160 (73.1%) | 272 of 715 (38.0%) | 0.695 |
| after | 88 of 160 (55.0%) | 221 of 715 (30.9%) | 0.675 |

Detection got worse. The fixed check refuses 51 fewer clean answers and 29 fewer marked ones. Raising the bar doesn't restore the old trade-off: at 0.55 it catches 67.5% of marked answers and refuses 41.8% of clean ones.

Read a refusal from this check as weak evidence. Of the claims it flags, 14.4% overlap a marked span. On the train split no single model scores above an AUROC of 0.63, and the check refuses 10.9% of gpt-4-0613's clean answers against 9.8% of its 41 marked ones. Contradictions slip through most often. The check flags 56% of claims marked as evident conflicts on the test split, and 37% of claims with no mark at all.

Two cheap repairs don't help enough. Adding the new-number and new-name rules moves the test catch rate from 55.0% to 56.9% and the clean refusal rate from 30.9% to 32.4%. A `lexical_threshold` of 1.0 catches 97.5% of marked answers and refuses 94.1% of clean ones.

RAGTruth's passages and prompts differ from this project's. The run uses the hashing embedder, and this project calls none of the six models.

```
git clone --depth 1 https://github.com/ParticleMedia/RAGTruth
python scripts/grounding_ragtruth.py RAGTruth/dataset --split test
```

### Multi-part questions work, within the planner's reach

The planner splits 67 of 74 two-part questions (90.5%). The multi-agent path puts both gold answers in the text for 30 (40.5%) against 11 (14.9%) for the single loop; 19 pairs flip to right and none flip to wrong (p = 4e-6). For triples it is 13 of 50 against 2 of 50. In the mixed pairs the answerable half is right 86 times in 137 split pairs (62.8%) and the unanswerable half is withheld 103 times (75.2%). Each part's abstain decision equals the decision for that sub-question asked alone in 137 of 137 pairs, and 66 of 66 pairs get the same decisions in either order.

The planner passes all 38 documented cases and splits 0 of 300 single held-out questions. The 21 capability cases show where the rules end. All 7 dependent questions get split wrongly: "Which year did the Normans invade England, and who was Duke of Normandy at the time?" becomes two questions, and the second has lost its subject. The planner treats a year or a capitalised word as a part's own subject, so "What is the population of Warsaw and how has it changed since 1900?" also splits, which its docstring allows and the capability tier records. The planner misses 4 of 14 phrasings that should split (imperatives, fragments, a non-question first sentence). Over every labelled question, precision is 95.0% (132/139) and recall 86.8% (132/152).

### Rewording

Upper-casing a question, doubling its spaces and dropping the question mark change no decision and no answer text in 446 questions asked. "Please tell me:" in front changes the decision for 15 of 150 questions (10%), "Thanks!" after it changes 15, and swapping two letters in one word changes 20 of 144 (13.9%) and loses the right answer for 12 of the 45 the agent had right. 32 of 150 questions (21.3%) flip under at least one of those three edits.

### Components that changed nothing measurable

Removing the LightGBM reranker changes 13 of 150 single-question decisions, 7 for the worse and 6 for the better (p = 1.0). Turning the planner off changes no single-question decision, because it never splits one. At 150 questions a small reranker effect would not show.

### What held

The 13 trace invariants hold on all 2,958 transcripts. The same question asked twice gives the same transcript 61 times in 61. The 16 edge inputs (empty, whitespace, a 10,000-character token, Tamil and Hindi, SQL and prompt-injection strings, control characters) produce 0 crashes, and the slowest took about 0.13 s. The 12 that should be refused are all refused.

## Limits

The runner builds the default stack. Pointing it at a sentence-transformer embedder or an LLM generator means adding an entry to `SETUPS` in `harness.py`, and nobody has run that yet, so the verifier and ablation findings are for the hashing embedder and the extractive generator only.

The data is 12 SQuAD articles. The README says some thresholds were chosen while looking at this eval, and the calibration halves are separate from the test halves, but the design decisions were not. The baseline guards against regressions on this set and says little about other corpora.

The verifier edits are synthetic and one per answer. `hallucination_eval.py` and `scripts/grounding_ragtruth.py` cover real model output. The ablation runs each variant once with fixed seeds, so it measures nothing about variance across training seeds.

The baseline was made on one machine (Python 3.13, lightgbm 4.7.0). The quick gate also passed there on Python 3.12 with scikit-learn 1.10.0 and numpy 2.5.5, with 0 of 96 metrics moved. CI's libraries are unpinned, so a later release can still move a number. If it does, download the `agent-eval-report` artifact, check the stack line, and regenerate the baseline from that run.

## Adding to it

A planner case is one row in `data/agent_eval/planner_cases.json` with a tier. A probe is one row in `data/agent_eval/probes.json`, and its `absent_terms` are the words the corpus must lack. A new suite is a module in `src/verityrag/agent_eval/suites/` that defines `NAME` and `run(ctx)`, then gets listed in `ORDER` in `suites/__init__.py`. Questions go through `ctx.ask(question, variant)`, which keeps the transcript for the trajectory suite. To graduate a capability metric, change its `tier` argument to `"regression"` in the suite and update the baseline.
