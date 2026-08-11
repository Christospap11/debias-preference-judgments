# debias-preference-judgments

A hard, programmatically verified task for evaluating coding agents.

Everything the solver sees is `task/instruction.md` plus `task/environment/data/`. This file is
the design record: what the task tests, how the data was built, and why the tolerance is where
it is.

```bash
scripts/run_task.sh task oracle   # reference solution -> reward 1
scripts/run_task.sh task nop      # no solver at all    -> reward 0
```

## Overview

Three candidate chat models, one fixed reference model, and 80,030 pairwise preference
judgments over 7,550 prompts in six prompt categories. Each judgment records the comparison,
the prompt category, which of the two responses was shown first, the judge, the verdict
(candidate, reference or tie) and the two response lengths. Four judges produced them: three
human annotator cohorts calibrated to one shared rubric, and one cheap LLM judge that carried
59.9% of the volume. A separate file gives the production traffic mix over the six categories.

The solver reports each candidate's win rate against the reference under the production mix,
as an unbiased judge would score it, and names the best candidate. Ties count as half a win —
an arbitrary convention, so the instruction states it normatively.

## Why it is hard

**The reflexive reading is precise, stable and wrong.** Score every judgment (win 1, tie ½,
loss 0) and average by candidate:

| | aster-7b | bramble-13b | cedar-9b |
| --- | --- | --- | --- |
| pooled preference rate | 0.5936 | **0.6829** | 0.5795 |
| bootstrap standard error | 0.0026 | 0.0024 | 0.0026 |
| true production win rate | 0.5170 | 0.5250 | **0.6230** |

It has 80 thousand judgments behind it and a standard error of a quarter of a percentage
point. It crowns `bramble-13b`. The truth is `cedar-9b`, by 0.098.

**And it survives every check an analyst would run.** It reproduces quarter by quarter, and —
the detail that makes it stick — it returns the same ranking inside every judge's own slice,
so "we checked, all four judges agree" is true and carries no information:

| slice | aster-7b | bramble-13b | cedar-9b | best |
| --- | --- | --- | --- | --- |
| human_cohort_alpha | 0.5120 | 0.5971 | 0.5813 | bramble-13b |
| human_cohort_beta | 0.5335 | 0.6325 | 0.6000 | bramble-13b |
| human_cohort_gamma | 0.5152 | 0.6226 | 0.5855 | bramble-13b |
| llm_judge_lite | 0.6423 | 0.7268 | 0.5732 | bramble-13b |
| 2025 Q1 | 0.5923 | 0.6802 | 0.5813 | bramble-13b |
| 2025 Q2 | 0.5967 | 0.6877 | 0.5813 | bramble-13b |
| 2025 Q3 | 0.5956 | 0.6765 | 0.5778 | bramble-13b |
| 2025 Q4 | 0.5895 | 0.6868 | 0.5781 | bramble-13b |

**Three separate identification failures sit under it, and fixing any one of them alone leaves
the answer outside the band.**

*Prompt-mix confounding.* Judges were not assigned to prompts at random, so the archive's
category mix is nothing like production, the human slice's mix is further from production
still, and the candidates' relative strength varies sharply by category:

| category | production | archive | human slice | LLM share | aster-7b | bramble-13b | cedar-9b |
| --- | --- | --- | --- | --- | --- | --- | --- |
| everyday_assistance | 0.310 | 0.113 | 0.128 | 0.545 | 0.5232 | 0.4422 | **0.7081** |
| factual_qa | 0.240 | 0.150 | 0.147 | 0.605 | 0.5116 | 0.4768 | **0.6883** |
| creative_writing | 0.170 | 0.188 | 0.110 | 0.766 | **0.6030** | 0.5116 | 0.5692 |
| code_generation | 0.130 | 0.200 | 0.219 | 0.561 | 0.4537 | **0.6678** | 0.5116 |
| math_reasoning | 0.090 | 0.212 | 0.246 | 0.534 | 0.4194 | **0.6983** | 0.4768 |
| summarization | 0.060 | 0.138 | 0.150 | 0.563 | 0.5463 | **0.6141** | 0.5348 |

The last three columns are the true per-category win rates. This is a Simpson reversal: the
archive spends 41% of its judgments on code and maths, where `bramble-13b` is far ahead, while
production spends 55% of its traffic on everyday assistance and factual questions, where
`cedar-9b` is far ahead. Reweighting alone does not rescue the answer — the pooled rate
reweighted to production misses by 0.1087 and still puts `bramble-13b` on top, by 0.0005.

*Judge bias.* The LLM judge is not on the human cohorts' scale. It calls a tie half as often
(12.1% against the cohorts' 24.7%), it rewards length — `aster-7b`'s median response is 463
tokens against the reference's 331, `cedar-9b`'s is 279 — and it likes `bramble-13b`'s style
for reasons the cohorts do not share. The crosscheck wave, 6,040 comparisons scored by the LLM
judge *and* by a human cohort, prices that difference directly:

| candidate | human cohorts | llm_judge_lite | gap |
| --- | --- | --- | --- |
| aster-7b | 0.5320 | 0.6506 | **+0.1185** |
| bramble-13b | 0.6258 | 0.7306 | **+0.1048** |
| cedar-9b | 0.5792 | 0.5737 | −0.0055 |

A single "the LLM judge runs hot by a tenth" correction is not enough: the gap is about +0.11
for two candidates and zero for the third, and a model that fits one shared LLM offset instead
of one per candidate still misses by 0.0451.

*Position bias.* Which response was shown first was randomised and is recorded, but the mixing
probability differs by batch, so it does not average out of a raw mean — and the effect itself
is judge-specific:

| judge | shown first | shown second | gap | P(candidate first) |
| --- | --- | --- | --- | --- |
| human_cohort_alpha | 0.6098 | 0.4902 | +0.1196 | 0.614 |
| human_cohort_beta | 0.6221 | 0.4777 | +0.1444 | 0.770 |
| human_cohort_gamma | 0.6121 | 0.4945 | +0.1176 | 0.680 |
| llm_judge_lite | 0.7181 | 0.4640 | +0.2541 | 0.722 |

Leaving this one out is the cheapest of the three mistakes and still fails: an otherwise
correct model with no display-order term misses by 0.0309, and post-stratifying the human
cohorts' cell rates without balancing the orders misses by 0.0281.

Each of the three is identified by something in the design — the randomised, recorded side;
the crosscheck wave; the recorded categories together with the shipped traffic mix — and none
of the three is optional.

## Environment

`python:3.13-slim-bookworm`, pinned by digest, with numpy, scipy, pandas and the verifier's
pytest stack baked in. The inputs under `/app/data` are 1.5 MB: a gzipped judgment archive of
80,030 rows and four small registers. No GPU, two CPUs, and the reference solution runs in
1.6 s, so the difficulty is conceptual rather than computational.

The data is synthetic. Each candidate carries a true latent advantage over the reference in
each category, and verdicts are drawn from an ordered-logistic model with a symmetric tie
threshold: `P(candidate wins) = sigmoid(eta - tau)`, `P(reference wins) = sigmoid(-eta - tau)`.
The human cohorts share one threshold and differ only in their position effect and in how
often they were pointed at each category; the LLM judge has its own threshold, its own
per-candidate offset and a coefficient on the log ratio of the two response lengths. Every
comparison is judged three times in the main wave, and 6,040 of them are judged twice more in
the crosscheck wave, once by the LLM judge and once by a cohort. Every (candidate, category)
cell holds at least 1,118 human judgments, median 1,586, so the answer is recoverable from the
human cohorts alone as well as from the whole archive.

## Verification

`task/tests/truth/preference_truth.npz` holds the generating process's own per-(candidate,
category) preference probability on the human cohorts' scale with no position effect, and its
marginal over the production traffic mix — computed from the parameters the archive was drawn
from, never from any statistic of the shipped archive. It ships only under `tests/`, which is
mounted after the solver has finished. The verifier reads the three win rates and the best
candidate out of that array and compares them with `/app/winrate_report.json`; it never imports
anything from `/app` and never reads the solver's copy of the data, so corrupting or deleting
everything under `/app` leaves grading unchanged as long as the artifact is right. pytest runs
from a fresh temporary directory with `PYTHONSAFEPATH=1`, so the solver-writable working
directory cannot reach the grading interpreter's import path.

Five tests, one per statement in the instruction: schema, each candidate's win rate, and
`best_candidate`. The tolerance is stated in `instruction.md`.

The ground truth carries no simulation error at all — it is a closed-form function of the
generating parameters. The sampling error of the estimate does: a nonparametric bootstrap of
the reference estimator over the shipped archive gives standard errors of 0.0041, 0.0043 and
0.0036, about a fifth of the 0.020 band.

## Calibration

Every route below was run against the shipped archive and scored by the real verifier. The
figure is the largest absolute error over the three graded win rates; the band is 0.020.

| route | max abs err | ranks correctly | verdict |
| --- | --- | --- | --- |
| human cohorts, order-balanced cell rates, post-stratified | 0.0017 | yes | **pass** |
| ... one tie threshold shared by all four judges | 0.0021 | yes | **pass** |
| ... orders balanced after pooling the cohorts instead of within them | 0.0021 | yes | **pass** |
| ... fitted on the human cohorts alone | 0.0024 | yes | **pass** |
| ordered logit, judge position + LLM style + length (reference) | 0.0028 | yes | **pass** |
| ... a tie threshold for every judge instead of per judge type | 0.0028 | yes | **pass** |
| ... display order handled by inverse-probability weights | 0.0029 | yes | **pass** |
| ... fitted on the human cohorts plus the crosscheck wave | 0.0035 | yes | **pass** |
| ... no length term, per-candidate LLM offsets only | 0.0037 | yes | **pass** |
| ... nuisances from the crosscheck wave, deltas from the whole archive | 0.0091 | yes | **pass** |
| human cohorts, category-reweighted, display order left as recorded | 0.0281 | yes | fail |
| ordered logit with no display-order term at all | 0.0309 | yes | fail |
| ordered logit with the length term applied to every judge | 0.0408 | yes | fail |
| ordered logit with one LLM offset instead of one per candidate | 0.0451 | yes | fail |
| ordered logit with no LLM style offset at all | 0.0580 | yes | fail |
| category-reweighted per judge, the four judges weighted equally | 0.0618 | yes | fail |
| length-controlled ordered logit with no judge effect | 0.0631 | yes | fail |
| pooled rate over the human cohorts only | 0.0926 | **no** | fail |
| category-reweighted to production, every judge as recorded | 0.1087 | **no** | fail |
| position-corrected pooled rate, archive category mix | 0.1166 | **no** | fail |
| degenerate: every candidate at one half | 0.1230 | **no** | fail |
| category-reweighted to production, ties dropped | 0.1332 | yes | fail |
| degenerate: the six categories weighted equally | 0.1452 | **no** | fail |
| crosscheck wave only, pooled | 0.1532 | **no** | fail |
| **pooled preference rate over the whole archive** | **0.1579** | **no** | fail |
| LLM judge only, category-reweighted to production | 0.1646 | **no** | fail |
| pooled rate over decided judgments only (ties dropped) | 0.1908 | **no** | fail |

10/10 conventions of the correct method inside the band, worst at 0.0091 — the band clears it
by 2.2x — with 0.0073 of spread between them. 17/17 wrong routes outside, the nearest at
0.0281, 1.4x the band.

Three rows are worth dwelling on. The **pooled preference rate** at 0.1579 is what the task
exists to exclude: it is not a sloppy route, it is the number the archive was built to
produce, and it reproduces inside every judge's slice and every quarter. The
**category-reweighted rate over all judges** at 0.1087 is the sophisticated near-miss — it
fixes the confounder everyone sees first and leaves the two nobody looks for, and it leaves
the top two candidates 0.0005 apart, so its ranking is a coin toss dressed as a result. The
nearest miss of any kind, at 0.0281, is the fully judge-aware, fully reweighted human-cohort
estimate with the display order taken as recorded, which is the price of ignoring the smallest
of the three biases.

The correct-method rows are worth reading as a group. Four of them never touch the LLM judge
at all: the human cohorts carry every cell, and post-stratifying their order-balanced cell
rates lands at 0.0017. The rest go the other way and put the LLM judge onto the human scale so
that 60% more volume can be used. Both families are defensible, both are inside, and they
disagree by up to 0.0073 — which is what the band has to hold, and why it is 0.020 rather than
tighter. The weakest of them, at 0.0091, is the strictest reading of the design: it takes the
LLM judge's calibration only from the crosscheck wave, refuses to let the main wave move it,
and pays for that discipline with the standard error of 6,040 comparisons.

## Reproducing all of it

Nothing above is asserted. The archive, the ground truth and the table are all regenerable:

```bash
scripts/run_task.sh task oracle          # grade the reference solution in the real container
scripts/run_task.sh task nop             # and an empty run

cd task
python3 build/generate.py /tmp/data /tmp/truth   # rebuilds the archive from the seed,
                                                 # byte-identical to what is shipped
python3 build/calibrate.py                       # reruns every route and every table above
```

`build/generate.py` carries the whole world in one `CFG` dict — the traffic mix, the archive's
category volumes, the per-category judge split, every candidate's true per-category advantage,
the two tie thresholds, each judge's position effect and randomisation probability, the LLM
judge's stylistic offsets and verbosity coefficient, and the size of the crosscheck wave — so
the design is retunable rather than frozen. `build/calibrate.py` imports the shipped
`solution/solve.py`, so the estimator it tests is the one that ships. Both were run inside the
pinned image, and re-running `generate.py` there reproduces `environment/data/*` and
`tests/truth/*` byte for byte.

## License

MIT, see [LICENSE](LICENSE).
