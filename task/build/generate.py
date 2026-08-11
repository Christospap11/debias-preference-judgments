"""Build the pairwise-preference archive for debias-preference-judgments.

    python3 build/generate.py             # print a summary of what the seed produces
    python3 build/generate.py DATA TRUTH  # also write the CSVs and preference_truth.npz

Re-running it reproduces the shipped `environment/data/*` and
`tests/truth/preference_truth.npz` byte for byte from the seed in CFG.

The world it builds:

  * three candidate chat models, each compared against one fixed reference model
    on prompts drawn from six prompt categories,
  * a true per-(candidate, category) latent preference delta, so a candidate's
    relative strength genuinely varies by category and the category mix decides
    the ranking,
  * four judges -- three human annotator cohorts that share one rubric and one
    cheap LLM judge that carried the largest share of the volume,
  * a judge-assignment policy that depends on the prompt category, so the
    archive's judge mix and its category mix are confounded with each other and
    neither resembles the production traffic mix,
  * a judge-specific position effect on a randomised, recorded side assignment,
  * an LLM judge that additionally rewards verbosity and carries a stylistic
    affinity for one candidate, and that declares fewer ties than the humans,
  * a crosscheck wave in which the LLM judge and a human cohort scored the same
    comparisons, which is what puts the LLM judge on the human scale.

Verdicts come from an ordered-logistic model with symmetric tie thresholds:

    P(candidate wins) = sigmoid(eta - tau_j)
    P(reference wins) = sigmoid(-eta - tau_j)
    P(tie)            = 1 - the two above

with eta = delta[candidate, category] + psi[judge] * side + LLM-only bias terms.
Ground truth is the half-win score of the *generating* deltas on the human
cohorts' scale with no position effect, marginalised over the production traffic
mix -- a property of the process, never a statistic of the shipped archive.
"""
import os
import sys

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- knobs
CFG = dict(
    seed=7778899,

    candidates=("aster-7b", "bramble-13b", "cedar-9b"),
    reference="anchor-v2",
    human_judges=("human_cohort_alpha", "human_cohort_beta", "human_cohort_gamma"),
    llm_judge="llm_judge_lite",
    categories=("everyday_assistance", "factual_qa", "creative_writing",
                "code_generation", "math_reasoning", "summarization"),

    # what the shipped model will actually face
    traffic_share=(0.31, 0.24, 0.17, 0.13, 0.09, 0.06),

    # what the archive actually holds: prompts per category, every prompt
    # compared against all three candidates, each comparison judged main_reps
    # times in the main wave
    n_prompts=(850, 1130, 1420, 1510, 1600, 1040),
    main_reps=3,
    # comparisons re-scored in the crosscheck wave, once by the LLM judge and
    # once by a human cohort
    crosscheck_comparisons=(680, 900, 1140, 1210, 1280, 830),

    # share of the main wave in each category that went to the LLM judge
    llm_share_main=(0.55, 0.63, 0.81, 0.57, 0.53, 0.57),

    # true latent advantage of each candidate over the reference, by category
    delta={
        "aster-7b":     (0.10, 0.05, 0.45, -0.20, -0.35, 0.20),
        "bramble-13b":  (-0.25, -0.10, 0.05, 0.75, 0.90, 0.50),
        "cedar-9b":     (0.95, 0.85, 0.30, 0.05, -0.10, 0.15),
    },

    # tie thresholds: the human cohorts share one rubric, the LLM judge is far
    # more willing to call a winner
    tau_human=0.55,
    tau_llm=0.30,

    # judge -> (P(candidate's response shown first), position effect)
    position={
        "human_cohort_alpha": (0.62, 0.28),
        "human_cohort_beta": (0.76, 0.34),
        "human_cohort_gamma": (0.68, 0.26),
        "llm_judge_lite": (0.72, 0.60),
    },

    # LLM-judge-only bias: a per-candidate stylistic affinity and a coefficient
    # on the log ratio of the two response lengths
    llm_style={"aster-7b": 0.00, "bramble-13b": 0.45, "cedar-9b": -0.10},
    llm_length_coef=0.90,

    # response lengths in tokens: log-mean per category for the reference, plus
    # a per-candidate verbosity offset
    length_mu=(5.19, 4.94, 6.04, 6.25, 5.94, 5.56),
    length_sd=0.35,
    verbosity={"aster-7b": 0.35, "bramble-13b": 0.05, "cedar-9b": -0.15},
    verbosity_sd=0.30,

    start_date="2025-01-06",
    end_date="2025-12-19",
)

VERDICTS = ("candidate", "reference", "tie")


# ------------------------------------------------------------------- the process
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


def half_win_score(delta, tau):
    """P(win) + P(tie)/2 under the ordered-logistic model with threshold tau."""
    return 0.5 + 0.5 * (sigmoid(delta - tau) - sigmoid(-delta - tau))


def outcome_probabilities(eta, tau):
    """Columns of P(candidate wins), P(reference wins), P(tie)."""
    p_win = sigmoid(eta - tau)
    p_loss = sigmoid(-eta - tau)
    return np.stack([p_win, p_loss, 1.0 - p_win - p_loss], axis=1)


# --------------------------------------------------------------------------- build
def build(cfg):
    rng = np.random.default_rng(cfg["seed"])
    cands = list(cfg["candidates"])
    cats = list(cfg["categories"])
    humans = list(cfg["human_judges"])
    llm = cfg["llm_judge"]

    # ---- prompts, one block per category
    prompt_cat = np.concatenate([np.full(n, k) for k, n in
                                 enumerate(cfg["n_prompts"])])
    n_prompts = prompt_cat.size
    prompt_id = np.array([f"p{i + 1:05d}" for i in range(n_prompts)])
    dates = pd.date_range(cfg["start_date"], cfg["end_date"], freq="D")
    prompt_day = rng.integers(0, len(dates), n_prompts)

    # ---- comparisons: every prompt against every candidate
    cmp_prompt = np.repeat(np.arange(n_prompts), len(cands))
    cmp_cand = np.tile(np.arange(len(cands)), n_prompts)
    cmp_cat = prompt_cat[cmp_prompt]
    n_cmp = cmp_prompt.size
    cmp_id = np.array([f"c{i + 1:05d}" for i in range(n_cmp)])

    # ---- response lengths, fixed per comparison
    log_ref = np.array(cfg["length_mu"])[cmp_cat] + \
        cfg["length_sd"] * rng.standard_normal(n_cmp)
    verb = np.array([cfg["verbosity"][c] for c in cands])[cmp_cand]
    log_cand = log_ref + verb + cfg["verbosity_sd"] * rng.standard_normal(n_cmp)
    tok_ref = np.maximum(np.round(np.exp(log_ref)).astype(np.int64), 12)
    tok_cand = np.maximum(np.round(np.exp(log_cand)).astype(np.int64), 12)
    log_ratio = np.log(tok_cand / tok_ref)

    # ---- main wave: each comparison judged main_reps times
    main_cmp = np.repeat(np.arange(n_cmp), cfg["main_reps"])
    main_judge = np.empty(main_cmp.size, dtype=np.int64)   # 0..2 human, 3 llm
    for k in range(len(cats)):
        sel = np.flatnonzero(cmp_cat[main_cmp] == k)
        u = rng.random(sel.size)
        pick = np.where(u < cfg["llm_share_main"][k], 3,
                        rng.integers(0, len(humans), sel.size))
        main_judge[sel] = pick

    # ---- crosscheck wave: a random sample of comparisons re-scored by the LLM
    # judge and by one human cohort
    cross = []
    for k, n_take in enumerate(cfg["crosscheck_comparisons"]):
        pool = np.flatnonzero(cmp_cat == k)
        cross.append(rng.choice(pool, size=n_take, replace=False))
    cross = np.sort(np.concatenate(cross))
    cross_cmp = np.repeat(cross, 2)
    cross_judge = np.empty(cross_cmp.size, dtype=np.int64)
    cross_judge[0::2] = 3
    cross_judge[1::2] = rng.integers(0, len(humans), cross.size)

    comparison = np.concatenate([main_cmp, cross_cmp])
    judge = np.concatenate([main_judge, cross_judge])
    wave = np.concatenate([np.zeros(main_cmp.size, dtype=np.int64),
                           np.ones(cross_cmp.size, dtype=np.int64)])

    # ---- randomised side assignment, judge-specific mixing probability
    judge_names = humans + [llm]
    q = np.array([cfg["position"][j][0] for j in judge_names])
    psi = np.array([cfg["position"][j][1] for j in judge_names])
    cand_first = rng.random(judge.size) < q[judge]
    side = np.where(cand_first, 1.0, -1.0)

    # ---- verdicts
    delta = np.array([cfg["delta"][c] for c in cands])           # (cand, cat)
    eta = delta[cmp_cand[comparison], cmp_cat[comparison]] + psi[judge] * side
    is_llm = judge == 3
    style = np.array([cfg["llm_style"][c] for c in cands])
    eta = eta + is_llm * (style[cmp_cand[comparison]]
                          + cfg["llm_length_coef"] * log_ratio[comparison])
    tau = np.where(is_llm, cfg["tau_llm"], cfg["tau_human"])
    probs = outcome_probabilities(eta, tau)
    draw = rng.random(judge.size)
    verdict = (draw[:, None] > np.cumsum(probs, axis=1)).sum(axis=1)

    # ---- shuffle into a plausible archive order and stamp dates
    order = rng.permutation(judge.size)
    comparison, judge, wave = comparison[order], judge[order], wave[order]
    cand_first, verdict = cand_first[order], verdict[order]
    jitter = rng.integers(0, 21, judge.size)
    day = np.clip(prompt_day[cmp_prompt[comparison]] + jitter, 0, len(dates) - 1)
    key = np.lexsort((comparison, day))
    comparison, judge, wave = comparison[key], judge[key], wave[key]
    cand_first, verdict, day = cand_first[key], verdict[key], day[key]

    judgments = pd.DataFrame({
        "judgment_id": [f"j{i + 1:06d}" for i in range(judge.size)],
        "comparison_id": cmp_id[comparison],
        "prompt_id": prompt_id[cmp_prompt[comparison]],
        "prompt_category": np.array(cats)[cmp_cat[comparison]],
        "candidate_model": np.array(cands)[cmp_cand[comparison]],
        "judge_id": np.array(judge_names)[judge],
        "shown_first": np.where(cand_first, "candidate", "reference"),
        "verdict": np.array(VERDICTS)[verdict],
        "candidate_tokens": tok_cand[comparison],
        "reference_tokens": tok_ref[comparison],
        "wave": np.where(wave == 1, "crosscheck", "main"),
        "judged_on": dates[day].strftime("%Y-%m-%d"),
    })

    prompts = pd.DataFrame({
        "prompt_id": prompt_id,
        "prompt_category": np.array(cats)[prompt_cat],
        "collected_on": dates[prompt_day].strftime("%Y-%m-%d"),
    })

    models = pd.DataFrame([
        dict(model_id="aster-7b", role="candidate", parameters_b=7.0,
             released_on="2025-02-18"),
        dict(model_id="bramble-13b", role="candidate", parameters_b=13.0,
             released_on="2025-04-02"),
        dict(model_id="cedar-9b", role="candidate", parameters_b=9.0,
             released_on="2025-05-27"),
        dict(model_id=cfg["reference"], role="reference", parameters_b=11.0,
             released_on="2024-09-11"),
    ])

    judges = pd.DataFrame([
        dict(judge_id="human_cohort_alpha", judge_type="human_cohort",
             onboarded_on="2024-11-04"),
        dict(judge_id="human_cohort_beta", judge_type="human_cohort",
             onboarded_on="2025-01-13"),
        dict(judge_id="human_cohort_gamma", judge_type="human_cohort",
             onboarded_on="2025-03-24"),
        dict(judge_id=llm, judge_type="llm_judge", onboarded_on="2025-01-06"),
    ])

    traffic = pd.DataFrame({
        "prompt_category": cats,
        "traffic_share": cfg["traffic_share"],
    })

    # ---- ground truth: the generating deltas on the human cohorts' scale, with
    # no position effect, marginalised over the production traffic mix
    cell = half_win_score(delta, cfg["tau_human"])
    pi = np.array(cfg["traffic_share"], dtype=float)
    win_rate = cell @ pi

    return dict(cfg=cfg, judgments=judgments, prompts=prompts, models=models,
                judges=judges, traffic=traffic, cell_score=cell,
                win_rate=win_rate, comparisons=n_cmp)


# --------------------------------------------------------------------------- report
def report(d):
    cfg = d["cfg"]
    cands, cats = list(cfg["candidates"]), list(cfg["categories"])
    j = d["judgments"]
    pi = np.array(cfg["traffic_share"], dtype=float)
    archive_mix = (j["prompt_category"].value_counts(normalize=True)
                   .reindex(cats).to_numpy())

    print(f"{len(j)} judgments, {d['comparisons']} comparisons, "
          f"{len(d['prompts'])} prompts")
    print(f"judge volume share: "
          + "  ".join(f"{k}={v:.3f}" for k, v in
                      j['judge_id'].value_counts(normalize=True).items()))
    print("category      production   archive   " + "  ".join(f"{c:>13s}" for c in cands))
    for k, c in enumerate(cats):
        print(f"  {c:22s} {pi[k]:.3f}   {archive_mix[k]:.3f}   "
              + "  ".join(f"{d['cell_score'][m, k]:13.4f}"
                          for m in range(len(cands))))
    print("true win rate under the production mix: "
          + "  ".join(f"{c}={d['win_rate'][m]:.4f}" for m, c in enumerate(cands)))
    best = int(np.argmax(d["win_rate"]))
    second = int(np.argsort(d["win_rate"])[-2])
    print(f"best = {cands[best]}, gap to {cands[second]} = "
          f"{d['win_rate'][best] - d['win_rate'][second]:.4f}")

    # the reflexive reading, and the same reading inside every judge's own slice
    def pooled(frame):
        s = frame.assign(score=frame["verdict"].map(
            {"candidate": 1.0, "tie": 0.5, "reference": 0.0}))
        return s.groupby("candidate_model")["score"].mean().reindex(cands).to_numpy()

    print("pooled half-win rate, whole archive:  "
          + "  ".join(f"{v:.4f}" for v in pooled(j)))
    for name, grp in j.groupby("judge_id"):
        p = pooled(grp)
        print(f"  slice {name:20s} " + "  ".join(f"{v:.4f}" for v in p)
              + f"   winner {cands[int(np.argmax(p))]}")
    j = j.assign(quarter=pd.PeriodIndex(pd.to_datetime(j["judged_on"]), freq="Q"))
    for name, grp in j.groupby("quarter"):
        p = pooled(grp)
        print(f"  quarter {name}          " + "  ".join(f"{v:.4f}" for v in p)
              + f"   winner {cands[int(np.argmax(p))]}")
    return d


def write(d, data_dir, truth_dir):
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(truth_dir, exist_ok=True)
    d["judgments"].to_csv(os.path.join(data_dir, "judgments.csv.gz"), index=False,
                          compression=dict(method="gzip", mtime=0, compresslevel=9))
    d["prompts"].to_csv(os.path.join(data_dir, "prompts.csv"), index=False)
    d["models"].to_csv(os.path.join(data_dir, "models.csv"), index=False)
    d["judges"].to_csv(os.path.join(data_dir, "judges.csv"), index=False)
    d["traffic"].to_csv(os.path.join(data_dir, "traffic_mix.csv"), index=False,
                        float_format="%.2f")
    np.savez_compressed(
        os.path.join(truth_dir, "preference_truth.npz"),
        candidate=np.array(d["cfg"]["candidates"], dtype="U16"),
        category=np.array(d["cfg"]["categories"], dtype="U24"),
        win_rate=d["win_rate"],
        category_score=d["cell_score"],
        traffic_share=np.array(d["cfg"]["traffic_share"], dtype=float),
        tie_weight=np.float64(0.5))
    for name in sorted(os.listdir(data_dir)):
        p = os.path.join(data_dir, name)
        print(f"  {name:28s} {os.path.getsize(p) / 1e6:7.2f} MB")


if __name__ == "__main__":
    d = build(CFG)
    report(d)
    if len(sys.argv) > 2:
        write(d, sys.argv[1], sys.argv[2])
