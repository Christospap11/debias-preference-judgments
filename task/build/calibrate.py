"""Reproduce the calibration table in README.md.

    python3 build/calibrate.py [DATA_DIR] [TRUTH_NPZ]

Runs the reference method and every plausible alternative against the shipped
archive and scores each with the real tolerance. Two things have to hold for the
task's tolerance to be defensible, and this prints both:

  * every *convention* variant of a correct method lands far inside the band --
    otherwise the band could reject a correct answer over an estimator choice;
  * every route that gets the *method* wrong lands outside it -- otherwise the
    task does not discriminate.

Routes are grouped accordingly. The graded figure for each route is the largest
absolute error it makes over the three win rates the verifier checks, and the
`ranks` column says whether it names the right best candidate.

It also prints the diagnostic tables quoted in README.md: the pooled reading
inside each judge's own slice and each quarter, the per-judge position effect,
the crosscheck wave's human-versus-LLM gap, and the per-category picture that
the production mix reverses.
"""
import importlib.util
import pathlib
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

HERE = pathlib.Path(__file__).resolve().parent
TASK = HERE.parent
DATA = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else TASK / "environment" / "data"
TRUTH = (pathlib.Path(sys.argv[2]) if len(sys.argv) > 2
         else TASK / "tests" / "truth" / "preference_truth.npz")

TOL = 0.020         # absolute tolerance, exactly as stated in instruction.md


def load_reference():
    """Import the shipped reference solution so its helpers are the ones tested."""
    spec = importlib.util.spec_from_file_location("ref", TASK / "solution" / "solve.py")
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    ref.DATA = str(DATA)
    return ref


ref = load_reference()

J, JUDGES, TRAFFIC, MODELS = ref.load()
CANDS = sorted(MODELS.loc[MODELS["role"] == "candidate", "model_id"])
CATS = list(TRAFFIC["prompt_category"])
PI = TRAFFIC["traffic_share"].to_numpy(dtype=float)
PI = PI / PI.sum()
HUMANS = sorted(JUDGES.loc[JUDGES["judge_type"] == "human_cohort", "judge_id"])
LLM = sorted(JUDGES.loc[JUDGES["judge_type"] == "llm_judge", "judge_id"])[0]

ENC = ref.encode(J, JUDGES, CANDS, CATS)
IS_LLM = ENC["is_llm"]
J = J.assign(score=J["verdict"].map({"candidate": 1.0, "tie": 0.5, "reference": 0.0}))

truth_npz = np.load(TRUTH)
TRUE = dict(zip([str(c) for c in truth_npz["candidate"]], truth_npz["win_rate"]))
TRUE_CELL = truth_npz["category_score"]
BEST = max(CANDS, key=lambda c: TRUE[c])


# --------------------------------------------------------------- helpers
def as_vector(mapping):
    return np.array([mapping[c] for c in CANDS], dtype=float)


def poststratify(cell):
    """cell is a (candidate, category) frame or array; weight it by traffic."""
    if isinstance(cell, pd.DataFrame):
        cell = cell.reindex(index=CANDS, columns=CATS).to_numpy(dtype=float)
    return cell @ PI


def raw_cell(frame):
    """Uncorrected half-win rate in every (candidate, category) cell."""
    return frame.pivot_table(index="candidate_model", columns="prompt_category",
                             values="score", aggfunc="mean")


def balanced_cell(frame, by_judge=True):
    """Half-win rate with the two display orders given equal weight.

    The side a response was shown on was randomised but not with probability a
    half, so the raw cell mean carries the judge's position effect. Averaging
    the two orders removes it; doing that inside each judge before pooling
    removes it even when the judges' mixing probabilities differ.
    """
    keys = ["candidate_model", "prompt_category"] + (["judge_id"] if by_judge else [])
    grouped = frame.groupby(keys + ["shown_first"])["score"].agg(["mean", "size"])
    order = grouped["mean"].unstack("shown_first")
    weight = grouped["size"].unstack("shown_first").sum(axis=1)
    balanced = order.mean(axis=1)
    if not by_judge:
        return balanced.unstack("prompt_category")
    num = (balanced * weight).groupby(level=["candidate_model",
                                             "prompt_category"]).sum()
    den = weight.groupby(level=["candidate_model", "prompt_category"]).sum()
    return (num / den).unstack("prompt_category")


def ipw_cell(frame):
    """Half-win rate reweighted by the inverse of the display-order probability."""
    share = frame.groupby(["judge_id", "shown_first"]).size()
    total = share.groupby(level="judge_id").sum()
    prob = (share / total).rename("prob").reset_index()
    merged = frame.merge(prob, on=["judge_id", "shown_first"], how="left")
    w = 0.5 / merged["prob"].to_numpy()
    merged = merged.assign(w=w, ws=w * merged["score"])
    agg = merged.groupby(["candidate_model", "prompt_category"])[["ws", "w"]].sum()
    return (agg["ws"] / agg["w"]).unstack("prompt_category")


def model_route(rows=None, **kwargs):
    fit = ref.ordered_logit(ENC, len(CANDS), len(CATS), rows=rows, **kwargs)
    return ref.production_win_rate(fit["delta"], fit["tau_human"], PI)


HUMAN_ROWS = np.flatnonzero(~IS_LLM)
CROSS = (J["wave"] == "crosscheck").to_numpy()
CROSS_ROWS = np.flatnonzero(CROSS)
HUMAN_OR_CROSS_ROWS = np.flatnonzero(~IS_LLM | CROSS)
HUMAN_FRAME = J[~IS_LLM]
LLM_FRAME = J[IS_LLM]


# --------------------------------------------------------------- correct routes
def route_reference():
    return model_route()


def route_per_judge_thresholds():
    return model_route(tie_thresholds="judge")


def route_one_threshold():
    return model_route(tie_thresholds="shared")


def route_no_length_term():
    return model_route(length="none")


def route_human_only_model():
    return model_route(rows=HUMAN_ROWS, style="none", length="none")


def route_human_plus_crosscheck():
    return model_route(rows=HUMAN_OR_CROSS_ROWS)


def route_human_stratified():
    return poststratify(balanced_cell(HUMAN_FRAME))


def route_human_stratified_pooled_orders():
    return poststratify(balanced_cell(HUMAN_FRAME, by_judge=False))


def route_human_ipw():
    return poststratify(ipw_cell(HUMAN_FRAME))


def route_crosscheck_calibrated():
    """Two-stage: calibrate the LLM judge, then let the whole archive speak.

    Stage one fits the model to the human cohorts and to the LLM judge's half
    of the crosscheck wave -- the comparisons a human cohort scored as well --
    which is what puts the LLM judge on the human scale. Stage two freezes
    every judge-side term it estimated and re-fits the (candidate, category)
    deltas on all 80 thousand judgments, so the main wave's LLM volume counts
    towards precision without being allowed to move the calibration.
    """
    stage1 = ref.ordered_logit(ENC, len(CANDS), len(CATS),
                               rows=HUMAN_OR_CROSS_ROWS)
    offset = np.where(IS_LLM,
                      stage1["style"][ENC["cand"]]
                      + stage1["length"] * ENC["log_ratio"], 0.0)
    offset = offset + stage1["psi"][ENC["judge"]] * ENC["side"]
    tau = np.where(IS_LLM, stage1["tau"][-1], stage1["tau_human"])
    delta, tau_human = profile_deltas(offset, tau)
    return ref.production_win_rate(delta, tau_human, PI)


def profile_deltas(offset, tau_fixed, iters=400):
    """Newton steps on each (candidate, category) delta at fixed nuisances.

    The likelihood separates over cells once the judge-side terms are fixed, so
    one scalar Newton iteration per cell converges in a handful of passes.
    """
    cell = ENC["cand"] * len(CATS) + ENC["cat"]
    outcome = ENC["outcome"]
    n_cell = len(CANDS) * len(CATS)
    delta = np.zeros(n_cell)
    for _ in range(iters):
        eta = delta[cell] + offset
        p_win = ref.sigmoid(eta - tau_fixed)
        p_loss = ref.sigmoid(-eta - tau_fixed)
        p_tie = np.clip(1.0 - p_win - p_loss, 1e-12, None)
        g_win, g_loss = p_win * (1 - p_win), p_loss * (1 - p_loss)
        d = np.where(outcome == 0, 1.0 - p_win,
                     np.where(outcome == 1, -(1.0 - p_loss),
                              (g_loss - g_win) / p_tie))
        h = np.where(outcome == 0, -g_win,
                     np.where(outcome == 1, -g_loss, -(g_win + g_loss) / p_tie))
        grad = np.bincount(cell, d, minlength=n_cell)
        hess = np.bincount(cell, h, minlength=n_cell)
        step = np.clip(-grad / np.minimum(hess, -1e-9), -0.5, 0.5)
        delta = delta + step
        if np.max(np.abs(step)) < 1e-10:
            break
    tau_human = float(np.median(tau_fixed[~IS_LLM]))
    return delta.reshape(len(CANDS), len(CATS)), tau_human


# ----------------------------------------------------------------- wrong routes
def route_pooled():
    return as_vector(J.groupby("candidate_model")["score"].mean())


def route_pooled_decided():
    decided = J[J["verdict"] != "tie"]
    return as_vector(decided.groupby("candidate_model")["score"].mean())


def route_pooled_human():
    return as_vector(HUMAN_FRAME.groupby("candidate_model")["score"].mean())


def route_reweighted_all_judges():
    return poststratify(raw_cell(J))


def route_reweighted_decided():
    return poststratify(raw_cell(J[J["verdict"] != "tie"]))


def route_position_corrected_pooled():
    cell = balanced_cell(J).reindex(index=CANDS, columns=CATS).to_numpy()
    mix = (J["prompt_category"].value_counts(normalize=True)
           .reindex(CATS).to_numpy())
    return cell @ mix


def route_llm_only_reweighted():
    return poststratify(raw_cell(LLM_FRAME))


def route_equal_judge_weights():
    per_judge = [poststratify(raw_cell(grp)) for _, grp in J.groupby("judge_id")]
    return np.mean(per_judge, axis=0)


def route_length_controlled_no_judge():
    return model_route(tie_thresholds="shared", position="shared", style="none",
                       length="all")


def route_one_llm_offset():
    return model_route(style="shared")


def route_no_llm_offset():
    return model_route(style="none")


def route_length_for_everyone():
    return model_route(length="all")


def route_no_position_term():
    return model_route(position="none")


def route_human_reweighted_raw_orders():
    return poststratify(raw_cell(HUMAN_FRAME))


def route_crosscheck_pooled():
    return as_vector(J[CROSS].groupby("candidate_model")["score"].mean())


def route_uniform_categories():
    cell = raw_cell(J).reindex(index=CANDS, columns=CATS).to_numpy()
    return cell @ np.full(len(CATS), 1.0 / len(CATS))


def route_coin_flip():
    return np.full(len(CANDS), 0.5)


CORRECT = [
    ("ordered logit, judge position + LLM style + length (reference)",
     route_reference),
    ("... a tie threshold for every judge instead of per judge type",
     route_per_judge_thresholds),
    ("... one tie threshold shared by all four judges", route_one_threshold),
    ("... no length term, per-candidate LLM offsets only", route_no_length_term),
    ("... fitted on the human cohorts alone", route_human_only_model),
    ("... fitted on the human cohorts plus the crosscheck wave",
     route_human_plus_crosscheck),
    ("... nuisances from the crosscheck wave, deltas from the whole archive",
     route_crosscheck_calibrated),
    ("human cohorts, order-balanced cell rates, post-stratified",
     route_human_stratified),
    ("... orders balanced after pooling the cohorts instead of within them",
     route_human_stratified_pooled_orders),
    ("... display order handled by inverse-probability weights",
     route_human_ipw),
]

WRONG = [
    ("pooled preference rate over the whole archive", route_pooled),
    ("pooled rate over decided judgments only (ties dropped)",
     route_pooled_decided),
    ("pooled rate over the human cohorts only", route_pooled_human),
    ("category-reweighted to production, every judge as recorded",
     route_reweighted_all_judges),
    ("category-reweighted to production, ties dropped", route_reweighted_decided),
    ("position-corrected pooled rate, archive category mix",
     route_position_corrected_pooled),
    ("LLM judge only, category-reweighted to production",
     route_llm_only_reweighted),
    ("category-reweighted per judge, the four judges weighted equally",
     route_equal_judge_weights),
    ("length-controlled ordered logit with no judge effect",
     route_length_controlled_no_judge),
    ("ordered logit with one LLM offset instead of one per candidate",
     route_one_llm_offset),
    ("ordered logit with no LLM style offset at all", route_no_llm_offset),
    ("ordered logit with the length term applied to every judge",
     route_length_for_everyone),
    ("ordered logit with no display-order term at all", route_no_position_term),
    ("human cohorts, category-reweighted, display order left as recorded",
     route_human_reweighted_raw_orders),
    ("crosscheck wave only, pooled", route_crosscheck_pooled),
    ("degenerate: the six categories weighted equally", route_uniform_categories),
    ("degenerate: every candidate at one half", route_coin_flip),
]


# --------------------------------------------------------------------- report
def score(win):
    err = max(abs(float(win[k]) - TRUE[c]) for k, c in enumerate(CANDS))
    ranks_ok = CANDS[int(np.argmax(win))] == BEST
    return err, ranks_ok


def diagnostics():
    print(f"{len(J)} judgments, {J['comparison_id'].nunique()} comparisons, "
          f"{J['prompt_id'].nunique()} prompts, "
          f"{len(HUMANS)} human cohorts + 1 LLM judge")
    share = J["judge_id"].value_counts(normalize=True)
    print("  judge volume share: "
          + "  ".join(f"{k}={share[k]:.3f}" for k in HUMANS + [LLM]))

    archive_mix = J["prompt_category"].value_counts(normalize=True).reindex(CATS)
    human_mix = (HUMAN_FRAME["prompt_category"].value_counts(normalize=True)
                 .reindex(CATS))
    llm_share = (J.assign(llm=IS_LLM).groupby("prompt_category")["llm"].mean()
                 .reindex(CATS))
    print(f"\n  {'category':24s} {'production':>10s} {'archive':>8s} "
          f"{'human slice':>12s} {'LLM share':>10s}   "
          + "  ".join(f"{c:>13s}" for c in CANDS))
    for k, c in enumerate(CATS):
        print(f"  {c:24s} {PI[k]:10.3f} {archive_mix[c]:8.3f} "
              f"{human_mix[c]:12.3f} {llm_share[c]:10.3f}   "
              + "  ".join(f"{TRUE_CELL[m, k]:13.4f}" for m in range(len(CANDS))))
    print(f"  {'true win rate (production)':24s} "
          + " " * 42 + "  ".join(f"{TRUE[c]:13.4f}" for c in CANDS))

    print("\n  pooled preference rate inside each judge's own slice")
    for name, grp in J.groupby("judge_id"):
        p = as_vector(grp.groupby("candidate_model")["score"].mean())
        print(f"    {name:22s} " + "  ".join(f"{v:.4f}" for v in p)
              + f"   best {CANDS[int(np.argmax(p))]}")
    quarter = pd.PeriodIndex(pd.to_datetime(J["judged_on"]), freq="Q")
    print("  pooled preference rate quarter by quarter")
    for name, grp in J.groupby(quarter):
        p = as_vector(grp.groupby("candidate_model")["score"].mean())
        print(f"    {str(name):22s} " + "  ".join(f"{v:.4f}" for v in p)
              + f"   best {CANDS[int(np.argmax(p))]}")
    boot = []
    rng = np.random.default_rng(11)
    pooled_score = J["score"].to_numpy()
    codes = ENC["cand"]
    for _ in range(200):
        pick = rng.integers(0, len(J), len(J))
        s, c = pooled_score[pick], codes[pick]
        boot.append(np.bincount(c, s, minlength=len(CANDS))
                    / np.bincount(c, minlength=len(CANDS)))
    boot = np.array(boot)
    print("  bootstrap standard error of the pooled rate: "
          + "  ".join(f"{c}={sd:.4f}" for c, sd in zip(CANDS, boot.std(0))))

    print("\n  position effect: raw preference rate by display order")
    for name, grp in J.groupby("judge_id"):
        first = grp.groupby("shown_first")["score"].mean()
        n_first = (grp["shown_first"] == "candidate").mean()
        print(f"    {name:22s} candidate shown first {first['candidate']:.4f}, "
              f"shown second {first['reference']:.4f}, "
              f"gap {first['candidate'] - first['reference']:+.4f}, "
              f"P(first) {n_first:.3f}")

    print("\n  crosscheck wave: the same comparisons scored by both")
    cross = J[CROSS]
    for c in CANDS:
        sub = cross[cross["candidate_model"] == c]
        h = sub[sub["judge_id"] != LLM]["score"].mean()
        l = sub[sub["judge_id"] == LLM]["score"].mean()
        n = len(sub) // 2
        print(f"    {c:14s} humans {h:.4f}   LLM judge {l:.4f}   "
              f"gap {l - h:+.4f}   on {n} comparisons")

    counts = HUMAN_FRAME.groupby(["candidate_model", "prompt_category"]).size()
    print(f"\n  human judgments per (candidate, category) cell: "
          f"min {counts.min()}, median {int(counts.median())}, max {counts.max()}")
    rng = np.random.default_rng(20260811)
    reps = []
    for _ in range(60):
        pick = rng.integers(0, len(J), len(J))
        reps.append(model_route(rows=pick))
    reps = np.array(reps)
    print("  bootstrap standard error of the reference estimator: "
          + "  ".join(f"{c}={sd:.4f}" for c, sd in zip(CANDS, reps.std(0, ddof=1))))


def main():
    diagnostics()
    hdr = (f"\n{'route':64s} " + " ".join(f"{c:>13s}" for c in CANDS)
           + f" {'max abs err':>12s} {'ranks':>6s}  verdict")
    scored = {}
    for title, group in (("correct method, differing conventions", CORRECT),
                         ("wrong method", WRONG)):
        print(hdr if group is CORRECT else "")
        print(f"-- {title} " + "-" * max(4, len(hdr) - len(title) - 8))
        scored[title] = []
        for name, fn in group:
            win = fn()
            err, ranks_ok = score(win)
            print(f"{name:64s} " + " ".join(f"{v:13.4f}" for v in win)
                  + f" {err:12.4f} {'yes' if ranks_ok else 'NO':>6s}  "
                  + ("PASS" if err <= TOL and ranks_ok else "fail"))
            scored[title].append((name, err, ranks_ok))

    correct = scored["correct method, differing conventions"]
    wrong = scored["wrong method"]
    errs = [e for _, e, _ in correct]
    nearest_name, nearest_err, _ = min(wrong, key=lambda row: row[1])
    n_in = sum(e <= TOL and ok for _, e, ok in correct)
    n_out = sum(e > TOL or not ok for _, e, ok in wrong)
    print(f"\nband {TOL:.3f}: {n_in}/{len(correct)} correct-method variants inside "
          f"(worst {max(errs):.4f}, {TOL / max(max(errs), 1e-12):.1f}x inside; "
          f"spread between conventions {max(errs) - min(errs):.4f}), "
          f"{n_out}/{len(wrong)} wrong-method routes outside "
          f"(nearest {nearest_err:.4f} = {nearest_err / TOL:.1f}x the band -- "
          f"{nearest_name})")
    gap = TRUE[BEST] - max(TRUE[c] for c in CANDS if c != BEST)
    print(f"ranking gap: {BEST} leads the second candidate by {gap:.4f} "
          f"= {gap / TOL:.1f}x the band")


if __name__ == "__main__":
    main()
