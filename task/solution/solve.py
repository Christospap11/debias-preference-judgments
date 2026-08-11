"""Reference solution: production win rate of three candidates over a fixed reference.

The pooled preference rate over the archive is a precise estimate of the wrong
quantity. It answers "what share of *these* judgments went the candidate's way",
and three things stand between that and "what share of *production traffic*
would an unbiased judge give the candidate".

  1. The archive's prompt-category mix is nothing like the production mix, and
     the candidates' relative strength varies sharply by category, so the pooled
     ranking contradicts the per-category ranking. Post-stratification fixes it.
  2. The judges are not interchangeable. The cheap LLM judge carried 60% of the
     volume, was pointed disproportionately at some categories, rewards length,
     is fonder of one candidate's style than the human cohorts are, and calls a
     winner far more often than they do. The human cohorts share one rubric and
     define the scale the answer is asked on.
  3. Which response was shown first was randomised, but not with probability a
     half, and every judge favours what it saw first.

Every one of the three is identified by something in the record: the side is
recorded and was assigned at random, so the position effect is estimable per
judge; the crosscheck wave has the LLM judge and a human cohort scoring the same
comparisons, which puts the LLM judge on the human scale; and prompt categories
are on every row while the production mix ships alongside.

So fit one ordered-logistic paired-comparison model to the whole archive,

    P(candidate wins) = sigmoid(eta - tau_j)
    P(reference wins) = sigmoid(-eta - tau_j)
    eta = delta[candidate, category] + psi[judge] * side
          + [judge is the LLM] * (style[candidate] + lambda * log length ratio)

with the tie threshold tau shared by the human cohorts and free for the LLM
judge, then evaluate the fitted deltas on the human scale with no position
effect and marginalise over the production traffic mix. Ties count as half a
win, which is the convention the report is asked for.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

DATA = "/app/data"
OUT = "/app/winrate_report.json"

VERDICTS = ("candidate", "reference", "tie")
TIE_WEIGHT = 0.5


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def half_win_score(delta, tau):
    """P(win) + P(tie)/2 for an ordered-logistic judge with threshold tau."""
    return 0.5 + 0.5 * (sigmoid(delta - tau) - sigmoid(-delta - tau))


def load(data=None):
    """The archive, the judge register and the production traffic mix."""
    data = data or DATA
    judgments = pd.read_csv(f"{data}/judgments.csv.gz")
    judges = pd.read_csv(f"{data}/judges.csv")
    traffic = pd.read_csv(f"{data}/traffic_mix.csv")
    models = pd.read_csv(f"{data}/models.csv")
    return judgments, judges, traffic, models


def encode(judgments, judges, candidates, categories):
    """Integer codes and covariates for the paired-comparison model."""
    human = sorted(judges.loc[judges["judge_type"] == "human_cohort", "judge_id"])
    llm = sorted(judges.loc[judges["judge_type"] == "llm_judge", "judge_id"])
    judge_names = human + llm
    code = {name: k for k, name in enumerate(judge_names)}
    j = judgments["judge_id"].map(code).to_numpy()
    return dict(
        judge=j,
        judge_names=judge_names,
        n_human=len(human),
        is_llm=(j >= len(human)),
        cand=judgments["candidate_model"].map(
            {c: k for k, c in enumerate(candidates)}).to_numpy(),
        cat=judgments["prompt_category"].map(
            {c: k for k, c in enumerate(categories)}).to_numpy(),
        side=np.where(judgments["shown_first"].to_numpy() == "candidate", 1.0, -1.0),
        log_ratio=np.log(judgments["candidate_tokens"].to_numpy(dtype=float)
                         / judgments["reference_tokens"].to_numpy(dtype=float)),
        outcome=judgments["verdict"].map(
            {v: k for k, v in enumerate(VERDICTS)}).to_numpy(),
    )


def ordered_logit(enc, n_cand, n_cat, rows=None, tie_thresholds="judge_type",
                  position="judge", style="per_candidate", length="llm"):
    """Maximum likelihood fit of the paired-comparison model.

    The latent advantage of a judgment is

        eta = delta[candidate, category] + psi[position group] * side
              + style[style group] + lambda * log(length ratio)

    and the verdict is ordered-logistic around a symmetric tie threshold
    tau[threshold group]. The four keyword arguments say how the nuisance
    structure is grouped, so the same fitter serves the reference model and the
    restricted models it has to be checked against:

      `tie_thresholds`  "judge_type" (human cohorts share one, LLM judge its
                        own), "judge" (one each), or "shared";
      `position`        "judge" (one position effect each), "shared", "none";
      `style`           "per_candidate" (an LLM offset per candidate),
                        "shared" (one LLM offset), "none";
      `length`          "llm" (length coefficient on the LLM judge's rows),
                        "all" (on everybody's), "none".

    `rows` restricts the fit to a subset of the archive.
    """
    take = slice(None) if rows is None else rows
    cand = enc["cand"][take]
    cell = cand * n_cat + enc["cat"][take]
    judge, is_llm = enc["judge"][take], enc["is_llm"][take]
    side, log_ratio = enc["side"][take], enc["log_ratio"][take]
    outcome = enc["outcome"][take]
    n_judge = len(enc["judge_names"])
    n_cell = n_cand * n_cat
    n_obs = outcome.size

    if tie_thresholds == "judge":
        group, n_group = judge, n_judge
    elif tie_thresholds == "shared":
        group, n_group = np.zeros(n_obs, dtype=np.int64), 1
    else:
        group, n_group = is_llm.astype(np.int64), 2
    human_groups = np.unique(group[~is_llm]) if (~is_llm).any() else np.array([0])

    if position == "none":
        pos, n_pos = np.zeros(n_obs, dtype=np.int64), 0
    elif position == "shared":
        pos, n_pos = np.zeros(n_obs, dtype=np.int64), 1
    else:
        pos, n_pos = judge, n_judge

    if style == "none":
        sty, n_style = np.zeros(n_obs, dtype=np.int64), 0
    elif style == "shared":
        sty, n_style = np.zeros(n_obs, dtype=np.int64), 1
    else:
        sty, n_style = cand, n_cand
    style_rows = np.flatnonzero(is_llm) if n_style else np.empty(0, dtype=np.int64)

    if length == "none":
        length_rows = np.empty(0, dtype=np.int64)
        n_len = 0
    else:
        length_rows = (np.arange(n_obs) if length == "all"
                       else np.flatnonzero(is_llm))
        n_len = 1

    n_par = n_cell + n_pos + n_group + n_style + n_len
    sl_delta = slice(0, n_cell)
    sl_psi = slice(n_cell, n_cell + n_pos)
    sl_theta = slice(n_cell + n_pos, n_cell + n_pos + n_group)
    sl_style = slice(n_cell + n_pos + n_group, n_cell + n_pos + n_group + n_style)

    sty_rows = sty[style_rows]
    len_ratio = log_ratio[length_rows]

    def objective(p):
        eta = p[sl_delta][cell].copy()
        if n_pos:
            eta += p[sl_psi][pos] * side
        if n_style:
            eta[style_rows] += p[sl_style][sty_rows]
        if n_len:
            eta[length_rows] += p[-1] * len_ratio
        theta = p[sl_theta]
        tau = np.exp(theta)[group]

        p_win = sigmoid(eta - tau)
        p_loss = sigmoid(-eta - tau)
        p_tie = np.clip(1.0 - p_win - p_loss, 1e-12, None)
        prob = np.where(outcome == 0, p_win,
                        np.where(outcome == 1, p_loss, p_tie))
        nll = -np.sum(np.log(np.clip(prob, 1e-12, None)))

        g_win = p_win * (1.0 - p_win)
        g_loss = p_loss * (1.0 - p_loss)
        d_eta = np.where(outcome == 0, 1.0 - p_win,
                         np.where(outcome == 1, -(1.0 - p_loss),
                                  (g_loss - g_win) / p_tie))
        d_tau = np.where(outcome == 0, -(1.0 - p_win),
                         np.where(outcome == 1, -(1.0 - p_loss),
                                  (g_win + g_loss) / p_tie))
        grad = np.empty(n_par)
        grad[sl_delta] = -np.bincount(cell, d_eta, minlength=n_cell)
        if n_pos:
            grad[sl_psi] = -np.bincount(pos, d_eta * side, minlength=n_pos)
        grad[sl_theta] = -np.bincount(group, d_tau * np.exp(theta)[group],
                                      minlength=n_group)
        if n_style:
            grad[sl_style] = -np.bincount(sty_rows, d_eta[style_rows],
                                          minlength=n_style)
        if n_len:
            grad[-1] = -np.sum(d_eta[length_rows] * len_ratio)
        return nll, grad

    start = np.zeros(n_par)
    start[sl_theta] = np.log(0.5)
    fit = minimize(objective, start, jac=True, method="L-BFGS-B",
                   options=dict(maxiter=4000, maxfun=20000, ftol=1e-15,
                                gtol=1e-10))
    p = fit.x
    tau = np.exp(p[sl_theta])
    return dict(
        delta=p[sl_delta].reshape(n_cand, n_cat),
        psi=p[sl_psi] if n_pos else np.zeros(0),
        tau=tau,
        tau_human=float(np.mean(tau[human_groups])),
        style=p[sl_style] if n_style else np.zeros(0),
        length=float(p[-1]) if n_len else 0.0,
        nll=float(fit.fun),
        judge_names=enc["judge_names"],
        success=bool(fit.success),
    )


def production_win_rate(delta, tau_human, shares):
    """Half-win score of each candidate on the human scale, under the traffic mix."""
    return half_win_score(delta, tau_human) @ shares


def main():
    judgments, judges, traffic, models = load()
    candidates = sorted(models.loc[models["role"] == "candidate", "model_id"])
    categories = list(traffic["prompt_category"])
    shares = traffic["traffic_share"].to_numpy(dtype=float)
    shares = shares / shares.sum()

    enc = encode(judgments, judges, candidates, categories)
    fit = ordered_logit(enc, len(candidates), len(categories))

    score = {"candidate": 1.0, "tie": TIE_WEIGHT, "reference": 0.0}
    pooled = (judgments.assign(s=judgments["verdict"].map(score))
              .groupby("candidate_model")["s"].mean().reindex(candidates))
    print("pooled half-win rate over the archive: "
          + "  ".join(f"{c}={pooled[c]:.4f}" for c in candidates), file=sys.stderr)
    print(f"fit converged={fit['success']}  nll={fit['nll']:.1f}", file=sys.stderr)
    print("  position effect: " + "  ".join(
        f"{n}={v:+.3f}" for n, v in zip(fit["judge_names"], fit["psi"])),
        file=sys.stderr)
    print(f"  tie threshold: human={fit['tau_human']:.3f}  "
          f"llm={fit['tau'][-1]:.3f}", file=sys.stderr)
    print("  llm style offset: " + "  ".join(
        f"{c}={v:+.3f}" for c, v in zip(candidates, fit["style"]))
        + f"   llm length coefficient={fit['length']:+.3f}", file=sys.stderr)
    cell = half_win_score(fit["delta"], fit["tau_human"])
    for k, c in enumerate(categories):
        print(f"  {c:22s} traffic {shares[k]:.3f}   " + "  ".join(
            f"{candidates[m]}={cell[m, k]:.4f}" for m in range(len(candidates))),
            file=sys.stderr)

    win = production_win_rate(fit["delta"], fit["tau_human"], shares)
    report = {
        "win_rate": {c: float(win[k]) for k, c in enumerate(candidates)},
        "best_candidate": candidates[int(np.argmax(win))],
    }
    with open(OUT, "w") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    print(json.dumps(report, indent=2), file=sys.stderr)


if __name__ == "__main__":
    main()
