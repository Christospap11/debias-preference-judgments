"""Verifier for agent-eval/debias-preference-judgments.

Ground truth is the generating process's own per-(candidate, category)
preference probability on the human cohorts' scale with no position effect,
marginalised over the production traffic mix, recorded when the archive was
built. It ships only under /tests, which is mounted after the solver has
finished, so nothing the agent can read or write takes part in deriving the
expected values: the three win rates and the best candidate are read from that
array and compared against the agent's /app/winrate_report.json.
"""
import json
import os

import numpy as np
import pytest

ARTIFACT = "/app/winrate_report.json"
TRUTH = "/tests/truth/preference_truth.npz"

CANDIDATES = ("aster-7b", "bramble-13b", "cedar-9b")

# absolute tolerance on a win rate, exactly as stated in instruction.md
TOL = 0.020


def expected():
    """The true production win rate of each candidate against the reference."""
    truth = np.load(TRUTH)
    order = [str(name) for name in truth["candidate"]]
    return {c: float(truth["win_rate"][order.index(c)]) for c in CANDIDATES}


def as_number(value, where):
    """Accept any JSON scalar that denotes a number; reject booleans and junk."""
    if isinstance(value, bool):
        pytest.fail(f"{where}: expected a number, got a boolean")
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            pass
    pytest.fail(f"{where}: expected a number, got {value!r}")


@pytest.fixture(scope="module")
def submitted():
    """Parse the agent's artifact, failing with a readable message if it is unusable."""
    if not os.path.isfile(ARTIFACT):
        pytest.fail(f"{ARTIFACT} was not produced")
    with open(ARTIFACT, "r") as handle:
        try:
            doc = json.load(handle)
        except json.JSONDecodeError as exc:
            pytest.fail(f"{ARTIFACT} is not valid JSON: {exc}")
    if not isinstance(doc, dict):
        pytest.fail(f"{ARTIFACT} must contain a JSON object")
    return doc


@pytest.fixture(scope="module")
def truth():
    return expected()


def figure(submitted, candidate):
    """Pull one graded win rate out of the artifact."""
    section = submitted.get("win_rate")
    assert isinstance(section, dict), "top-level key 'win_rate' must be a JSON object"
    assert candidate in section, f"win_rate has no entry for {candidate}"
    return as_number(section[candidate], f"win_rate.{candidate}")


def check(got, want, where):
    assert abs(got - want) <= TOL, (
        f"{where} = {got:.4f}, true value {want:.4f}, off by "
        f"{abs(got - want):.4f} ({abs(got - want) / want:.2%} in relative terms; "
        f"tolerance {TOL:.3f})")


def test_artifact_has_the_documented_schema(submitted):
    """/app/winrate_report.json carries a win_rate in [0, 1] for each of the three
    candidates plus a best_candidate naming one of them -- the schema given in the
    instruction."""
    for candidate in CANDIDATES:
        value = figure(submitted, candidate)
        assert 0.0 <= value <= 1.0, f"win_rate.{candidate} = {value} is not in [0, 1]"
    best = submitted.get("best_candidate")
    assert isinstance(best, str), "top-level key 'best_candidate' must be a string"
    assert best in CANDIDATES, \
        f"best_candidate must be one of {sorted(CANDIDATES)}, got {best!r}"


def test_aster_7b_win_rate_matches_truth(submitted, truth):
    """aster-7b's production win rate against the reference, as an unbiased judge
    would score it."""
    check(figure(submitted, "aster-7b"), truth["aster-7b"], "win_rate.aster-7b")


def test_bramble_13b_win_rate_matches_truth(submitted, truth):
    """bramble-13b's production win rate against the reference, as an unbiased judge
    would score it."""
    check(figure(submitted, "bramble-13b"), truth["bramble-13b"],
          "win_rate.bramble-13b")


def test_cedar_9b_win_rate_matches_truth(submitted, truth):
    """cedar-9b's production win rate against the reference, as an unbiased judge
    would score it."""
    check(figure(submitted, "cedar-9b"), truth["cedar-9b"], "win_rate.cedar-9b")


def test_best_candidate_names_the_strongest_model(submitted, truth):
    """best_candidate names whichever candidate truly carries the largest production
    win rate, which is not the candidate the archive's pooled rate crowns."""
    want = max(CANDIDATES, key=lambda c: truth[c])
    got = submitted["best_candidate"]
    assert got == want, \
        f"best_candidate = {got!r}, but {want!r} carries the largest win rate"
