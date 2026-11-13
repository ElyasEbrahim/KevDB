"""Easy mistakes in phase 18: that the betting confidence sequences cover the share at the time they stop (for labels only, with the
model's probabilities, and for their intersection), that labelling every row gives the exact share, that the stopping rules stop where
they should, that a good model lets the sequence stop earlier, and the cells of the standard. Synthetic data only: reads no data file,
calls no model."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "database"))

import p18_methods as M  # noqa: E402


def population(n=80, share=0.7, seed=0, noise=0.15):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < share).astype(float)
    p = np.clip(0.7 * y + 0.15 + rng.normal(0, noise, n), 0.01, 0.99)
    return y, p


def orders(n, R=2000, seed=1):
    return np.argsort(np.random.default_rng(seed).random((R, n)), axis=1)


@pytest.mark.parametrize("kinds", [("y",), ("r",), ("y", "r")])
@pytest.mark.parametrize("rule, h", [("width", 0.08), ("verdict", 0.10)])
def test_the_share_is_covered_when_the_sequence_stops(kinds, rule, h):
    y, p = population(share=0.62)  # close to the 60% line, so the verdict rule has to work for it
    order = orders(len(y))
    used, lo, hi, _ = M.betting(y, p, order, rule, h=h, kinds=kinds)
    miss = (lo > y.mean() + 1e-12) | (hi < y.mean() - 1e-12)
    assert miss.mean() <= 0.05 + 2.5 * np.sqrt(0.05 * 0.95 / len(miss))
    assert (used >= 1).all() and (used <= len(y)).all()


@pytest.mark.parametrize("kinds", [("y",), ("r",), ("y", "r")])
def test_an_unreachable_width_ends_with_one_share_left_the_exact_one(kinds):
    y, p = population(n=40, seed=3)
    used, lo, hi, _ = M.betting(y, p, orders(40, R=200), "width", h=0.0, kinds=kinds)
    # it stops only when a single candidate is left: at the last row, or earlier once the bets have ruled out the others
    assert np.allclose(lo, hi) and np.isclose(lo, y.mean()).mean() >= 0.95 and (used <= 40).all()


def test_verdicts_far_from_the_line_stop_early_and_are_right():
    y = np.r_[np.ones(90), np.zeros(10)]
    used, lo, hi, verdict = M.betting(y, None, orders(100, R=300), "verdict")
    assert (used < 100).mean() > 0.95 and verdict.all() and (lo >= 0.55).all()
    y = np.r_[np.ones(20), np.zeros(80)]
    used, lo, hi, verdict = M.betting(y, None, orders(100, R=300), "verdict")
    assert (~verdict).all() and (hi < 0.65).all()


def test_a_good_model_stops_the_sequence_earlier():
    y, _ = population(n=200, share=0.6, seed=5)
    order = orders(200, R=300)
    labels_only = M.betting(y, None, order, "width", h=0.08, kinds=("y",))[0].mean()
    perfect = M.betting(y, y.copy(), order, "width", h=0.08, kinds=("r",))[0].mean()
    good = M.betting(y, np.clip(y * 0.9 + 0.05, 0, 1), order, "width", h=0.08, kinds=("r",))[0].mean()
    assert perfect < 0.5 * labels_only and good < labels_only


def test_the_intersection_is_never_wider_than_its_parts_at_the_same_level():
    y, p = population(n=120, seed=7)
    order = orders(120, R=300)
    # with an unreachable width every run goes to the end, so compare the sets one step before the end via a reachable width
    for h in (0.12, 0.08):
        both = M.betting(y, p, order, "width", h=h, kinds=("y", "r"), alpha=0.10)[0]
        ylab = M.betting(y, p, order, "width", h=h, kinds=("y",), alpha=0.05)[0]
        rlab = M.betting(y, p, order, "width", h=h, kinds=("r",), alpha=0.05)[0]
        # alpha/2 each at 0.10 = each part at 0.05, so the intersection stops no later than the earlier part (unless it is empty, a miss)
        assert (both <= np.minimum(ylab, rlab)).mean() >= 0.99


def test_the_cells_are_those_of_the_standard():
    import p18_run as R

    names = [c.name for c in R.cells()]
    assert len(names) == len(set(names)) == 9
    assert "B2/BETX" in names and R.KINDS == {"BET0": ("y",), "BET": ("r",), "BETX": ("y", "r")}
