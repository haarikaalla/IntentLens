import numpy as np
import pytest
from scipy.special import expit, logit

from askwhen import (Costs, analytic_action, bayes_action, bayes_risk, boundary_local_bound, bound_summary,
                     decision_card, excess_cost, label_shift_boundary, label_shift_probability, no_information,
                     realised_cost, regions)
from askwhen.adaptive import run_policy
from askwhen.audit import auroc, holm, paired_bootstrap
from askwhen.calibration import (HistogramBinning, Isotonic, Platt, Temperature, brier, cv_select, ece_binned,
                                 ece_debiased, log_loss)
from askwhen.conformal import crc_threshold, group_means, hb_pvalue, intervention_losses, joint_ltt, ltt_threshold
from askwhen.fatigue import (Fatigue, always_ask_threshold, budgeted_lp, budgeted_policy, lagrangian_interval,
                             periodic_cost, simulate, solve_dp)

MAIN = Costs(2.0, 1.0, 0.25, 0.8)
GRID = [Costs(a, b, q, r) for a in (.5, 1, 2, 4) for b in (1, 2) for q in (.1, .25, .5) for r in (.5, .8)]


def test_regions_main_setting():
    r = regions(MAIN)
    assert r.ask_exists and r.lower == pytest.approx(0.3125) and r.upper == pytest.approx(0.84375)
    assert no_information(287 / 441, MAIN) == ("ask", pytest.approx(0.25 + 0.2 * 287 / 441))


@pytest.mark.parametrize("c", GRID)
def test_analytic_matches_numeric(c):
    p = np.linspace(0, 1, 2001)
    R = np.sort(np.stack([c.c_fn * p, c.c_q + (1 - c.rho) * np.minimum(c.c_fn * p, c.c_fp * (1 - p)),
                          c.c_fp * (1 - p)]), 0)
    nontie = R[1] - R[0] > 1e-9
    assert np.all((bayes_action(p, c) == analytic_action(p, c))[nontie])


def test_ask_condition_iff():
    for c in GRID:
        p = np.linspace(0, 1, 20001)
        numeric = np.any(bayes_action(p, c) == 1)
        assert numeric == regions(c).ask_exists


@pytest.mark.parametrize("c", GRID + [Costs(2, 1, 10, 0.0)])
def test_nested_bounds(c):
    rng = np.random.default_rng(0)
    p = rng.random(5000)
    q = expit(logit(np.clip(p, 1e-6, 1 - 1e-6)) / rng.uniform(.3, 3) + rng.normal(0, 1))
    ex = excess_cost(q, p, c)
    bl = boundary_local_bound(q, p, c, True)
    blw = boundary_local_bound(q, p, c, False)
    eceb = (c.c_fp + c.c_fn) * np.abs(q - p)
    assert np.all(ex >= -1e-12)
    assert np.all(ex <= bl + 1e-9) and np.all(bl <= blw + 1e-9) and np.all(blw <= eceb + 1e-9)


def test_binary_boundary_bound_is_exact():
    c = Costs(2, 1, 10, 0.0)
    rng = np.random.default_rng(1)
    p, q = rng.random(2000), rng.random(2000)
    assert np.allclose(excess_cost(q, p, c), boundary_local_bound(q, p, c, True))


def test_calibrated_has_zero_excess_and_noinfo_dominates():
    rng = np.random.default_rng(2)
    p = expit(rng.normal(logit(.651), 1.0, 100_000))
    assert bound_summary(p, p, MAIN)["excess"] == 0
    assert bayes_risk(p, MAIN).mean() <= bayes_risk(p.mean(), MAIN)[0] + 1e-12


def test_realised_cost_definition():
    y = np.array([0, 1])
    assert np.allclose(realised_cost([0.0, 0.0], y, MAIN), [0, 1])
    assert np.allclose(realised_cost([1.0, 1.0], y, MAIN), [2, 0])
    assert np.allclose(realised_cost([0.5, 0.5], y, MAIN), [0.25, 0.25 + 0.2])


def test_label_shift_roundtrip():
    b = label_shift_boundary(0.4, 0.65, 0.3)
    assert label_shift_probability(b, 0.65, 0.3) == pytest.approx(0.4)


def test_recalibrators_reduce_ece():
    rng = np.random.default_rng(3)
    p = expit(rng.normal(0.5, 1.2, 4000))
    y = (rng.random(4000) < p).astype(int)
    q = expit(3 * logit(p))
    for cls in (Platt, Temperature, Isotonic, HistogramBinning):
        m = cls().fit(q[:2000], y[:2000])
        assert ece_binned(m.predict(q[2000:]), y[2000:]) < ece_binned(q[2000:], y[2000:])
    assert Temperature().fit(q, y).T == pytest.approx(3, rel=0.25)
    assert ece_debiased(p, y) < ece_debiased(q, y)
    assert brier(p, y) < brier(q, y) and log_loss(p, y) < log_loss(q, y)
    assert cv_select(q, y, rng=0)[0] == "temperature"


def test_isotonic_is_monotone():
    rng = np.random.default_rng(4)
    q = rng.random(500)
    y = (rng.random(500) < q).astype(int)
    out = Isotonic().fit(q, y).predict(np.linspace(0, 1, 100))
    assert np.all(np.diff(out) >= -1e-12)


def test_group_means_and_conformal():
    loss = np.array([[1, 0, 1, 1.0]])
    assert np.allclose(group_means(loss, [0, 0, 1, 1]), [[0.5, 1.0]])
    rng = np.random.default_rng(5)
    q, y, g = rng.random(3000), rng.integers(0, 2, 3000), np.repeat(np.arange(300), 10)
    lam = np.r_[np.sort(np.unique(q)), 1 + 1e-9]
    fi, mh = intervention_losses(q, y, lam)
    unit = group_means(fi, g)
    l_crc = crc_threshold(unit, lam, 0.1)
    l_ltt = ltt_threshold(unit, lam, 0.1, 0.1)
    assert l_ltt >= l_crc
    assert hb_pvalue(0.0, 100, 0.1) < 0.01 and hb_pvalue(0.2, 100, 0.1) == pytest.approx(1.0)
    assert joint_ltt(unit, group_means(mh, g), lam, 1.0, 1.0, 0.1).all()


def test_paired_bootstrap_and_holm():
    rng = np.random.default_rng(6)
    d = rng.normal(-0.5, 1, 2000)
    out = paired_bootstrap(d, np.repeat(np.arange(200), 10), 2000, 0)
    assert out["hi"] < 0 and out["p"] < 0.01
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0


def test_budgeted_policy_matches_lp_and_mixes():
    atoms = np.array([0.2, 0.5, 0.65, 0.8])
    w = np.array([0.25, 0.25, 0.25, 0.25])
    for kappa in (0.1, 0.3, 0.6, 1.0):
        sol = budgeted_policy(MAIN, atoms, w, kappa)
        assert sol["rate"] <= kappa + 1e-12
        assert sol["cost"] == pytest.approx(budgeted_lp(MAIN, atoms, w, kappa), abs=1e-10)
    assert 0 < budgeted_policy(MAIN, atoms, w, 0.1)["theta"] < 1


def test_lagrangian_interval_shrinks():
    prev = lagrangian_interval(MAIN, 0.0)
    for lam in np.linspace(0.01, 0.3, 30):
        cur = lagrangian_interval(MAIN, lam)
        if cur is None:
            break
        assert cur[0] >= prev[0] and cur[1] <= prev[1]
        prev = cur


def test_fatigue_dp_structure():
    rng = np.random.default_rng(7)
    ps = expit(rng.normal(logit(.651), 1.0, 300))
    fat = Fatigue(beta=1.0, gamma=0.8)
    sol = solve_dp(MAIN, fat, ps, discount=0.95, n_grid=101)
    assert np.all(np.diff(sol.V) >= -1e-9)              # V nondecreasing in f
    assert np.all(sol.c_eff >= fat.cost(MAIN, sol.f_grid) - 1e-9)  # future fatigue cost >= 0
    stat = Fatigue()
    always = simulate(lambda p, f: True, MAIN, fat, ps)
    dp = simulate(lambda p, f: bool(sol.ask(p, f, MAIN)), MAIN, fat, ps)
    assert dp["cost"] <= always["cost"] + 1e-9
    assert simulate(lambda p, f: True, MAIN, stat, ps)["ask_rate"] == 1


def test_always_ask_threshold_matches_periodic():
    fat = Fatigue(beta=0.5, gamma=0.6)
    thr = always_ask_threshold(MAIN, fat)
    B = MAIN.c_fn * 0.651
    # choose rho so that rho * B straddles the threshold
    for rho in (0.95 * thr / B, 1.05 * thr / B):
        c = Costs(2, 1, 0.25, min(rho, 1))
        better = periodic_cost(1, 0.651, c, fat) <= periodic_cost(2, 0.651, c, fat)
        assert better == (c.rho * B >= thr)


def test_adaptive_runs_and_oracle_best():
    rng = np.random.default_rng(8)
    U, T = 50, 300
    rho = rng.beta(2, 2, U)
    p = expit(rng.normal(logit(.651), 1.0, (U, T)))
    oracle = run_policy("oracle", rho, p, MAIN, rng=0)[0].sum(1)
    for name in ("always_ask", "thompson", "ucb", "greedy", "plugin", "minimax"):
        c, a = run_policy(name, rho, p, MAIN, rng=1)
        assert c.shape == (U, T) and (c.sum(1) >= oracle - 1e-9).all()


def test_decision_card_renders():
    s = decision_card(MAIN, 0.651)
    assert "always ask" in s and "0.380" in s


@pytest.mark.parametrize("c", GRID)
def test_voi_decomposition_equals_jensen_gap(c):
    from askwhen import kinks, voi_decomposition
    rng = np.random.default_rng(9)
    q = rng.beta(2, 1.2, 50_000)
    pi = q.mean()
    d = voi_decomposition(q, pi, c)
    assert d["voi"] == pytest.approx(bayes_risk(pi, c)[0] - bayes_risk(q, c).mean(), abs=1e-10)
    assert np.all(d["option_values"] >= -1e-12)
    assert kinks(c)[1].sum() == pytest.approx(c.c_fp + c.c_fn)


def test_voi_zero_within_one_piece():
    from askwhen import voi_decomposition
    q = np.random.default_rng(10).uniform(0.4, 0.6, 1000)  # inside (l, t) at MAIN
    assert voi_decomposition(q, q.mean(), MAIN)["voi"] == pytest.approx(0, abs=1e-12)


def test_greedy_trap_after_one_failure():
    # Beta(1,1) prior, one failed response -> posterior mean 1/3 < c_Q / B_max = 0.375: greedy stops asking.
    from askwhen.adaptive import run_policy
    p = np.full((2000, 50), MAIN.t)
    cost, asked = run_policy("greedy", np.full(2000, 0.9), p, MAIN, rng=11)
    first_fail = asked[:, 0]  # always asks at t=0 (prior mean 0.5 > 0.375)
    assert first_fail.all()
    stopped = ~asked[:, 1:].any(1)
    assert 0.05 < stopped.mean() < 0.15  # approx P(first response fails) = 0.1
