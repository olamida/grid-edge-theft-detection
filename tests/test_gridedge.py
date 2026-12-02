import numpy as np, pytest
from gridedge.gen import FeederConfig, make_feeder, inject_thieves, SPD, invert_head
from gridedge.theft import THEFT_FUNCS, ALL_TYPES, MAIN_TYPES
from gridedge.detect import feeder_balance, zscore_scores, features
from gridedge.metrics import auc, threshold_at_fpr
from gridedge import nn, cexport, edge
from gridedge.localise import bisect_search

CFG = dict(n_customers=32, days=28)


def mk(seed=0, **kw):
    return make_feeder(FeederConfig(seed=seed, **{**CFG, **kw}))


def test_seed_determinism_and_difference():
    a, b, c = mk(3), mk(3), mk(4)
    assert np.array_equal(a.C, b.C) and np.array_equal(a.head, b.head)
    assert not np.array_equal(a.C, c.C)
    t1 = inject_thieves(a, 4, "intermittent", seed=1); t2 = inject_thieves(b, 4, "intermittent", seed=1)
    assert np.array_equal(t1.R, t2.R) and np.array_equal(t1.thief, t2.thief)


def test_feeder_energy_conservation_head_equals_load_plus_loss():
    f = mk(1, loss_unc=0.3, head_sigma=0.0)
    assert np.allclose(f.head, f.C.sum(0) + f.loss)
    assert (f.C >= 0).all() and f.loss.min() >= 0


def test_technical_loss_grows_with_load_squared():
    f = mk(2, loss_unc=0.0)
    assert np.allclose(f.loss, f.k_nom * f.load ** 2)
    hi, lo = f.load > np.percentile(f.load, 90), f.load < np.percentile(f.load, 10)
    assert (f.loss[hi] / f.load[hi]).mean() > 2 * (f.loss[lo] / f.load[lo]).mean()
    assert abs(f.loss.sum() / f.load.sum() - 0.05) < 0.03


def test_invert_head_roundtrip():
    f = mk(0, loss_unc=0.0)
    assert np.allclose(invert_head(f.head, f.k_nom), f.load)


@pytest.mark.parametrize("ty", ALL_TYPES)
def test_theft_changes_only_thieves_and_only_after_start(ty):
    f = mk(5)
    g = inject_thieves(f, 5, ty, start_day=10, seed=2)
    assert g.thief.sum() == 5 and (g.theft_type[g.thief] == ty).all()
    assert np.array_equal(g.C, f.C) and np.array_equal(g.head, f.head)        # truth and head meter untouched
    assert np.array_equal(g.R[~g.thief], f.R[~g.thief])                       # honest meters untouched
    assert np.array_equal(g.R[g.thief][:, :10 * SPD], f.R[g.thief][:, :10 * SPD])   # nothing before start
    assert (g.R[g.thief][:, 10 * SPD:] != f.R[g.thief][:, 10 * SPD:]).any()


def test_theft_mechanisms_do_what_they_claim():
    c = np.random.default_rng(0).gamma(2, 0.2, 20 * SPD); rng = np.random.default_rng(1)
    r = THEFT_FUNCS["constant_fraction"](c, rng, 0); ratio = r[c > 0] / c[c > 0]
    assert np.allclose(ratio, ratio[0]) and 0.3 <= 1 - ratio[0] <= 0.7
    r = THEFT_FUNCS["hours_zero"](c, rng, 0)
    assert (r == 0).any() and np.all((r == c) | (r == 0)) and r.sum() < c.sum()
    r = THEFT_FUNCS["flatten"](c, rng, 0)
    assert r.std() < c.std() and r.sum() < c.sum()
    r = THEFT_FUNCS["flatten_energy_preserved"](c, rng, 0)
    assert np.allclose(r.reshape(20, SPD).sum(1), c.reshape(20, SPD).sum(1)) and r.std() < c.std()
    r = THEFT_FUNCS["intermittent"](c, rng, 0).reshape(20, SPD); cd = c.reshape(20, SPD)
    full = np.isclose(r, cd).all(1); assert 0 < full.sum() < 20


def test_balance_clean_feeder_not_flagged_and_theft_flagged():
    f = mk(7, loss_unc=0.2, head_sigma=0.005, cust_sigma=0.01)
    res, tau = feeder_balance(f); assert res < tau
    g = inject_thieves(f, 8, "constant_fraction", seed=1)
    res, tau = feeder_balance(g); assert res > tau


def test_zscore_ranks_blatant_thieves_high():
    g = inject_thieves(mk(8, n_customers=60, days=42), 6, "constant_fraction", seed=3)
    zs, zp = zscore_scores(g.R)
    assert auc(zs, g.thief) > 0.95 and auc(zp, g.thief) > 0.95


def test_features_do_not_use_labels_or_leak_base_window():
    """Features computed from R only; a thief starting on day 14 leaves the first-14-day baseline untouched."""
    f = mk(9, n_customers=40, days=42); g = inject_thieves(f, 4, "hours_zero", seed=1)
    assert np.array_equal(g.R[:, :14 * SPD], f.R[:, :14 * SPD])
    X = features(g.R); assert X.shape == (40, 8) and np.isfinite(X).all()


def test_metrics_auc_and_threshold():
    assert auc([1, 2, 3, 4], [0, 0, 1, 1]) == 1.0 and auc([1, 1, 1, 1], [0, 0, 1, 1]) == 0.5
    h = np.arange(100.0); assert (h > threshold_at_fpr(h, 0.01)).mean() <= 0.01


@pytest.fixture(scope="module")
def qmodel():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 8)); y = (X[:, 0] + 0.5 * X[:, 1] > 0.3)
    p = nn.train(np.clip(X, -6, 6), y, [8, 8, 1], 0, epochs=200)
    return X, nn.quantise_model(p, X, 8, 8), p


def test_int_inference_bit_exact_vs_scalar_reference(qmodel):
    X, q, _ = qmodel; Xq = nn.quantise_input(q, X[:200])
    ref = np.array([nn.int_forward_ref(q, x) for x in Xq])
    assert np.array_equal(nn.int_forward_batch(q, Xq), ref)


def test_c_implementation_bit_exact_when_compiler_present(qmodel):
    X, q, _ = qmodel; Xq = nn.quantise_input(q, X[:100])
    out = cexport.compile_and_run(q, Xq)
    if out is None: pytest.skip("no C compiler")
    assert np.array_equal(out, [nn.int_forward_ref(q, x) for x in Xq])


def test_int8_tracks_float_ranking(qmodel):
    X, q, p = qmodel; yf = nn.forward(p, np.clip(X, -6, 6)); yq = nn.int_scores(q, np.clip(X, -6, 6))
    assert np.corrcoef(yf, yq)[0, 1] > 0.98


def test_bisection_finds_all_thieves_when_noise_free():
    for seed in range(5):
        f = mk(seed, n_customers=32, loss_unc=0.0, head_sigma=0.0, cust_sigma=0.0)
        g = inject_thieves(f, 5, list(MAIN_TYPES[:1]) + ["intermittent"], seed=seed)
        r = bisect_search(g, np.random.default_rng(seed))
        assert r["found"] == 5 and r["inspections"] == 5 and r["reads"] < 2 * 32


def test_bisection_clean_feeder_costs_one_read():
    f = mk(1, loss_unc=0.0, head_sigma=0.0, cust_sigma=0.0)
    r = bisect_search(f, np.random.default_rng(0)); assert r["reads"] == 1 and r["inspections"] == 0


def test_uplink_ordering():
    b = lambda p: edge.uplink_bytes_per_day(p, 8, flag_rate_per_window=0.02)
    assert b("raw_each_reading") > b("raw_daily_batch") > b("daily_features") > b("flags_only")
