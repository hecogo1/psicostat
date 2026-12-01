"""One categorical variable vs expected proportions: chi-square goodness of fit (#43)."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats
from statsmodels.stats.power import GofChisquarePower

from psicostat import Design, analyze, build_report, make_template
from psicostat.cli import main
from psicostat.design import recommend
from psicostat.examples import example
from psicostat.power import sample_size
from psicostat.template import columns


def _design(**kw):
    return Design(**{"analysis": "onesample", "dv_type": "nominal", "dv_name": "apego",
                     "dv_levels": ["seguro", "evitativo", "ansioso"], **kw})


def _data(counts, levels, col="apego"):
    vals = np.repeat(levels, counts)
    return pd.DataFrame({"id": range(len(vals)), col: vals})


def test_recommendation_and_validation():
    rec = recommend(_design())
    assert rec.test == "chi2_gof" and rec.fallback is None and rec.family == "w"
    assert recommend(_design(dv_levels=["si", "no"])).fallback == "binomial"
    assert _design().expected_props == pytest.approx([1 / 3] * 3)            # empty = equal proportions
    assert _design(expected_props=[60, 25, 15]).expected_props == pytest.approx([.60, .25, .15])   # percentages rescaled
    assert _design(expected_props="0,6; 0,25; 0,15").expected_props == pytest.approx([.60, .25, .15])   # decimal comma
    assert _design(expected_props="2:1:1").expected_props == pytest.approx([.5, .25, .25])      # ratios
    for bad in ([.5, .5], [.5, .5, 0], "a, b, c"):
        with pytest.raises(ValueError):
            _design(expected_props=bad)
    with pytest.raises(ValueError):
        _design(dv_levels=["a"])
    with pytest.raises(ValueError):
        _design(alternative="greater")          # no one-sided goodness of fit
    with pytest.raises(ValueError):
        _design(equivalence_bound=0.3)          # no TOST either
    # reloading a saved design keeps the proportions
    d = _design(expected_props=[60, 25, 15])
    assert Design.from_dict(d.to_dict()).expected_props == pytest.approx(d.expected_props)


@pytest.mark.parametrize("props", [None, [.60, .25, .15]])
def test_chi_square_matches_scipy(props):
    counts, levels = [57, 41, 22], ["seguro", "evitativo", "ansioso"]
    d = _design(expected_props=props or [])
    res = analyze(d, _data(counts, levels))
    n = sum(counts)
    pi = np.array(props or [1 / 3] * 3)
    ref = stats.chisquare(counts, n * pi)
    r = res.rows[0]
    assert res.test == "chi2_gof" and r["df"] == f"2, N = {n}"
    assert r["stat"] == pytest.approx(ref.statistic) and r["p"] == pytest.approx(ref.pvalue)
    w = np.sqrt(ref.statistic / n)
    assert r["es_symbol"] == "w" and r["es"] == pytest.approx(w)
    # 95% CI for w inverts the noncentral χ² distribution (λ = N·w²)
    lo, hi = r["ci"]
    assert lo < w < hi
    if lo > 0:
        assert stats.ncx2.cdf(ref.statistic, 2, n * lo ** 2) == pytest.approx(.975, abs=1e-6)
    assert stats.ncx2.cdf(ref.statistic, 2, n * hi ** 2) == pytest.approx(.025, abs=1e-6)
    tab = res.descriptives
    assert list(tab["n_obs"]) == counts and tab["%_esp/%_exp"].to_numpy() == pytest.approx(100 * pi)
    exp = n * pi
    assert tab["z_res"].to_numpy() == pytest.approx((np.array(counts) - exp) / np.sqrt(exp * (1 - pi)))


def test_w_ci_not_capped_at_one():
    # strong misfit with a rare expected category: w > 1 is possible and its CI must not be truncated
    d = _design(expected_props=[.90, .05, .05])
    res = analyze(d, _data([10, 30, 20], ["seguro", "evitativo", "ansioso"]))
    r = res.rows[0]
    assert r["es"] > 1 and r["ci"][1] > r["es"]


def test_two_categories_adjusted_residual_and_binomial_fallback():
    # k = 2: χ² equals the squared adjusted residual (z test for one proportion)
    d = _design(dv_levels=["si", "no"], expected_props=[.3, .7], dv_name="ayuda")
    res = analyze(d, _data([40, 60], ["si", "no"], "ayuda"))
    assert res.rows[0]["stat"] == pytest.approx(res.descriptives["z_res"].iloc[0] ** 2)
    # small expected count: exact binomial test (scipy.stats.binomtest)
    d2 = _design(dv_levels=["si", "no"], expected_props=[.1, .9], dv_name="ayuda")
    res2 = analyze(d2, _data([6, 14], ["si", "no"], "ayuda"))
    ref = stats.binomtest(6, 20, .1)
    assert res2.planned_test == "chi2_gof" and res2.test == "binomial" and res2.fallback_reason == "a_expected"
    assert res2.rows[0]["p"] == pytest.approx(ref.pvalue)
    lo, hi = ref.proportion_ci(method="exact")
    txt = " ".join(build_report(res2, "es")["results"])
    assert "binomial exacta" in txt and f"[{lo:.2f}".replace("0.", ".") in txt
    # k ≥ 3 with small expected counts: χ² with a caution note
    res3 = analyze(_design(expected_props=[.8, .15, .05]), _data([15, 3, 2], ["seguro", "evitativo", "ansioso"]))
    assert res3.test == "chi2_gof" and not res3.assumptions[0]["ok"]
    assert any("frecuencias esperadas < 5" in n[0] for n in res3.notes)


def test_unknown_category_is_reported():
    from psicostat.analysis import DataError
    df = _data([10, 10, 10], ["seguro", "evitativo", "desorganizado"])
    with pytest.raises(DataError, match="desorganizado"):
        analyze(_design(), df)


def test_sample_size_matches_gpower_and_statsmodels():
    # G*Power (goodness-of-fit, w = 0.30, α = .05, 1 − β = .80): df = 1 → 88, df = 2 → 108, df = 3 → 122
    assert sample_size(_design(dv_levels=["a", "b"], effect_size=.3))["n_total"] == 88
    assert sample_size(_design(effect_size=.3))["n_total"] == 108
    assert sample_size(_design(dv_levels=list("abcd"), effect_size=.3))["n_total"] == 122
    ref = GofChisquarePower().solve_power(effect_size=.2, n_bins=5, alpha=.05, power=.9)
    assert sample_size(_design(dv_levels=list("abcde"), effect_size=.2, power=.9))["n_total"] == int(np.ceil(ref))
    # warning when the planned N leaves an expected count below 5
    ss = sample_size(_design(expected_props=[.96, .02, .02], effect_size=.5))
    assert any("≥ 5" in n[0] for n in ss["notes"])


def test_example_template_report_and_decimal_comma():
    d, df = example("goodness")
    assert [c[0] for c in columns(d)] == ["id", "apego"]
    tpl, dic = make_template(d, 10)
    assert list(tpl.columns) == ["id", "apego"] and dic.iloc[1]["valores/values"] == "seguro, evitativo, ansioso"
    res = analyze(d, df)
    es, en = build_report(res, "es", decimal_comma=True), build_report(res, "en")
    assert any("seguro = 60%, evitativo = 25%, ansioso = 15%" in p for _, p in es["methods"])
    assert any("expected proportions" in p for _, p in en["methods"])
    txt_es, txt_en = " ".join(es["results"]), " ".join(en["results"])
    assert "La discrepancia entre la distribución observada de apego y la esperada fue estadísticamente significativa" in txt_es
    assert "χ²(2; N = 120) =" in txt_es and "w = 0,26" in txt_es
    assert "expected distribution of apego" in txt_en and "seguro (z = −2.80)" in txt_en.replace("-", "−")
    assert len(res.figures) == 1


def test_cli_wizard_and_example(tmp_path, monkeypatch, capsys):
    # analysis 10 = onesample; nominal DV with 3 categories and expected percentages; medium effect (w = 0.3)
    answers = iter(["T", "Q", "10", "3", "apego", "seguro,evitativo,ansioso", "60;25;15", "2", "", "", "", "0"])
    monkeypatch.setattr("builtins.input", lambda *_: next(answers))
    assert main(["wizard", "--out", str(tmp_path / "w")]) == 0
    out = capsys.readouterr().out
    assert "bondad de ajuste" in out and "N = 108" in out
    assert open(tmp_path / "w" / "plantilla.csv").readline().strip() == "id,apego"
    ex = tmp_path / "ex"
    assert main(["example", "goodness", "--out", str(ex)]) == 0
    assert main(["analyze", str(ex / "diseno.json"), str(ex / "datos.csv"), "--out", str(tmp_path / "res")]) == 0
    assert "χ²(2, N = 120)" in capsys.readouterr().out
    assert (tmp_path / "res" / "figuras" / "fig_bondad_ajuste.png").exists()
