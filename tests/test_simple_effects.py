"""Simple effects after a significant interaction in the between-subjects factorial ANOVA (#46)."""
import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests

from psicostat import Design, analyze, build_report
from psicostat import effects as E
from psicostat.analysis import simple_effects
from psicostat.examples import example
from psicostat.report import methods_text


def _design(levels_b=("facil", "dificil"), **kw):
    return Design(**{"analysis": "compare", "design": "between", "n_factors": 2, "n_groups": 3,
                     "levels": ["control", "breve", "intensiva"], "levels_b": list(levels_b),
                     "iv_name": "terapia", "factor_b_name": "dificultad", "dv_name": "aciertos", **kw})


def _data(mu, sizes, seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    for (a, b), m in mu.items():
        for v in rng.normal(m, 3, sizes[(a, b)]):
            rows.append({"terapia": a, "dificultad": b, "aciertos": v})
    df = pd.DataFrame(rows)
    df.insert(0, "id", range(len(df)))
    return df


MU = {("control", "facil"): 15, ("control", "dificil"): 9, ("breve", "facil"): 15,
      ("breve", "dificil"): 12, ("intensiva", "facil"): 16, ("intensiva", "dificil"): 15}
UNBAL = {("control", "facil"): 14, ("control", "dificil"): 22, ("breve", "facil"): 17,
         ("breve", "dificil"): 11, ("intensiva", "facil"): 25, ("intensiva", "dificil"): 19}


def _reference(df):
    """Simple-effect F from the cell-means model (statsmodels f_test) — the definition used by SPSS/JASP."""
    df = df.copy()
    df["cell"] = df["terapia"] + "|" + df["dificultad"]
    fit = smf.ols("aciertos ~ C(cell) - 1", data=df).fit()
    names = list(fit.params.index)
    out = {}
    for fac, other in (("terapia", "dificultad"), ("dificultad", "terapia")):
        for lev in df[other].unique():
            cells = [n for n in names if (n.split("[")[1].rstrip("]").split("|")[1 if other == "dificultad" else 0]) == lev]
            R = np.zeros((len(cells) - 1, len(names)))
            for i, c in enumerate(cells[1:]):
                R[i, names.index(cells[0])], R[i, names.index(c)] = 1, -1
            ft = fit.f_test(R)
            out[(fac, f"{other} = {lev}")] = (float(np.squeeze(ft.fvalue)), float(ft.pvalue), int(ft.df_num), int(ft.df_denom))
    return out, fit


@pytest.mark.parametrize("sizes", [{k: 20 for k in MU}, UNBAL])
def test_simple_effects_match_cell_means_model(sizes):
    df = _data(MU, sizes)
    res = analyze(_design(), df)
    assert res.rows[2]["p"] < .05
    tab = res.extra_tables["simple_effects"]
    assert len(tab) == 2 + 3                              # terapia at 2 levels of dificultad, dificultad at 3 levels of terapia
    ref, fit = _reference(df)
    mse, df_res = fit.mse_resid, fit.df_resid
    for _, r in tab.iterrows():
        F, p, df1, df2 = ref[(r["efecto/effect"], r["en/at"])]
        assert r["F"] == pytest.approx(F, rel=1e-8)
        assert r["p"] == pytest.approx(p, rel=1e-6)
        assert r["gl/df"] == f"{df1}, {df2}"
        # η²p = SS / (SS + SS_error) and its noncentral-F CI
        assert r["η²p"] == pytest.approx(F * df1 / (F * df1 + df2))
        lo, hi = E.partial_eta2_ci(F, df1, df2)
        assert (r["IC95_inf/CI95_low"], r["IC95_sup/CI95_high"]) == pytest.approx((lo, hi))
    # equivalently: between-groups SS of the subset divided by the pooled MS_error of the full model
    sub = df[df["dificultad"] == "dificil"]
    f_sub, _ = stats.f_oneway(*[g["aciertos"] for _, g in sub.groupby("terapia")])
    within = sum(((g["aciertos"] - g["aciertos"].mean()) ** 2).sum() for _, g in sub.groupby("terapia"))
    mse_sub = within / (len(sub) - 3)
    row = tab[(tab["efecto/effect"] == "terapia") & (tab["en/at"] == "dificultad = dificil")].iloc[0]
    assert row["F"] == pytest.approx(f_sub * mse_sub / mse)
    assert df_res == len(df) - 6
    # Holm within each family, in the order of the design levels
    for fac, fam in tab.groupby("efecto/effect"):
        assert fam["p_Holm"].to_numpy() == pytest.approx(multipletests(fam["p"], method="holm")[1])
    assert list(tab["en/at"]) == ["dificultad = facil", "dificultad = dificil", "terapia = control", "terapia = breve", "terapia = intensiva"]


def test_simple_effects_function_directly():
    df = _data(MU, {k: 15 for k in MU}, seed=3)
    fit = smf.ols("aciertos ~ C(terapia) * C(dificultad)", data=df).fit()
    tab = simple_effects(df, "terapia", "dificultad", "aciertos", fit.mse_resid, fit.df_resid)
    assert set(tab["efecto/effect"]) == {"terapia", "dificultad"}
    assert tab["p_Holm"].ge(tab["p"]).all() and tab["p_Holm"].le(1).all()


def test_no_simple_effects_without_interaction():
    no_int = {k: 15 + (2 if k[0] == "intensiva" else 0) + (-3 if k[1] == "dificil" else 0) for k in MU}
    df = _data(no_int, {k: 20 for k in MU}, seed=7)
    res = analyze(_design(), df)
    assert res.rows[2]["p"] >= .05
    assert "simple_effects" not in res.extra_tables
    assert not any("efectos simples" in p for p in build_report(res, "es")["results"])


def test_report_text_and_tables():
    df = _data(MU, {k: 20 for k in MU})
    res = analyze(_design(), df)
    es, en = build_report(res, "es"), build_report(res, "en")
    t_es = next(p for p in es["results"] if "efectos simples" in p)
    t_en = next(p for p in en["results"] if "simple effects" in p)
    assert t_es.count("El efecto de ") == 2 and " fue significativo cuando dificultad = dificil (F(2, 114) = " in t_es
    assert "Holm" in t_es and "η²p" in t_es and "IC 95% [" in t_es
    assert " was significant when dificultad = dificil (F(2, 114) = " in t_en and "95% CI [" in t_en
    assert "Efectos simples de la interacción" in [n for n, _ in es["tables"]]
    assert "Simple effects of the interaction" in [n for n, _ in en["tables"]]
    comma = build_report(res, "es", decimal_comma=True)
    t_c = next(p for p in comma["results"] if "efectos simples" in p)
    assert "F(2; 114) = " in t_c and "," in t_c.split("F(2; 114) = ")[1][:6]
    assert any("efectos simples" in p for _, p in methods_text(_design(), "es"))
    assert any("simple effects" in p for _, p in methods_text(_design(), "en"))


def test_factorial_example_decomposes_interaction():
    d, df = example("factorial")
    res = analyze(d, df)
    if res.rows[2]["p"] < d.alpha:
        tab = res.extra_tables["simple_effects"]
        assert len(tab) == 4 and tab["gl/df"].str.startswith("1, ").all()
    else:
        assert "simple_effects" not in res.extra_tables
