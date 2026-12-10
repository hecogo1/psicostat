"""Pairwise McNemar post hoc after a significant Cochran's Q (#48)."""
import itertools

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from statsmodels.stats.contingency_tables import cochrans_q, mcnemar
from statsmodels.stats.multitest import multipletests

from psicostat.analysis import _mcnemar_posthoc, analyze
from psicostat.design import Design
from psicostat.report import build_report


def _data(n=80, ps=(.3, .5, .7), seed=2):
    rng = np.random.default_rng(seed)
    base = rng.normal(0, 1, n)
    mat = np.column_stack([(rng.random(n) < stats.norm.cdf(base + stats.norm.ppf(p))).astype(int) for p in ps])
    levels = [f"t{j + 1}" for j in range(len(ps))]
    df = pd.DataFrame({"id": range(n), **{f"acierto_{lv}": mat[:, j] for j, lv in enumerate(levels)}})
    d = Design(analysis="compare", design="within", dv_type="nominal", n_groups=len(ps), levels=levels,
               dv_name="acierto", iv_name="tiempo")
    return d, df, mat


def _reference(mat):
    """Pairwise McNemar from statsmodels on the crosstab of each pair, Holm via multipletests."""
    out = []
    for i, j in itertools.combinations(range(mat.shape[1]), 2):
        tab = pd.crosstab(mat[:, i], mat[:, j]).reindex(index=[0, 1], columns=[0, 1], fill_value=0).values
        exact = tab[0, 1] + tab[1, 0] < 25
        r = mcnemar(tab, exact=exact, correction=True)
        out.append((tab[1, 0], tab[0, 1], exact, r.statistic, r.pvalue))
    return out


@pytest.mark.parametrize("n,ps,seed", [(80, (.3, .5, .7), 2), (30, (.2, .5, .8, .6), 5)])
def test_pairwise_mcnemar_matches_statsmodels(n, ps, seed):
    _, _, mat = _data(n, ps, seed)
    names = [f"t{j + 1}" for j in range(len(ps))]
    ph = _mcnemar_posthoc(mat, names)
    ref = _reference(mat)
    assert len(ph) == len(ps) * (len(ps) - 1) // 2
    for (_, row), (n10, n01, exact, stat, p) in zip(ph.iterrows(), ref):
        assert (row["n_10"], row["n_01"]) == (n10, n01)
        assert row["prueba/test"] == ("binomial" if exact else "χ²")
        assert row["estadístico/statistic"] == pytest.approx(stat)
        assert row["p"] == pytest.approx(p)
    assert ph["p_ajust/p_adj"].to_numpy() == pytest.approx(multipletests([r[4] for r in ref], method="holm")[1])


def test_exact_binomial_and_chi2_textbook_values():
    # 10 vs 0 discordant pairs: exact two-sided binomial p = 2 × .5^10 = .001953
    a = np.array([1] * 10 + [0] * 5 + [1] * 5)
    b = np.array([0] * 10 + [0] * 5 + [1] * 5)
    ph = _mcnemar_posthoc(np.column_stack([a, b]), ["A", "B"])
    assert ph.loc[0, "prueba/test"] == "binomial"
    assert ph.loc[0, "p"] == pytest.approx(2 * .5 ** 10)
    assert ph.loc[0, "g_C"] == pytest.approx(.5)
    # 30 vs 10 discordant pairs: χ² with continuity correction = (|30 − 10| − 1)² / 40 = 9.025
    a = np.array([1] * 30 + [0] * 10 + [1] * 20)
    b = np.array([0] * 30 + [1] * 10 + [1] * 20)
    ph = _mcnemar_posthoc(np.column_stack([a, b]), ["A", "B"])
    assert ph.loc[0, "prueba/test"] == "χ²"
    assert ph.loc[0, "estadístico/statistic"] == pytest.approx(9.025)
    assert ph.loc[0, "p"] == pytest.approx(stats.chi2.sf(9.025, 1))
    assert ph.loc[0, "g_C"] == pytest.approx(.25)
    assert 0 <= ph.loc[0, "IC95_inf/CI95_low"] <= .25 <= ph.loc[0, "IC95_sup/CI95_high"] <= .5


def test_significant_q_adds_posthoc_table_and_apa_text():
    d, df, mat = _data()
    res = analyze(d, df)
    assert res.rows[0]["p"] == pytest.approx(cochrans_q(mat).pvalue) and res.rows[0]["p"] < .05
    assert res.posthoc_method == "McNemar (Holm)"
    assert list(res.posthoc[["A", "B"]].itertuples(index=False, name=None)) == [("t1", "t2"), ("t1", "t3"), ("t2", "t3")]
    es, en = build_report(res, "es"), build_report(res, "en")
    es_txt, en_txt = " ".join(es["results"]), " ".join(en["results"])
    assert "Las comparaciones post hoc (McNemar (Holm))" in es_txt and "t1 vs t3" in es_txt
    assert "Post hoc comparisons (McNemar (Holm))" in en_txt and "Clopper-Pearson" in en_txt
    assert any("McNemar" in str(t[0]) for t in es["tables"])


def test_non_significant_q_has_no_posthoc():
    d, df, _ = _data(n=40, ps=(.5, .5, .5), seed=1)
    res = analyze(d, df)
    assert res.rows[0]["p"] >= .05
    assert res.posthoc is None


def test_cochran_example_and_cli(tmp_path):
    from psicostat.cli import main
    from psicostat.examples import EXAMPLES, example
    assert "cochran" in EXAMPLES
    d, df = example("cochran")
    res = analyze(d, df)
    assert res.test == "cochran" and res.posthoc_method == "McNemar (Holm)"
    ex = tmp_path / "ex"
    assert main(["example", "cochran", "--out", str(ex)]) == 0
    assert main(["analyze", str(ex / "diseno.json"), str(ex / "datos.csv"), "--out", str(ex / "res")]) == 0
    assert "McNemar (Holm)" in "".join(p.read_text(encoding="utf-8") for p in (ex / "res").glob("*.md"))
