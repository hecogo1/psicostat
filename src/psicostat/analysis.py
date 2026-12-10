"""Analysis of a filled CSV according to the design."""
from __future__ import annotations

import itertools
import os
import warnings
from dataclasses import dataclass, field

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from cycler import cycler
from matplotlib.ticker import MaxNLocator
from scipy import stats
from statsmodels.miscmodels.ordinal_model import OrderedModel
from statsmodels.multivariate.factor import Factor
from statsmodels.stats.anova import AnovaRM, anova_lm
from statsmodels.stats.contingency_tables import cochrans_q, mcnemar
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson

from . import effects as E
from .design import Design, recommend
from .template import columns

warnings.filterwarnings("ignore", category=FutureWarning)

PALETTE = ["#0F766E", "#3730A3", "#D97706", "#BE123C", "#0E7490", "#7C3AED"]
ACCENT = "#D97706"
plt.rcParams.update({
    "axes.prop_cycle": cycler(color=PALETTE), "font.family": "DejaVu Sans", "font.size": 10,
    "axes.edgecolor": "#94A3B8", "axes.labelcolor": "#1E293B", "axes.titleweight": "bold",
    "xtick.color": "#475569", "ytick.color": "#475569", "axes.grid": True, "grid.color": "#E7E3DA",
    "grid.linewidth": .8, "axes.axisbelow": True, "figure.facecolor": "white", "axes.facecolor": "#FFFDF8",
    "legend.frameon": False, "savefig.facecolor": "white",
})
SMALL_N = 30


class DataError(ValueError):
    pass


@dataclass
class Result:
    design: Design
    test: str
    planned_test: str
    fallback_reason: str | None = None          # assumption key that triggered fallback
    n: int = 0
    n_excluded: int = 0
    descriptives: pd.DataFrame | None = None
    assumptions: list = field(default_factory=list)   # dicts: key, detail, p, ok
    rows: list = field(default_factory=list)          # main inferential results
    posthoc: pd.DataFrame | None = None
    posthoc_method: str | None = None
    extra_tables: dict = field(default_factory=dict)
    figures: list = field(default_factory=list)
    notes: list = field(default_factory=list)          # (es, en)
    equivalence: dict | None = None                    # TOST results (see effects.tost) when design.equivalence_bound > 0


def _row(label, sym, df, stat, p, es_sym=None, es=None, ci=None, bounded=False, alternative="two-sided"):
    return {"alternative": alternative, "label": label, "stat_symbol": sym, "df": df, "stat": float(stat) if stat is not None else None,
            "p": float(p) if p is not None else None, "es_symbol": es_sym,
            "es": float(es) if es is not None else None,
            "ci": (float(ci[0]), float(ci[1])) if ci is not None else None, "bounded": bounded}


def _desc(series_by_group: dict, ordinal=False):
    out = []
    for g, x in series_by_group.items():
        x = pd.to_numeric(pd.Series(x), errors="coerce").dropna()
        se = x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
        tcrit = stats.t.ppf(.975, len(x) - 1) if len(x) > 1 else np.nan
        out.append({"grupo/group": g, "n": len(x), "M": x.mean(), "DT/SD": x.std(ddof=1),
                    "IC95_inf/CI95_low": x.mean() - tcrit * se, "IC95_sup/CI95_high": x.mean() + tcrit * se,
                    "Mdn": x.median(), "RIC/IQR": x.quantile(.75) - x.quantile(.25), "Min": x.min(), "Max": x.max()})
    return pd.DataFrame(out)


def _shapiro(x):
    x = np.asarray(x, float)
    if len(x) < 3 or np.ptp(x) == 0:
        return np.nan, np.nan
    if len(x) > 5000:
        x = np.random.default_rng(0).choice(x, 5000, replace=False)
    r = stats.shapiro(x)
    return r.statistic, r.pvalue


def _normality_groups(groups: dict, key="a_normality"):
    res, ok_all = [], True
    for g, x in groups.items():
        w, p = _shapiro(x)
        ok = not (p < .05)
        ok_all &= ok
        res.append({"key": key, "detail": f"{g}: W = {E.fmt_num(w, True, 3)}, {E.fmt_p(p)}", "p": p, "ok": ok})
    return res, ok_all


def _levene(groups: list):
    groups = [np.asarray(g, float) for g in groups if len(g) > 1]
    r = stats.levene(*groups, center="median")
    df2 = sum(len(g) for g in groups) - len(groups)
    return {"key": "a_homogeneity", "detail": f"F({len(groups) - 1}, {df2}) = {r.statistic:.2f}, {E.fmt_p(r.pvalue)}",
            "p": r.pvalue, "ok": not r.pvalue < .05}


def _outliers(groups: dict):
    n_out = 0
    for x in groups.values():
        x = np.asarray(x, float)
        if len(x) > 2 and np.std(x) > 0:
            n_out += int((np.abs(stats.zscore(x, ddof=1)) > 3).sum())
    return {"key": "a_outliers", "detail": f"{n_out}", "p": None, "ok": n_out == 0}


def _orth_contrasts(k):
    """k x (k - 1) orthonormal contrasts (columns orthogonal to the unit vector)."""
    return np.linalg.qr(np.column_stack([np.ones(k), np.eye(k)[:, :k - 1]]))[0][:, 1:]


def _sphericity(z, k=None, df=None):
    """Mauchly's W and p, and the Greenhouse-Geisser and Huynh-Feldt epsilons for one within-subjects effect.

    `z` is the n x p matrix of orthonormal-contrast scores of the effect (p = effect df) and `k` the total
    number of repeated-measures cells (ka·kb in a two-way design; default p + 1). `df` is the error df of
    the covariance matrix: n − 1 (default) for a single group, N − G for the pooled within-group matrix of a
    mixed design (pass scores already centred within each group). The p value includes the second-order
    term of R `mauchly.test` / `car::Anova` (hence afex and JASP); ε_HF is the Huynh-Feldt formula used by
    R `car`, ((df + 1)·p·ε_GG − 2) / [p·(df − p·ε_GG)], truncated to 1.
    """
    n, p = z.shape
    if p < 2:
        return 1.0, np.nan, 1.0, 1.0
    k = p + 1 if k is None else k
    df = n - 1 if df is None else df
    m = np.cov(z, rowvar=False, ddof=n - df)
    tr = np.trace(m)
    sign, logdet = np.linalg.slogdet(m)
    logw = logdet - p * np.log(tr / p) if sign > 0 else -np.inf
    rho = 1 - (2 * p ** 2 + p + 2) / (6 * p * df)
    w2 = (p + 2) * (p - 1) * (p - 2) * (2 * p ** 3 + 6 * p ** 2 + 3 * k + 2) / (288 * (df * p * rho) ** 2)
    chi = -df * rho * logw
    f = p * (p + 1) / 2 - 1
    p1, p2 = stats.chi2.sf(chi, f), stats.chi2.sf(chi, f + 4)
    pval = float(np.clip(p1 + w2 * (p2 - p1), 0, 1))
    gg = min(max(tr ** 2 / (p * np.trace(m @ m)), 1 / p), 1.0)
    hf = min(((df + 1) * p * gg - 2) / (p * (df - p * gg)), 1.0)
    return float(np.exp(logw)), pval, gg, hf


def _mauchly(mat):
    """Mauchly's test and Greenhouse-Geisser epsilon for an n x k matrix."""
    k = mat.shape[1]
    if k < 3:
        return 1.0, np.nan, 1.0
    w, pval, gg, _ = _sphericity(mat @ _orth_contrasts(k))
    return w, pval, gg


def _games_howell(groups: dict):
    k = len(groups)
    rows = []
    for (a, x), (b, y) in itertools.combinations(groups.items(), 2):
        n1, n2, v1, v2 = len(x), len(y), np.var(x, ddof=1), np.var(y, ddof=1)
        diff = np.mean(x) - np.mean(y)
        se = np.sqrt(v1 / n1 + v2 / n2)
        df = (v1 / n1 + v2 / n2) ** 2 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))
        q = abs(diff) / se * np.sqrt(2)
        p = stats.studentized_range.sf(q, k, df)
        g, _ = E.hedges_g(np.asarray(x), np.asarray(y))
        rows.append({"A": a, "B": b, "dif/diff": diff, "p_ajust/p_adj": min(p, 1.0), "g": g})
    return pd.DataFrame(rows)


def _tukey(groups: dict):
    names = list(groups)
    r = stats.tukey_hsd(*[np.asarray(groups[n]) for n in names])
    rows = []
    for i, j in itertools.combinations(range(len(names)), 2):
        x, y = np.asarray(groups[names[i]]), np.asarray(groups[names[j]])
        g, _ = E.hedges_g(x, y)
        rows.append({"A": names[i], "B": names[j], "dif/diff": x.mean() - y.mean(),
                     "p_ajust/p_adj": r.pvalue[i, j], "g": g})
    return pd.DataFrame(rows)


def _dunn(groups: dict):
    allv = np.concatenate([np.asarray(v) for v in groups.values()])
    ranks = stats.rankdata(allv)
    n = len(allv)
    _, counts = np.unique(allv, return_counts=True)
    tie = (counts ** 3 - counts).sum() / (12 * (n - 1))
    pos, mean_r, sizes = 0, {}, {}
    for g, v in groups.items():
        mean_r[g] = ranks[pos:pos + len(v)].mean()
        sizes[g] = len(v)
        pos += len(v)
    rows = []
    for a, b in itertools.combinations(groups, 2):
        se = np.sqrt((n * (n + 1) / 12 - tie) * (1 / sizes[a] + 1 / sizes[b]))
        z = (mean_r[a] - mean_r[b]) / se
        rows.append({"A": a, "B": b, "z": z, "p": 2 * stats.norm.sf(abs(z))})
    df = pd.DataFrame(rows)
    df["p_ajust/p_adj"] = multipletests(df["p"], method="holm")[1]
    return df


def _paired_posthoc(mat, names):
    rows = []
    for i, j in itertools.combinations(range(len(names)), 2):
        diff = mat[:, i] - mat[:, j]
        r = stats.ttest_rel(mat[:, i], mat[:, j])
        dz, _ = E.cohen_dz(diff)
        rows.append({"A": names[i], "B": names[j], "dif/diff": diff.mean(), "t": r.statistic, "p": r.pvalue, "d_z": dz})
    df = pd.DataFrame(rows)
    df["p_ajust/p_adj"] = multipletests(df["p"], method="holm")[1]
    return df


def _wilcoxon_posthoc(mat, names):
    rows = []
    for i, j in itertools.combinations(range(len(names)), 2):
        r = stats.wilcoxon(mat[:, i], mat[:, j])
        rows.append({"A": names[i], "B": names[j], "V": r.statistic, "p": r.pvalue,
                     "r_rb": E.rank_biserial_paired(mat[:, i] - mat[:, j])})
    df = pd.DataFrame(rows)
    df["p_ajust/p_adj"] = multipletests(df["p"], method="holm")[1]
    return df


def _mcnemar_posthoc(mat, names):
    """Pairwise McNemar tests after a significant Cochran's Q (#48), Holm-adjusted.

    Same rule as the McNemar analysis: exact binomial test if there are < 25 discordant pairs,
    otherwise χ² with continuity correction (Edwards, 1948). n_10 = 1 in A and 0 in B; n_01 = the reverse.
    Effect size: Cohen's g with the exact Clopper-Pearson 95% CI.
    """
    rows = []
    for i, j in itertools.combinations(range(len(names)), 2):
        x, y = mat[:, i], mat[:, j]
        n10, n01 = int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum())
        tab = np.array([[int(((x == 0) & (y == 0)).sum()), n01], [n10, int(((x == 1) & (y == 1)).sum())]])
        exact = (n10 + n01) < 25
        r = mcnemar(tab, exact=exact, correction=True)
        g, ci = E.cohen_g_mcnemar(n01, n10)
        rows.append({"A": names[i], "B": names[j], "n_10": n10, "n_01": n01,
                     "prueba/test": "binomial" if exact else "χ²", "estadístico/statistic": float(r.statistic),
                     "p": float(r.pvalue), "g_C": g, "IC95_inf/CI95_low": ci[0], "IC95_sup/CI95_high": ci[1]})
    df = pd.DataFrame(rows)
    df["p_ajust/p_adj"] = multipletests(df["p"], method="holm")[1]
    return df


# ------------------------------------------------------------------ plotting
def _save(fig, outdir, name):
    if outdir is None:
        plt.close(fig)
        return None
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, name)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _plot_groups(groups: dict, ylabel, outdir, name="fig_grupos.png"):
    fig, ax = plt.subplots(figsize=(6, 4))
    labels = list(groups)
    data = [np.asarray(groups[g], float) for g in labels]
    ax.boxplot(data, widths=.5, showfliers=False, patch_artist=True,
               boxprops={"facecolor": "#CCFBF1", "edgecolor": "#0F766E"}, medianprops={"color": "#0F766E", "lw": 2},
               whiskerprops={"color": "#64748B"}, capprops={"color": "#64748B"})
    ax.set_xticks(range(1, len(labels) + 1), labels)
    rng = np.random.default_rng(1)
    for i, x in enumerate(data, start=1):
        ax.scatter(i + rng.uniform(-.12, .12, len(x)), x, s=12, alpha=.55, color="#3730A3", edgecolor="none")
        ax.errorbar(i + .3, x.mean(), yerr=stats.sem(x) * 1.96, fmt="D", color=ACCENT, capsize=4)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, outdir, name)


def _plot_profiles(mat, names, ylabel, outdir, name="fig_medidas.png"):
    fig, ax = plt.subplots(figsize=(6, 4))
    x = np.arange(len(names))
    for row in mat:
        ax.plot(x, row, color="#0F766E", alpha=.18, lw=.8)
    m = mat.mean(axis=0)
    ax.errorbar(x, m, yerr=1.96 * mat.std(axis=0, ddof=1) / np.sqrt(len(mat)), color=ACCENT, lw=2.5, marker="o", capsize=4)
    ax.set_xticks(x, names)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, outdir, name)


def _plot_one_sample(x, mu0, xlabel, outdir, name="fig_una_muestra.png"):
    """Histogram of the sample with its mean ± 95% CI and the reference value μ₀."""
    x = np.asarray(x, float)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(x, bins="auto", color="#CCFBF1", edgecolor="#0F766E")
    m, half = x.mean(), stats.t.ppf(.975, len(x) - 1) * stats.sem(x)
    top = ax.get_ylim()[1]
    ax.set_ylim(0, top * 1.22)
    ax.axvline(mu0, color="#BE123C", ls="--", lw=2, label=f"μ₀ = {mu0:g}")
    ax.errorbar(m, top * 1.1, xerr=half, fmt="D", color=ACCENT, capsize=5, lw=2, label=f"M = {m:.2f} (IC/CI 95%)")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Frecuencia / Frequency")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(frameon=False, loc="upper left", fontsize=8.5)
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, outdir, name)


def _plot_gof(cats, obs_prop, exp_prop, xlabel, outdir, name="fig_bondad_ajuste.png"):
    """Observed vs expected proportion of each category."""
    fig, ax = plt.subplots(figsize=(6, 4))
    x = np.arange(len(cats))
    ax.bar(x - .2, 100 * np.asarray(obs_prop), .4, color="#0F766E", label="Observado / Observed")
    ax.bar(x + .2, 100 * np.asarray(exp_prop), .4, color="#CCFBF1", edgecolor="#0F766E", hatch="//", label="Esperado / Expected")
    ax.set_xticks(x, [str(c) for c in cats])
    ax.set_xlabel(xlabel)
    ax.set_ylabel("%")
    ax.legend(frameon=False, fontsize=8.5)
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, outdir, name)


def _plot_interaction(means: pd.DataFrame, ses: pd.DataFrame, xlabel, ylabel, outdir, name="fig_interaccion.png"):
    fig, ax = plt.subplots(figsize=(6, 4))
    x = np.arange(len(means.columns))
    for i, (g, row) in enumerate(means.iterrows()):
        ax.errorbar(x + (i - len(means) / 2) * .04, row.values, yerr=1.96 * ses.loc[g].values, marker="o", capsize=3, label=str(g))
    ax.set_xticks(x, [str(c) for c in means.columns])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, outdir, name)


def _plot_scatter(x, y, xlabel, ylabel, outdir, name="fig_dispersion.png"):
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(x, y, s=16, alpha=.65, color="#3730A3", edgecolor="none")
    b, a = np.polyfit(x, y, 1)
    xs = np.linspace(np.min(x), np.max(x), 50)
    ax.plot(xs, a + b * xs, color=ACCENT, lw=2.2)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, outdir, name)


def _plot_bars(tab: pd.DataFrame, outdir, name="fig_proporciones.png"):
    prop = tab.div(tab.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(6, 4))
    prop.plot(kind="bar", ax=ax, rot=0)
    ax.set_ylabel("%")
    ax.legend(frameon=False, title=tab.columns.name)
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, outdir, name)


# ------------------------------------------------------------------ helpers
def _num(df, col):
    return pd.to_numeric(df[col], errors="coerce")


def _check_columns(d: Design, df: pd.DataFrame):
    need = [c[0] for c in columns(d)]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise DataError(f"Faltan columnas / missing columns: {missing}")
    return need


def _groups_from(df, gcol, ycol, levels):
    out = {}
    present = [lv for lv in levels if lv in set(df[gcol].astype(str))]
    extra = sorted(set(df[gcol].astype(str)) - set(levels))
    for lv in present + extra:
        out[lv] = df.loc[df[gcol].astype(str) == lv, ycol].to_numpy(float)
    return out


# ------------------------------------------------------------------ main entry
def analyze(d: Design, data, outdir=None) -> Result:
    """Analyse a DataFrame or CSV path according to design `d`. Figures go to `outdir`."""
    df = pd.read_csv(data) if isinstance(data, (str, os.PathLike)) else data.copy()
    df.columns = [str(c).strip() for c in df.columns]
    rec = recommend(d)
    need = _check_columns(d, df)
    n0 = len(df)
    numeric_cols = [c for c in need if c != "id" and c not in (d.iv_name, d.factor_b_name)]
    if rec.test in ("chi2", "fisher", "chi2_gof", "binomial"):
        numeric_cols = []
    if rec.test in ("linreg", "logreg") and d.iv_type == "nominal":
        numeric_cols = [d.dv_name] if rec.test == "linreg" else []
    if rec.test == "ordreg":
        numeric_cols = [] if d.iv_type == "nominal" else [c for c in numeric_cols if c != d.dv_name]
    if rec.test == "mediation":
        numeric_cols = [d.mediator, d.dv_name] + ([] if d.iv_type == "nominal" else [d.iv_name])
    if rec.test == "reliability":
        numeric_cols = list(d.items)
    if rec.test in ("kappa", "fleiss"):
        numeric_cols = []
    if rec.test == "icc":
        numeric_cols = list(d.raters)
    if rec.test == "mixedlm":
        numeric_cols = list(d.predictors) + [d.dv_name]
    if rec.test == "moderation":
        numeric_cols = ([d.dv_name] + ([] if d.iv_type == "nominal" else [d.iv_name])
                        + ([] if d.moderator_type == "nominal" else [d.moderator]))
    for c in numeric_cols:
        df[c] = _num(df, c)
    df = df.replace("", np.nan).dropna(subset=[c for c in need if c != "id"])
    if len(df) < 3:
        raise DataError("Muy pocos casos completos / too few complete cases (< 3)")
    res = Result(design=d, test=rec.test, planned_test=rec.test, n=len(df), n_excluded=n0 - len(df))
    fn = {
        "ttest_ind": _two_groups, "mannwhitney": _two_groups,
        "ttest_paired": _paired, "wilcoxon": _paired,
        "ttest_one": _one_sample, "wilcoxon_one": _one_sample,
        "anova_oneway": _oneway, "kruskal": _oneway,
        "anova_factorial": _factorial, "ancova": _ancova,
        "anova_rm": _rm, "friedman": _rm, "anova_mixed": _mixed,
        "chi2": _chi2, "fisher": _chi2, "chi2_gof": _goodness_of_fit, "binomial": _goodness_of_fit, "mcnemar": _mcnemar, "cochran": _cochran,
        "pearson": _corr, "spearman": _corr, "linreg": _linreg, "logreg": _logreg, "ordreg": _ordreg, "mediation": _mediation,
        "moderation": _moderation, "reliability": _reliability,
        "kappa": _agreement, "fleiss": _agreement, "icc": _agreement, "mixedlm": _mixedlm,
    }[rec.test]
    fn(d, df, res, outdir)
    return res


def _two_groups(d, df, res, outdir):
    g = _groups_from(df, d.iv_name, d.dv_name, d.levels)
    if len(g) != 2:
        raise DataError(f"Se esperaban 2 grupos / expected 2 groups, found {list(g)}")
    (a, x), (b, y) = g.items()
    res.descriptives = _desc(g)
    if res.test == "ttest_ind":
        norm, ok = _normality_groups(g)
        res.assumptions += norm + [_levene([x, y]), _outliers(g)]
        if not ok and min(len(x), len(y)) < SMALL_N and d.auto_fallback:
            res.test, res.fallback_reason = "mannwhitney", "a_normality"
    if res.test == "ttest_ind":
        r = stats.ttest_ind(x, y, equal_var=False, alternative=d.alternative)
        gval, ci = E.hedges_g(x, y)
        res.rows.append(_row(f"{a} vs {b}", "t", f"{r.df:.2f}", r.statistic, r.pvalue, "g", gval, ci, alternative=d.alternative))
        if d.equivalence:
            _add_equivalence(res, E.tost_welch(x, y, d.equivalence_bound, d.equivalence_units, d.alpha), f"{a} − {b}")
    else:
        r = stats.mannwhitneyu(x, y, alternative=d.alternative)
        rb = E.rank_biserial_ind(x, y)
        ci = E.bootstrap_ci(E.rank_biserial_ind, [x, y])
        res.rows.append(_row(f"{a} vs {b}", "U", None, r.statistic, r.pvalue, "r_rb", rb, ci, bounded=True, alternative=d.alternative))
    res.figures.append(_plot_groups(g, d.dv_name, outdir))
    if d.equivalence and res.test != "ttest_ind":
        _equivalence_skipped(res)


def _wide(df, d, levels):
    cols = [f"{d.dv_name}_{lv}" for lv in levels]
    return df[cols].to_numpy(float), cols


def _paired(d, df, res, outdir):
    mat, _ = _wide(df, d, d.levels)
    x, y = mat[:, 0], mat[:, 1]
    diff = x - y
    res.descriptives = _desc({lv: mat[:, i] for i, lv in enumerate(d.levels)})
    if res.test == "ttest_paired":
        w, p = _shapiro(diff)
        res.assumptions.append({"key": "a_normality_diff", "detail": f"W = {E.fmt_num(w, True, 3)}, {E.fmt_p(p)}",
                                "p": p, "ok": not p < .05})
        res.assumptions.append(_outliers({"diff": diff}))
        if p < .05 and len(diff) < SMALL_N and d.auto_fallback:
            res.test, res.fallback_reason = "wilcoxon", "a_normality"
    lab = f"{d.levels[0]} vs {d.levels[1]}"
    if res.test == "ttest_paired":
        r = stats.ttest_rel(x, y, alternative=d.alternative)
        dz, ci = E.cohen_dz(diff)
        res.rows.append(_row(lab, "t", f"{len(diff) - 1}", r.statistic, r.pvalue, "d_z", dz, ci, alternative=d.alternative))
        if d.equivalence:
            _add_equivalence(res, E.tost_paired(diff, d.equivalence_bound, d.equivalence_units, d.alpha), f"{d.levels[0]} − {d.levels[1]}")
    else:
        r = stats.wilcoxon(x, y, alternative=d.alternative)
        rb = E.rank_biserial_paired(diff)
        ci = E.bootstrap_ci(lambda dd: E.rank_biserial_paired(dd), [diff])
        res.rows.append(_row(lab, "V", None, r.statistic, r.pvalue, "r_rb", rb, ci, bounded=True, alternative=d.alternative))
    res.figures.append(_plot_profiles(mat, d.levels, d.dv_name, outdir))
    if d.equivalence and res.test != "ttest_paired":
        _equivalence_skipped(res)


def _one_sample(d, df, res, outdir):
    x = df[d.dv_name].to_numpy(float)
    mu0 = float(d.test_value)
    diff = x - mu0
    if np.ptp(x) == 0:
        raise DataError("La VD no varía (todas las puntuaciones son iguales) / the DV has no variance")
    res.descriptives = _desc({d.dv_name: x})
    if res.test == "ttest_one":
        w, p = _shapiro(x)
        res.assumptions.append({"key": "a_normality", "detail": f"W = {E.fmt_num(w, True, 3)}, {E.fmt_p(p)}", "p": p, "ok": not p < .05})
        res.assumptions.append(_outliers({d.dv_name: x}))
        if p < .05 and len(x) < SMALL_N and d.auto_fallback:
            res.test, res.fallback_reason = "wilcoxon_one", "a_normality"
    lab = f"{d.dv_name} vs μ₀ = {mu0:g}"
    if res.test == "ttest_one":
        r = stats.ttest_1samp(x, mu0, alternative=d.alternative)
        dval, ci = E.cohen_dz(diff)
        res.rows.append(_row(lab, "t", f"{len(x) - 1}", r.statistic, r.pvalue, "d", dval, ci, alternative=d.alternative))
        if d.equivalence:
            _add_equivalence(res, E.tost_paired(diff, d.equivalence_bound, d.equivalence_units, d.alpha), "M − μ₀")
    else:
        if res.planned_test == "wilcoxon_one":
            res.assumptions.append(_outliers({d.dv_name: x}))
        if np.all(diff == 0):
            raise DataError("Todas las puntuaciones son iguales a μ₀ / all scores equal μ₀")
        r = stats.wilcoxon(diff, alternative=d.alternative)
        rb = E.rank_biserial_paired(diff)
        ci = E.bootstrap_ci(lambda dd: E.rank_biserial_paired(dd), [diff])
        res.rows.append(_row(lab, "V", None, r.statistic, r.pvalue, "r_rb", rb, ci, bounded=True, alternative=d.alternative))
    se = x.std(ddof=1) / np.sqrt(len(x))
    q = stats.t.ppf(.975, len(x) - 1)
    res.extra_tables["one_sample"] = pd.DataFrame([{
        "μ₀": mu0, "M": x.mean(), "M − μ₀": x.mean() - mu0, "IC95_inf/CI95_low": x.mean() - mu0 - q * se,
        "IC95_sup/CI95_high": x.mean() - mu0 + q * se, "Mdn": float(np.median(x)), "Mdn − μ₀": float(np.median(x)) - mu0,
        "% > μ₀": 100 * float(np.mean(x > mu0)), "% < μ₀": 100 * float(np.mean(x < mu0))}])
    res.figures.append(_plot_one_sample(x, mu0, d.dv_name, outdir))
    if d.equivalence and res.test != "ttest_one":
        _equivalence_skipped(res)


def _equivalence_skipped(res):
    res.notes.append(("No se realizó la prueba de equivalencia (TOST) porque se aplicó la alternativa no paramétrica; "
                      "interpreta el resultado no significativo con cautela, sin concluir que no hay efecto.",
                      "The equivalence test (TOST) was not run because the nonparametric alternative was used; "
                      "interpret a non-significant result with caution, without concluding there is no effect."))


def _add_equivalence(res, eq, label):
    """Store TOST results (two one-sided tests against −Δ and +Δ) and their table."""
    eq["label"] = label
    res.equivalence = eq
    conf = f"{round(eq['conf'] * 100):d}%"
    res.extra_tables["equivalence"] = pd.DataFrame([
        {"contraste/test": f"H₀: Δ ≤ {eq['low']:.2f}", "diferencia/difference": eq["diff"], "EE/SE": eq["se"],
         "gl/df": eq["df"], "t": eq["t_low"], "p": eq["p_low"]},
        {"contraste/test": f"H₀: Δ ≥ {eq['upp']:.2f}", "diferencia/difference": eq["diff"], "EE/SE": eq["se"],
         "gl/df": eq["df"], "t": eq["t_upp"], "p": eq["p_upp"]},
        {"contraste/test": f"TOST (IC/CI {conf} [{eq['ci'][0]:.2f}, {eq['ci'][1]:.2f}])", "diferencia/difference": eq["diff"],
         "EE/SE": eq["se"], "gl/df": eq["df"], "t": eq["t_low"] if eq["p_low"] >= eq["p_upp"] else eq["t_upp"], "p": eq["p"]},
    ])


def _oneway(d, df, res, outdir):
    g = _groups_from(df, d.iv_name, d.dv_name, d.levels)
    k, n = len(g), sum(len(v) for v in g.values())
    res.descriptives = _desc(g)
    lev = None
    if res.test == "anova_oneway":
        norm, ok = _normality_groups(g)
        lev = _levene(list(g.values()))
        res.assumptions += norm + [lev, _outliers(g)]
        if not ok and min(len(v) for v in g.values()) < SMALL_N and d.auto_fallback:
            res.test, res.fallback_reason = "kruskal", "a_normality"
        elif not lev["ok"]:
            res.test, res.fallback_reason = "welch_anova", "a_homogeneity"
    vals = list(g.values())
    if res.test == "anova_oneway":
        r = stats.f_oneway(*vals)
        df1, df2 = k - 1, n - k
        eta = r.statistic * df1 / (r.statistic * df1 + df2)
        res.rows.append(_row(d.iv_name, "F", f"{df1}, {df2}", r.statistic, r.pvalue, "η²p", eta,
                             E.partial_eta2_ci(r.statistic, df1, df2), bounded=True))
        if r.pvalue < d.alpha:
            res.posthoc, res.posthoc_method = _tukey(g), "Tukey HSD"
    elif res.test == "welch_anova":
        ns = np.array([len(v) for v in vals])
        ms = np.array([np.mean(v) for v in vals])
        vs = np.array([np.var(v, ddof=1) for v in vals])
        w = ns / vs
        mw = (w * ms).sum() / w.sum()
        A = (w * (ms - mw) ** 2).sum() / (k - 1)
        tmp = (((1 - w / w.sum()) ** 2) / (ns - 1)).sum()
        F = A / (1 + 2 * (k - 2) / (k ** 2 - 1) * tmp)
        df2 = (k ** 2 - 1) / (3 * tmp)
        p = stats.f.sf(F, k - 1, df2)
        om = max(0.0, (k - 1) * (F - 1) / ((k - 1) * (F - 1) + n))
        res.rows.append(_row(d.iv_name, "F", f"{k - 1}, {df2:.2f}", F, p, "ω²", om,
                             E.omega2_welch_ci(F, k - 1, df2, n), bounded=True))
        res.notes.append(("El IC 95% de ω² se obtuvo invirtiendo la distribución F no central con los grados de libertad de Welch "
                          "(Steiger, 2004); es aproximado porque la F de Welch solo sigue aproximadamente esa distribución.",
                          "The 95% CI for ω² was obtained by inverting the noncentral F distribution with Welch's degrees of freedom "
                          "(Steiger, 2004); it is approximate because Welch's F only approximately follows that distribution."))
        if p < d.alpha:
            res.posthoc, res.posthoc_method = _games_howell(g), "Games-Howell"
    else:
        r = stats.kruskal(*vals)
        eps = r.statistic / (n - 1)

        def _eps(*arrs):
            return stats.kruskal(*arrs).statistic / (sum(len(a) for a in arrs) - 1)
        res.rows.append(_row(d.iv_name, "H", f"{k - 1}", r.statistic, r.pvalue, "ε²", eps,
                             E.bootstrap_ci(_eps, vals, n_boot=1000), bounded=True))
        if r.pvalue < d.alpha:
            res.posthoc, res.posthoc_method = _dunn(g), "Dunn (Holm)"
    res.figures.append(_plot_groups(g, d.dv_name, outdir))


def _anova_table_rows(model, labels, res):
    tab = anova_lm(model, typ=3)
    ss_res, df_res = tab.loc["Residual", "sum_sq"], tab.loc["Residual", "df"]
    for term, lab in labels.items():
        F, p, df1 = tab.loc[term, "F"], tab.loc[term, "PR(>F)"], tab.loc[term, "df"]
        eta = tab.loc[term, "sum_sq"] / (tab.loc[term, "sum_sq"] + ss_res)
        res.rows.append(_row(lab, "F", f"{int(df1)}, {int(df_res)}", F, p, "η²p", eta,
                             E.partial_eta2_ci(F, df1, df_res), bounded=True))
    return tab


def simple_effects(df, a, b, y, mse, df_res, levels_a=None, levels_b=None):
    """Simple effects of each factor at each level of the other in a between-subjects A × B design (#46).

    F = [SS_between within the level / (k − 1)] / MS_error of the full A × B model, with (k − 1, df_error) df.
    This is the test of equal cell means in the cell-means model, so it is valid with unequal cell sizes
    (as SPSS /EMMEANS COMPARE, JASP and jamovi with the pooled error term). η²p = SS / (SS + SS_error),
    95% CI by noncentral F; p values Holm-adjusted within each family (effects of A; effects of B).
    """
    out = []
    for fac, other, lv_other in ((a, b, levels_b), (b, a, levels_a)):
        present = list(dict.fromkeys(df[other]))
        order = [lv for lv in (lv_other or []) if lv in present] + sorted(lv for lv in present if lv not in (lv_other or []))
        fam = []
        for lev in order:
            sub = df[df[other] == lev]
            groups = [grp[y].to_numpy(float) for _, grp in sub.groupby(fac)]
            if len(groups) < 2:
                continue
            m = sub[y].mean()
            ss = float(sum(len(g) * (g.mean() - m) ** 2 for g in groups))
            df1 = len(groups) - 1
            F = ss / df1 / mse
            ci = E.partial_eta2_ci(F, df1, df_res)
            fam.append({"efecto/effect": fac, "en/at": f"{other} = {lev}", "F": F, "gl/df": f"{df1}, {int(df_res)}",
                        "p": float(stats.f.sf(F, df1, df_res)), "η²p": ss / (ss + mse * df_res),
                        "IC95_inf/CI95_low": ci[0], "IC95_sup/CI95_high": ci[1]})
        if fam:
            adj = multipletests([r["p"] for r in fam], method="holm")[1]
            for r, ph in zip(fam, adj):
                r["p_Holm"] = float(ph)
        out += fam
    cols = ["efecto/effect", "en/at", "F", "gl/df", "p", "p_Holm", "η²p", "IC95_inf/CI95_low", "IC95_sup/CI95_high"]
    return pd.DataFrame(out, columns=cols)


def _factorial(d, df, res, outdir):
    a, b, y = d.iv_name, d.factor_b_name, d.dv_name
    df = df.copy()
    df[a], df[b] = df[a].astype(str), df[b].astype(str)
    cells = {f"{i}·{j}": grp[y].to_numpy(float) for (i, j), grp in df.groupby([a, b])}
    res.descriptives = _desc(cells)
    model = smf.ols(f"Q('{y}') ~ C(Q('{a}'), Sum) * C(Q('{b}'), Sum)", data=df).fit()
    resid_ok = _shapiro(model.resid)
    res.assumptions.append({"key": "a_normality", "detail": f"residuos/residuals: W = {E.fmt_num(resid_ok[0], True, 3)}, {E.fmt_p(resid_ok[1])}",
                            "p": resid_ok[1], "ok": not resid_ok[1] < .05})
    res.assumptions += [_levene(list(cells.values())), _outliers(cells)]
    ta, tb = f"C(Q('{a}'), Sum)", f"C(Q('{b}'), Sum)"
    tab = _anova_table_rows(model, {ta: a, tb: b, f"{ta}:{tb}": f"{a} × {b}"}, res)
    if res.rows[2]["p"] < d.alpha:              # significant interaction: decompose it (#46)
        df_res = tab.loc["Residual", "df"]
        res.extra_tables["simple_effects"] = simple_effects(df, a, b, y, tab.loc["Residual", "sum_sq"] / df_res, df_res,
                                                            d.levels, d.levels_b)
    for row, fac, lv in ((res.rows[0], a, d.levels), (res.rows[1], b, d.levels_b)):
        if row["p"] < d.alpha and df[fac].nunique() > 2:
            res.posthoc, res.posthoc_method = _tukey(_groups_from(df, fac, y, lv)), f"Tukey HSD ({fac})"
    means = df.pivot_table(index=a, columns=b, values=y, aggfunc="mean")
    ses = df.pivot_table(index=a, columns=b, values=y, aggfunc=lambda s: s.std(ddof=1) / np.sqrt(len(s)))
    res.figures.append(_plot_interaction(means, ses, b, y, outdir))


def _ancova(d, df, res, outdir):
    a, y, covs = d.iv_name, d.dv_name, d.covariates
    df = df.copy()
    df[a] = df[a].astype(str)
    g = _groups_from(df, a, y, d.levels)
    res.descriptives = _desc(g)
    cov_terms = " + ".join(f"Q('{c}')" for c in covs)
    model = smf.ols(f"Q('{y}') ~ C(Q('{a}'), Sum) + {cov_terms}", data=df).fit()
    inter = smf.ols(f"Q('{y}') ~ C(Q('{a}'), Sum) * ({cov_terms})", data=df).fit()
    cmp = anova_lm(model, inter)
    p_sl = cmp["Pr(>F)"].iloc[1]
    res.assumptions.append({"key": "a_slopes", "detail": f"F({int(cmp['df_diff'].iloc[1])}, {int(cmp['df_resid'].iloc[1])}) = "
                            f"{cmp['F'].iloc[1]:.2f}, {E.fmt_p(p_sl)}", "p": p_sl, "ok": not p_sl < .05})
    w, p = _shapiro(model.resid)
    res.assumptions.append({"key": "a_normality", "detail": f"residuos/residuals: W = {E.fmt_num(w, True, 3)}, {E.fmt_p(p)}", "p": p, "ok": not p < .05})
    res.assumptions.append(_levene(list(g.values())))
    labels = {f"C(Q('{a}'), Sum)": a}
    labels.update({f"Q('{c}')": c for c in covs})
    _anova_table_rows(model, labels, res)
    # adjusted (estimated marginal) means at covariate means
    grid = pd.DataFrame({a: list(g)})
    for c in covs:
        grid[c] = df[c].mean()
    pred = model.get_prediction(grid).summary_frame()
    res.extra_tables["adjusted_means"] = pd.DataFrame({"grupo/group": list(g), "M_ajust/M_adj": pred["mean"].values,
                                                       "EE/SE": pred["mean_se"].values})
    res.figures.append(_plot_groups(g, y, outdir))


def _rm_oneway_stats(mat):
    n, k = mat.shape
    M = mat.mean()
    ss_c = n * ((mat.mean(axis=0) - M) ** 2).sum()
    ss_s = k * ((mat.mean(axis=1) - M) ** 2).sum()
    ss_t = ((mat - M) ** 2).sum()
    ss_e = ss_t - ss_c - ss_s
    df1, df2 = k - 1, (k - 1) * (n - 1)
    F = (ss_c / df1) / (ss_e / df2)
    return F, df1, df2, ss_c / (ss_c + ss_e)


def _rm(d, df, res, outdir):
    if d.n_factors == 2:
        return _rm_two(d, df, res, outdir)
    mat, _ = _wide(df, d, d.levels)
    n, k = mat.shape
    res.descriptives = _desc({lv: mat[:, i] for i, lv in enumerate(d.levels)})
    eps = 1.0
    if res.test == "anova_rm":
        resid = (mat - mat.mean(axis=1, keepdims=True) - mat.mean(axis=0) + mat.mean()).ravel()
        w, p = _shapiro(resid)
        res.assumptions.append({"key": "a_normality", "detail": f"residuos/residuals: W = {E.fmt_num(w, True, 3)}, {E.fmt_p(p)}", "p": p, "ok": not p < .05})
        W, pm, eps = _mauchly(mat)
        res.assumptions.append({"key": "a_sphericity", "detail": f"W = {E.fmt_num(W, True, 3)}, {E.fmt_p(pm)}; ε_GG = {E.fmt_num(eps, True, 3)}",
                                "p": pm, "ok": not (pm < .05)})
        res.assumptions.append(_outliers({lv: mat[:, i] for i, lv in enumerate(d.levels)}))
        if p < .05 and n < SMALL_N and d.auto_fallback:
            res.test, res.fallback_reason = "friedman", "a_normality"
        elif not (pm < .05):
            eps = 1.0
    if res.test == "anova_rm":
        F, df1, df2, eta = _rm_oneway_stats(mat)
        df1e, df2e = df1 * eps, df2 * eps
        p = stats.f.sf(F, df1e, df2e)
        dfs = f"{df1}, {df2}" if eps == 1 else f"{df1e:.2f}, {df2e:.2f}"
        res.rows.append(_row(d.iv_name, "F", dfs, F, p, "η²p", eta, E.partial_eta2_ci(F, df1, df2), bounded=True))
        if eps < 1:
            res.notes.append((f"Se aplicó la corrección de Greenhouse-Geisser (ε = {eps:.3f}).",
                              f"The Greenhouse-Geisser correction was applied (ε = {eps:.3f})."))
        if p < d.alpha and k > 2:
            res.posthoc, res.posthoc_method = _paired_posthoc(mat, d.levels), "t pareadas / paired t (Holm)"
    else:
        r = stats.friedmanchisquare(*[mat[:, j] for j in range(k)])
        W = E.kendall_w(mat)
        ci = E.bootstrap_ci(lambda m: E.kendall_w(m), [mat], n_boot=1000)
        res.rows.append(_row(d.iv_name, "χ²", f"{k - 1}", r.statistic, r.pvalue, "W", W, ci, bounded=True))
        if r.pvalue < d.alpha:
            res.posthoc, res.posthoc_method = _wilcoxon_posthoc(mat, d.levels), "Wilcoxon (Holm)"
    res.figures.append(_plot_profiles(mat, d.levels, d.dv_name, outdir))


def _rm_two(d, df, res, outdir):
    a, b, y = d.iv_name, d.factor_b_name, d.dv_name
    long = []
    for _, row in df.iterrows():
        for la in d.levels:
            for lb in d.levels_b:
                long.append({"id": row["id"], a: la, b: lb, y: float(row[f"{y}_{la}_{lb}"])})
    long = pd.DataFrame(long)
    res.descriptives = _desc({f"{la}·{lb}": long.loc[(long[a] == la) & (long[b] == lb), y] for la in d.levels for lb in d.levels_b})
    tab = AnovaRM(long, y, "id", within=[a, b]).fit().anova_table
    # n x (ka·kb) matrix (columns: a1b1, a1b2, ..., a2b1, ...) and orthonormal contrasts per effect
    wide = long.pivot_table(index="id", columns=[a, b], values=y).reindex(columns=pd.MultiIndex.from_product([d.levels, d.levels_b]))
    ka, kb = len(d.levels), len(d.levels_b)
    ca, cb = _orth_contrasts(ka), _orth_contrasts(kb)
    contrasts = {a: np.kron(ca, np.ones((kb, 1)) / np.sqrt(kb)), b: np.kron(np.ones((ka, 1)) / np.sqrt(ka), cb),
                 f"{a}:{b}": np.kron(ca, cb)}
    corrected = []
    for term, lab in ((a, a), (b, b), (f"{a}:{b}", f"{a} × {b}")):
        F, df1, df2 = tab.loc[term, "F Value"], tab.loc[term, "Num DF"], tab.loc[term, "Den DF"]
        eps = 1.0
        if df1 > 1:
            W, pm, gg, hf = _sphericity(wide.to_numpy() @ contrasts[term], ka * kb)
            res.assumptions.append({"key": "a_sphericity", "detail": f"{lab}: W = {E.fmt_num(W, True, 3)}, {E.fmt_p(pm)}; "
                                                                     f"ε_GG = {E.fmt_num(gg, True, 3)}, ε_HF = {E.fmt_num(hf, True, 3)}",
                                    "p": pm, "ok": not pm < .05})
            if pm < .05:
                eps = gg
                corrected.append(f"{lab}: ε = {eps:.3f}")
        p = stats.f.sf(F, df1 * eps, df2 * eps)
        dfs = f"{int(df1)}, {int(df2)}" if eps == 1 else f"{df1 * eps:.2f}, {df2 * eps:.2f}"
        eta = F * df1 / (F * df1 + df2)
        res.rows.append(_row(lab, "F", dfs, F, p, "η²p", eta, E.partial_eta2_ci(F, df1, df2), bounded=True))
    if corrected:
        res.notes.append((f"Se aplicó la corrección de Greenhouse-Geisser a los efectos que violaron la esfericidad ({'; '.join(corrected)}).",
                          f"The Greenhouse-Geisser correction was applied to the effects that violated sphericity ({'; '.join(corrected)})."))
    means = long.pivot_table(index=a, columns=b, values=y, aggfunc="mean")
    ses = long.pivot_table(index=a, columns=b, values=y, aggfunc=lambda s: s.std(ddof=1) / np.sqrt(len(s)))
    res.figures.append(_plot_interaction(means, ses, b, y, outdir))


def _mixed(d, df, res, outdir):
    a, y = d.iv_name, d.dv_name
    df = df.copy()
    df[a] = df[a].astype(str)
    mat, _ = _wide(df, d, d.levels_b)
    grp = df[a].to_numpy()
    glevels = [lv for lv in d.levels if lv in set(grp)]
    N, k, G = mat.shape[0], mat.shape[1], len(glevels)
    M = mat.mean()
    subj_m = mat.mean(axis=1)
    ss_bs = k * ((subj_m - M) ** 2).sum()
    ss_a = sum(k * (grp == g).sum() * (mat[grp == g].mean() - M) ** 2 for g in glevels)
    ss_sa = ss_bs - ss_a
    ss_t = ((mat - M) ** 2).sum()
    ss_ws = ss_t - ss_bs
    cm = mat.mean(axis=0)
    ss_b_weighted = N * ((cm - M) ** 2).sum()
    ss_ab = sum((grp == g).sum() * ((mat[grp == g].mean(axis=0) - mat[grp == g].mean() - cm + M) ** 2).sum() for g in glevels)
    ss_err = ss_ws - ss_b_weighted - ss_ab
    # Type III SS for the within factor (R car::Anova type 3 / afex / SPSS): it tests the unweighted mean of the
    # group profiles, so with unequal n it uses the harmonic mean of the group sizes; identical to the
    # weighted SS when groups are balanced. SS_A, SS_A×B and both error terms are the same for every SS type here.
    n_g = np.array([(grp == g).sum() for g in glevels])
    gm = np.vstack([mat[grp == g].mean(axis=0) for g in glevels])
    um = gm.mean(axis=0)
    ss_b = G ** 2 / (1 / n_g).sum() * ((um - um.mean()) ** 2).sum()
    df_a, df_sa = G - 1, N - G
    df_b, df_ab, df_err = k - 1, (G - 1) * (k - 1), (N - G) * (k - 1)
    # sphericity on the within factor: pooled within-group covariance with N − G error df (car::Anova, afex, SPSS)
    W, pm, gg, hf = 1.0, np.nan, 1.0, 1.0
    if k > 2:
        centered = np.vstack([mat[grp == g] - mat[grp == g].mean(axis=0) for g in glevels])
        W, pm, gg, hf = _sphericity(centered @ _orth_contrasts(k), df=N - G)
    eps = gg if pm < .05 else 1.0
    cells = {f"{g}·{lb}": mat[grp == g, j] for g in glevels for j, lb in enumerate(d.levels_b)}
    res.descriptives = _desc(cells)
    resid = np.concatenate([(mat[grp == g] - mat[grp == g].mean(axis=0)).ravel() for g in glevels])
    w, p = _shapiro(resid)
    res.assumptions.append({"key": "a_normality", "detail": f"residuos/residuals: W = {E.fmt_num(w, True, 3)}, {E.fmt_p(p)}", "p": p, "ok": not p < .05})
    for j, lb in enumerate(d.levels_b):
        lv = _levene([mat[grp == g, j] for g in glevels])
        lv["detail"] = f"{lb}: " + lv["detail"]
        res.assumptions.append(lv)
    res.assumptions.append({"key": "a_sphericity", "detail": f"W = {E.fmt_num(W, True, 3)}, {E.fmt_p(pm)}; ε_GG = {E.fmt_num(gg, True, 3)}, "
                                                             f"ε_HF = {E.fmt_num(hf, True, 3)}" if k > 2 else "k = 2",
                            "p": pm if k > 2 else None, "ok": not pm < .05})
    for lab, ss, df1, sse, df2, e in ((a, ss_a, df_a, ss_sa, df_sa, 1.0), (d.factor_b_name, ss_b, df_b, ss_err, df_err, eps),
                                      (f"{a} × {d.factor_b_name}", ss_ab, df_ab, ss_err, df_err, eps)):
        F = (ss / df1) / (sse / df2)
        pval = stats.f.sf(F, df1 * e, df2 * e)
        dfs = f"{df1}, {df2}" if e == 1 else f"{df1 * e:.2f}, {df2 * e:.2f}"
        res.rows.append(_row(lab, "F", dfs, F, pval, "η²p", ss / (ss + sse), E.partial_eta2_ci(F, df1, df2), bounded=True))
    if eps < 1:
        res.notes.append((f"Efectos intra sujetos con corrección de Greenhouse-Geisser (ε = {eps:.3f}).",
                          f"Within-subjects effects with Greenhouse-Geisser correction (ε = {eps:.3f})."))
    if len(set(n_g.tolist())) > 1:
        res.notes.append(("Grupos de distinto tamaño: se usaron sumas de cuadrados de tipo III (como SPSS y R afex), "
                          "que dan el mismo peso a cada grupo en el efecto intra sujetos.",
                          "Unequal group sizes: Type III sums of squares were used (as in SPSS and R afex), "
                          "which weight each group equally in the within-subjects effect."))
    if res.rows[2]["p"] < d.alpha:
        rows = []
        for j, lb in enumerate(d.levels_b):
            r = stats.ttest_ind(*[mat[grp == g, j] for g in glevels[:2]], equal_var=False) if G == 2 else stats.f_oneway(*[mat[grp == g, j] for g in glevels])
            rows.append({d.factor_b_name: lb, "estadístico/statistic": r.statistic, "p": r.pvalue})
        ph = pd.DataFrame(rows)
        ph["p_ajust/p_adj"] = multipletests(ph["p"], method="holm")[1]
        res.posthoc = ph
        res.posthoc_method = "efectos simples del grupo en cada medida / simple effects of group at each measurement (Holm)"
    means = pd.DataFrame({lb: [mat[grp == g, j].mean() for g in glevels] for j, lb in enumerate(d.levels_b)}, index=glevels)
    ses = pd.DataFrame({lb: [stats.sem(mat[grp == g, j]) for g in glevels] for j, lb in enumerate(d.levels_b)}, index=glevels)
    res.figures.append(_plot_interaction(means, ses, d.factor_b_name, y, outdir))


def _chi2(d, df, res, outdir):
    a, b = d.iv_name, d.dv_name
    tab = pd.crosstab(df[a].astype(str), df[b].astype(str))
    res.descriptives = tab.reset_index()
    chi, p, dof, exp = stats.chi2_contingency(tab, correction=False)
    low = int((exp < 5).sum())
    res.assumptions.append({"key": "a_expected", "detail": f"{low}/{exp.size} < 5 (min = {exp.min():.2f})", "p": None, "ok": low == 0})
    n = int(tab.values.sum())
    kmin = min(tab.shape)
    v = np.sqrt(chi / (n * (kmin - 1)))
    if low and tab.shape == (2, 2) and d.auto_fallback:
        res.test, res.fallback_reason = "fisher", "a_expected"
        orr, pf = stats.fisher_exact(tab.values)
        res.rows.append(_row(f"{a} × {b}", "OR", None, orr, pf, "V", v, E.cramers_v_ci(chi, dof, n, kmin), bounded=True))
    else:
        res.rows.append(_row(f"{a} × {b}", "χ²", f"{dof}, N = {n}", chi, p, "V", v, E.cramers_v_ci(chi, dof, n, kmin), bounded=True))
        if low:
            res.notes.append(("Hay frecuencias esperadas < 5: interpreta con cautela o agrupa categorías.",
                              "Some expected counts are < 5: interpret with caution or collapse categories."))
    if tab.shape[0] > 2 or tab.shape[1] > 2:
        rs, cs = tab.sum(axis=1).values[:, None] / n, tab.sum(axis=0).values[None, :] / n
        adj = (tab.values - exp) / np.sqrt(exp * (1 - rs) * (1 - cs))
        res.posthoc = pd.DataFrame(adj, index=tab.index, columns=tab.columns).round(2).reset_index()
        res.posthoc_method = "residuos tipificados corregidos / adjusted standardized residuals (|z| > 1.96)"
    tab.columns.name = b
    res.figures.append(_plot_bars(tab, outdir))


def _goodness_of_fit(d, df, res, outdir):
    """One categorical variable vs expected proportions: χ² goodness of fit (exact binomial test if k = 2 and E < 5)."""
    y = df[d.dv_name].astype(str).str.strip()
    cats = list(d.dv_levels)
    unknown = sorted(set(y) - set(cats))
    if unknown:
        raise DataError(f"Categorías de {d.dv_name} que no están en el diseño / categories not in the design: {unknown}")
    obs = y.value_counts().reindex(cats, fill_value=0).to_numpy(float)
    n, k = int(obs.sum()), len(cats)
    pi = np.asarray(d.expected_props, float)
    exp = n * pi
    chi, p = stats.chisquare(obs, exp)
    dof = k - 1
    w = np.sqrt(chi / n)
    ci = E.cohen_w_ci(chi, dof, n)
    adj = (obs - exp) / np.sqrt(exp * (1 - pi))          # adjusted standardized residuals (Agresti, 2013)
    low = int((exp < 5).sum())
    res.assumptions.append({"key": "a_expected", "detail": f"{low}/{k} < 5 (min = {exp.min():.2f})", "p": None, "ok": low == 0})
    lab = f"{d.dv_name} ~ π₀"
    if low and k == 2 and d.auto_fallback:
        res.test, res.fallback_reason = "binomial", "a_expected"
        bt = stats.binomtest(int(obs[0]), n, pi[0])
        lo, hi = bt.proportion_ci(confidence_level=.95, method="exact")
        res.rows.append(_row(lab, "binomial", None, None, bt.pvalue, "w", w, ci))
        res.notes.append((f"Proporción observada de «{cats[0]}»: {E.fmt_num(obs[0] / n, True)}, IC 95% exacto de Clopper-Pearson "
                          f"[{E.fmt_num(lo, True)}, {E.fmt_num(hi, True)}], frente a la esperada π₀ = {E.fmt_num(pi[0], True)}.",
                          f"Observed proportion of “{cats[0]}”: {E.fmt_num(obs[0] / n, True)}, exact Clopper-Pearson 95% CI "
                          f"[{E.fmt_num(lo, True)}, {E.fmt_num(hi, True)}], against the expected π₀ = {E.fmt_num(pi[0], True)}."))
    else:
        res.rows.append(_row(lab, "χ²", f"{dof}, N = {n}", chi, p, "w", w, ci))
        if low:
            res.notes.append(("Hay frecuencias esperadas < 5: interpreta con cautela o agrupa categorías.",
                              "Some expected counts are < 5: interpret with caution or collapse categories."))
    res.descriptives = pd.DataFrame({
        "categoría/category": cats, "n_obs": obs.astype(int), "%_obs": 100 * obs / n, "%_esp/%_exp": 100 * pi,
        "n_esp/n_exp": exp, "z_res": adj})
    if k > 2:
        out = [f"{c} (z = {E.fmt_num(z)})" for c, z in zip(cats, adj) if abs(z) > 1.96]
        if out:
            res.notes.append(("Categorías que se alejan de lo esperado (residuo tipificado corregido |z| > 1.96; positivo = más casos "
                              f"de los esperados): {', '.join(out)}.",
                              "Categories departing from expectation (adjusted standardized residual |z| > 1.96; positive = more cases "
                              f"than expected): {', '.join(out)}."))
    res.figures.append(_plot_gof(cats, obs / n, pi, d.dv_name, outdir))


def _binary(series):
    s = series.astype(str).str.strip()
    m = {"1": 1, "0": 0, "1.0": 1, "0.0": 0, "si": 1, "sí": 1, "yes": 1, "no": 0}
    out = s.str.lower().map(m)
    if out.isna().any():
        raise DataError("Las columnas de McNemar/Cochran deben ser 0/1 / must be 0/1")
    return out.to_numpy(int)


def _mcnemar(d, df, res, outdir):
    cols = [f"{d.dv_name}_{lv}" for lv in d.levels]
    x, y = _binary(df[cols[0]]), _binary(df[cols[1]])
    tab = pd.crosstab(pd.Series(x, name=cols[0]), pd.Series(y, name=cols[1])).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
    res.descriptives = tab.reset_index()
    b, c = tab.loc[0, 1], tab.loc[1, 0]
    exact = (b + c) < 25
    r = mcnemar(tab.values, exact=exact, correction=True)
    gC, ci = E.cohen_g_mcnemar(int(b), int(c))
    res.rows.append(_row(f"{cols[0]} vs {cols[1]}", "binomial" if exact else "χ²", None if exact else "1",
                         r.statistic, r.pvalue, "g_C", gC, ci, bounded=True))
    if b + c:
        res.notes.append(("El IC 95% de la g de Cohen se calculó a partir del intervalo exacto de Clopper-Pearson para la proporción "
                          "de pares discordantes (Clopper y Pearson, 1934).",
                          "The 95% CI for Cohen's g was derived from the exact Clopper-Pearson interval for the proportion of "
                          "discordant pairs (Clopper & Pearson, 1934)."))
    tab.columns.name = cols[1]
    res.figures.append(_plot_bars(tab, outdir))


def _cochran(d, df, res, outdir):
    cols = [f"{d.dv_name}_{lv}" for lv in d.levels]
    mat = np.column_stack([_binary(df[c]) for c in cols])
    res.descriptives = pd.DataFrame({"condicion/condition": d.levels, "n": len(mat), "proporción/proportion": mat.mean(axis=0)})
    r = cochrans_q(mat)
    eq = E.eta2_q(mat)
    ci = E.bootstrap_ci(E.eta2_q, [mat], n_boot=1000)
    res.rows.append(_row(d.iv_name, "Q", f"{r.df}", r.statistic, r.pvalue, "η²_Q", eq, ci, bounded=True))
    res.notes.append(("Tamaño del efecto: η²_Q = Q / [N(k − 1)] (Serlin et al., 1982), con IC 95% bootstrap percentil "
                      "(1000 remuestreos de participantes).",
                      "Effect size: η²_Q = Q / [N(k − 1)] (Serlin et al., 1982), with a 95% percentile bootstrap CI "
                      "(1000 resamples of participants)."))
    if r.pvalue < d.alpha:              # significant Q: which conditions differ? (#48)
        res.posthoc, res.posthoc_method = _mcnemar_posthoc(mat, list(d.levels)), "McNemar (Holm)"
        res.notes.append(("Post hoc de la Q de Cochran: prueba de McNemar para cada par de condiciones (binomial exacta con menos de "
                          "25 pares discordantes; si no, χ² con corrección de continuidad), g de Cohen con IC 95% de Clopper-Pearson "
                          "y p corregidas por Holm (1979). n_10 = casos con 1 en A y 0 en B; n_01, al revés.",
                          "Cochran's Q post hoc: McNemar test for each pair of conditions (exact binomial with fewer than 25 "
                          "discordant pairs; otherwise continuity-corrected χ²), Cohen's g with Clopper-Pearson 95% CI and "
                          "Holm (1979) adjusted p values. n_10 = cases with 1 in A and 0 in B; n_01, the reverse."))
    res.figures.append(_plot_profiles(mat.astype(float), d.levels, "p(1)", outdir))


def _corr(d, df, res, outdir):
    x, y = df[d.iv_name].to_numpy(float), df[d.dv_name].to_numpy(float)
    n = len(x)
    res.descriptives = _desc({d.iv_name: x, d.dv_name: y})
    if res.test == "pearson":
        norm, ok = _normality_groups({d.iv_name: x, d.dv_name: y})
        res.assumptions += norm + [_outliers({"x": x, "y": y})]
        if not ok and n < SMALL_N and d.auto_fallback:
            res.test, res.fallback_reason = "spearman", "a_normality"
    if d.covariates:
        _partial_corr(d, df, res, x, y)
    elif res.test == "pearson":
        r, p = stats.pearsonr(x, y, alternative=d.alternative)
        res.rows.append(_row(f"{d.iv_name} – {d.dv_name}", "r", f"{n - 2}", r, p, "r", r, E.r_ci(r, n), bounded=True, alternative=d.alternative))
    else:
        r, p = stats.spearmanr(x, y, alternative=d.alternative)
        res.rows.append(_row(f"{d.iv_name} – {d.dv_name}", "r_s", f"{n - 2}", r, p, "r_s", r, E.r_ci(r, n, spearman=True), bounded=True, alternative=d.alternative))
    res.figures.append(_plot_scatter(x, y, d.iv_name, d.dv_name, outdir))


def _partial_corr(d, df, res, x, y):
    """Partial Pearson (or Spearman, on ranks) correlation controlling for d.covariates."""
    Z = df[d.covariates].to_numpy(float)
    k, n = Z.shape[1], len(x)
    sp = res.test == "spearman"
    if sp:
        x, y = stats.rankdata(x), stats.rankdata(y)
        Z = np.column_stack([stats.rankdata(z) for z in Z.T])
    r, _, dfree, p = E.partial_corr(x, y, Z, alternative=d.alternative)
    sym = "r_s" if sp else "r"
    res.rows.append(_row(f"{d.iv_name} – {d.dv_name}", sym, f"{dfree}", r, p, sym, r, E.r_ci(r, n, spearman=sp, k=k),
                         bounded=True, alternative=d.alternative))
    res.notes.append((f"Correlación parcial{' de Spearman (sobre rangos)' if sp else ''} controlando {', '.join(d.covariates)} "
                      f"(gl = N − 2 − {k}); el gráfico de dispersión muestra la relación de orden cero.",
                      f"Partial{' Spearman (rank-based)' if sp else ''} correlation controlling for {', '.join(d.covariates)} "
                      f"(df = N − 2 − {k}); the scatter plot shows the zero-order relationship."))


def _design_matrix(d, df):
    X = df[d.predictors].copy()
    if d.iv_type == "nominal":
        X = pd.get_dummies(X.astype(str), drop_first=True, dtype=float)
    else:
        X = X.astype(float)
    return X


def _linreg(d, df, res, outdir):
    y = df[d.dv_name].to_numpy(float)
    X = _design_matrix(d, df)
    res.descriptives = _desc({c: df[c] for c in list(d.predictors) + [d.dv_name]} if d.iv_type != "nominal" else {d.dv_name: y})
    Xc = sm.add_constant(X)
    model = sm.OLS(y, Xc).fit()
    bp = het_breuschpagan(model.resid, Xc)
    w, p = _shapiro(model.resid)
    dw = durbin_watson(model.resid)
    vifs = [variance_inflation_factor(Xc.values, i) for i in range(1, Xc.shape[1])] if X.shape[1] > 1 else [1.0]
    res.assumptions += [
        {"key": "a_normality", "detail": f"residuos/residuals: W = {E.fmt_num(w, True, 3)}, {E.fmt_p(p)}", "p": p, "ok": not p < .05},
        {"key": "a_homoscedasticity", "detail": f"LM = {bp[0]:.2f}, {E.fmt_p(bp[1])}", "p": bp[1], "ok": not bp[1] < .05},
        {"key": "a_multicollinearity", "detail": "VIF máx./max = " + f"{max(vifs):.2f}", "p": None, "ok": max(vifs) < 5},
        {"key": "a_independence", "detail": f"DW = {dw:.2f}", "p": None, "ok": 1.5 <= dw <= 2.5},
    ]
    robust = bp[1] < .05
    fit = model.get_robustcov_results("HC3") if robust else model
    if robust:
        res.notes.append(("Heterocedasticidad detectada: errores típicos robustos HC3.", "Heteroscedasticity detected: HC3 robust standard errors."))
    df1, df2 = int(model.df_model), int(model.df_resid)
    res.rows.append(_row("Modelo/Model", "F", f"{df1}, {df2}", model.fvalue, model.f_pvalue, "R²", model.rsquared,
                         E.partial_eta2_ci(model.fvalue, df1, df2), bounded=True))
    Z = (X - X.mean()) / X.std(ddof=1)
    zy = (y - y.mean()) / y.std(ddof=1)
    std = sm.OLS(zy, sm.add_constant(Z)).fit()
    std = std.get_robustcov_results("HC3") if robust else std
    ci_std = np.asarray(std.conf_int())
    coef = []
    names = list(Xc.columns)
    params, bse, tv, pv = map(np.asarray, (fit.params, fit.bse, fit.tvalues, fit.pvalues))
    for i, name in enumerate(names):
        row = {"término/term": name, "b": params[i], "EE/SE": bse[i], "t": tv[i], "p": pv[i]}
        if i > 0:
            row["β"] = np.asarray(std.params)[i]
            res.rows.append(_row(name, "t", f"{df2}", tv[i], pv[i], "β", row["β"], tuple(ci_std[i]), bounded=False))
        coef.append(row)
    res.extra_tables["coefficients"] = pd.DataFrame(coef)
    res.extra_tables["model"] = pd.DataFrame([{"R²": model.rsquared, "R²_ajust/adj": model.rsquared_adj, "F": model.fvalue,
                                               "gl1/df1": df1, "gl2/df2": df2, "p": model.f_pvalue}])
    if X.shape[1] >= 1 and d.iv_type != "nominal":
        res.figures.append(_plot_scatter(X.iloc[:, 0].to_numpy(), y, X.columns[0], d.dv_name, outdir))


def _auc_label(auc):
    """Qualitative label for AUC (Hosmer, Lemeshow & Sturdivant, 2013, p. 177)."""
    if auc >= .9:
        return "excepcional", "outstanding"
    if auc >= .8:
        return "excelente", "excellent"
    if auc >= .7:
        return "aceptable", "acceptable"
    if auc > .5:
        return "pobre", "poor"
    return "nula (no mejor que el azar)", "none (no better than chance)"


def _logreg(d, df, res, outdir):
    raw = df[d.dv_name].astype(str).str.strip()
    lv = sorted(raw.unique())
    if len(lv) != 2:
        raise DataError("La VD debe tener exactamente 2 valores / DV must have exactly 2 values")
    event = "1" if "1" in lv else ("1.0" if "1.0" in lv else lv[1])
    y = (raw == event).astype(int).to_numpy()
    X = _design_matrix(d, df)
    res.descriptives = pd.DataFrame({"VD/DV": [d.dv_name], "n": [len(y)], "eventos/events": [int(y.sum())], "p(evento/event)": [y.mean()]})
    Xc = sm.add_constant(X)
    model = sm.Logit(y, Xc).fit(disp=0)
    k = X.shape[1]
    epv = min(y.sum(), len(y) - y.sum()) / k
    vifs = [variance_inflation_factor(Xc.values, i) for i in range(1, Xc.shape[1])] if k > 1 else [1.0]
    res.assumptions += [{"key": "a_epv", "detail": f"EPV = {epv:.1f}", "p": None, "ok": epv >= 10},
                        {"key": "a_multicollinearity", "detail": "VIF máx./max = " + f"{max(vifs):.2f}", "p": None, "ok": max(vifs) < 5}]
    n = len(y)
    r2_cs = 1 - np.exp(2 * (model.llnull - model.llf) / n)
    r2_n = r2_cs / (1 - np.exp(2 * model.llnull / n))
    res.rows.append(_row("Modelo/Model", "χ²", f"{k}", model.llr, model.llr_pvalue, "R²_N", r2_n, None, bounded=True))
    ci = np.asarray(model.conf_int())
    coef = []
    for i, name in enumerate(Xc.columns):
        b, se, z, p = np.asarray(model.params)[i], np.asarray(model.bse)[i], np.asarray(model.tvalues)[i], np.asarray(model.pvalues)[i]
        coef.append({"término/term": name, "B": b, "EE/SE": se, "z": z, "p": p, "OR": np.exp(b),
                     "OR_IC95_inf": np.exp(ci[i, 0]), "OR_IC95_sup": np.exp(ci[i, 1])})
        if i > 0:
            res.rows.append(_row(name, "z", None, z, p, "OR", np.exp(b), (np.exp(ci[i, 0]), np.exp(ci[i, 1]))))
    res.extra_tables["coefficients"] = pd.DataFrame(coef)
    prob = np.asarray(model.predict(Xc))
    acc = ((prob >= .5).astype(int) == y).mean()
    auc, (auc_lo, auc_hi) = E.auc_delong(y, prob)
    res.extra_tables["model"] = pd.DataFrame([{"χ²(LR)": model.llr, "gl/df": k, "p": model.llr_pvalue, "R²_McFadden": model.prsquared,
                                               "R²_Nagelkerke": r2_n, "% correcto/correct": acc * 100,
                                               "AUC": auc, "AUC_IC95_inf": auc_lo, "AUC_IC95_sup": auc_hi}])
    if np.isfinite(auc):
        lab_es, lab_en = _auc_label(auc)
        a, lo, hi = (E.fmt_num(v, True) for v in (auc, auc_lo, auc_hi))
        res.notes.append((f"Capacidad discriminativa del modelo: área bajo la curva ROC, AUC = {a}, IC 95% [{lo}, {hi}] "
                          f"(DeLong et al., 1988); discriminación {lab_es} (Hosmer et al., 2013). "
                          f"Una AUC de .50 equivale a clasificar al azar.",
                          f"Model discrimination: area under the ROC curve, AUC = {a}, 95% CI [{lo}, {hi}] "
                          f"(DeLong et al., 1988); {lab_en} discrimination (Hosmer et al., 2013). "
                          f"An AUC of .50 means chance-level classification."))
    if d.iv_type != "nominal":
        fig, ax = plt.subplots(figsize=(5, 4))
        x0 = X.iloc[:, 0].to_numpy()
        ax.scatter(x0, y + np.random.default_rng(2).uniform(-.04, .04, n), s=12, alpha=.5)
        o = np.argsort(x0)
        ax.plot(x0[o], np.asarray(model.predict(Xc))[o], ".", color=ACCENT, ms=3)
        ax.set_xlabel(X.columns[0])
        ax.set_ylabel(f"P({d.dv_name} = 1)")
        res.figures.append(_save(fig, outdir, "fig_logistica.png"))


# ------------------------------------------------------------------ ordinal (proportional-odds) regression
def _ordinal_codes(raw: pd.Series, levels):
    """Map an ordinal DV to codes 0..J-1 following `levels` (lowest to highest); numeric values match numerically."""
    raw = raw.astype(str).str.strip()
    levels = [str(x).strip() for x in levels]
    lut = {lv: i for i, lv in enumerate(levels)}
    codes = raw.map(lut)
    if codes.isna().any():
        num_lv, num_raw = pd.to_numeric(pd.Series(levels), errors="coerce"), pd.to_numeric(raw, errors="coerce")
        if num_lv.notna().all() and num_raw.notna().all():
            codes = num_raw.map({float(v): i for i, v in enumerate(num_lv)})
    if codes.isna().any():
        bad = sorted(set(raw[codes.isna()]))[:10]
        raise DataError(f"Valores de la VD no incluidos en sus categorías {levels} / DV values not in its categories: {bad}")
    return codes.to_numpy(int)


def _fit_ordinal(y, X):
    """Proportional-odds (cumulative logit) model, parameterised as R MASS::polr / Stata ologit:
    logit P(Y <= j) = τ_j − xβ. Newton-Raphson with a BFGS fallback."""
    mod = OrderedModel(y, X, distr="logit")
    fit = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for method, kw in (("newton", {"maxiter": 200}), ("bfgs", {"maxiter": 5000, "gtol": 1e-8})):
            try:
                f = mod.fit(method=method, disp=0, **kw)
            except (np.linalg.LinAlgError, ValueError):
                continue
            if np.all(np.isfinite(np.asarray(f.bse))) and (fit is None or f.llf > fit.llf + 1e-9):
                fit = f
            if f.mle_retvals.get("converged", False) and np.all(np.isfinite(np.asarray(f.bse))):
                break
    if fit is None:
        raise DataError("El modelo ordinal no convergió (¿separación o categorías vacías?) / the ordinal model did not converge")
    return fit


def brant_test(y, X):
    """Brant (1990) Wald test of the proportional-odds (parallel lines) assumption.

    Fits the J − 1 binary logits of Y > j and tests that their slopes are equal, overall (gl = K(J − 2)) and for each
    predictor (gl = J − 2), as Stata `brant` (Long & Freese) and R `brant::brant`. Returns (overall, per_variable, betas)
    with overall/per_variable entries (χ², df, p)."""
    y = np.asarray(y, int)
    Xc = np.column_stack([np.ones(len(y)), np.asarray(X, float)])
    K = Xc.shape[1] - 1
    M = int(y.max())                       # number of binary splits (J − 1)
    betas, pis = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for j in range(M):
            f = sm.Logit((y > j).astype(int), Xc).fit(disp=0, maxiter=200)
            betas.append(np.asarray(f.params))
            pis.append(np.asarray(f.predict(Xc)))
    inv = [np.linalg.inv(Xc.T @ (Xc * (p * (1 - p))[:, None])) for p in pis]
    V = np.zeros((M * K, M * K))
    for a in range(M):
        for b in range(a, M):
            w = pis[b] - pis[a] * pis[b]   # Cov of indicators Y > a and Y > b (b ≥ a)
            v = (inv[a] @ (Xc.T @ (Xc * w[:, None])) @ inv[b])[1:, 1:]
            V[a * K:(a + 1) * K, b * K:(b + 1) * K] = v
            V[b * K:(b + 1) * K, a * K:(a + 1) * K] = v.T
    bstar = np.concatenate([b[1:] for b in betas])
    D = np.zeros(((M - 1) * K, M * K))
    for r in range(M - 1):
        D[r * K:(r + 1) * K, :K] = np.eye(K)
        D[r * K:(r + 1) * K, (r + 1) * K:(r + 2) * K] = -np.eye(K)

    def wald(Dm):
        db = Dm @ bstar
        chi = float(db @ np.linalg.pinv(Dm @ V @ Dm.T) @ db)
        df = Dm.shape[0]
        return chi, df, float(stats.chi2.sf(chi, df))

    overall = wald(D)
    per = [wald(D[[r * K + k for r in range(M - 1)]]) for k in range(K)]
    return overall, per, betas


def _plot_ordinal(x, X, params, thresholds, k_col, levels, xlabel, outdir, name="fig_ordinal.png"):
    """Predicted probability of each DV category along the first predictor (others at their mean)."""
    xs = np.linspace(np.min(x), np.max(x), 100)
    base = np.asarray(X.mean(), float)
    eta = np.array([np.dot(np.where(np.arange(len(base)) == k_col, v, base), params) for v in xs])
    cum = 1 / (1 + np.exp(-(np.asarray(thresholds)[None, :] - eta[:, None])))
    cum = np.column_stack([np.zeros(len(xs)), cum, np.ones(len(xs))])
    probs = np.diff(cum, axis=1)
    fig, ax = plt.subplots(figsize=(6, 4))
    colors = plt.get_cmap("viridis")(np.linspace(.1, .85, len(levels)))
    ax.stackplot(xs, probs.T, labels=[str(lv) for lv in levels], colors=colors, alpha=.85)
    ax.set_xlim(xs[0], xs[-1])
    ax.set_ylim(0, 1)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("P(categoría / category)")
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1, .5), title="VD/DV")
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, outdir, name)


def _ordreg(d, df, res, outdir):
    levels = list(d.dv_levels)
    y_all = _ordinal_codes(df[d.dv_name], levels)
    present = sorted(set(y_all))
    if len(present) < 3:
        raise DataError("La VD ordinal necesita al menos 3 categorías observadas; con 2, usa la regresión logística binaria "
                        "(VD nominal) / the ordinal DV needs at least 3 observed categories; with 2, use binary logistic regression")
    used = [levels[i] for i in present]
    remap = {c: i for i, c in enumerate(present)}
    y = np.array([remap[c] for c in y_all])
    X = _design_matrix(d, df)
    if X.shape[1] == 0 or (X.std(ddof=0) == 0).any():
        raise DataError("Algún predictor no varía / some predictor has no variance")
    counts = np.bincount(y, minlength=len(used))
    res.descriptives = pd.DataFrame({"categoría/category": used, "n": counts, "%": 100 * counts / len(y),
                                     "% acumulado/cumulative": 100 * np.cumsum(counts) / len(y)})
    if len(used) < len(levels):
        miss = [lv for lv in levels if lv not in used]
        res.notes.append((f"Categorías de la VD sin casos (se omiten del modelo): {', '.join(miss)}.",
                          f"DV categories with no cases (omitted from the model): {', '.join(miss)}."))
    fit = _fit_ordinal(y, X)
    k, n, J = X.shape[1], len(y), len(used)
    params = np.asarray(fit.params)
    beta, bse = params[:k], np.asarray(fit.bse)[:k]
    thr = np.asarray(fit.model.transform_threshold_params(fit.params))[1:-1]
    # SE of thresholds by the delta method (statsmodels uses τ_1 and log-increments)
    Jac = np.zeros((J - 1, J - 1))
    Jac[:, 0] = 1
    for j in range(1, J - 1):
        Jac[j:, j] = np.exp(params[k + j])
    cov = np.asarray(fit.cov_params())[k:, k:]
    thr_se = np.sqrt(np.diag(Jac @ cov @ Jac.T))
    ll0 = float(np.sum(counts * np.log(counts / n)))
    llr = 2 * (fit.llf - ll0)
    llr_p = float(stats.chi2.sf(llr, k))
    r2_mf = 1 - fit.llf / ll0
    r2_cs = 1 - np.exp(2 * (ll0 - fit.llf) / n)
    r2_n = r2_cs / (1 - np.exp(2 * ll0 / n))
    # assumptions
    Xc = sm.add_constant(X)
    vifs = [variance_inflation_factor(Xc.values, i) for i in range(1, Xc.shape[1])] if k > 1 else [1.0]
    res.assumptions.append({"key": "a_multicollinearity", "detail": "VIF máx./max = " + f"{max(vifs):.2f}", "p": None, "ok": max(vifs) < 5})
    try:
        (chi, bdf, bp), per, _ = brant_test(y, X)
    except np.linalg.LinAlgError:
        chi, bdf, bp, per = np.nan, 0, np.nan, []
    res.assumptions.append({"key": "a_proportional_odds", "detail": f"Brant: χ²({bdf}) = {chi:.2f}, {E.fmt_p(bp)}", "p": bp,
                            "ok": not bp < .05})
    if per:
        res.extra_tables["brant"] = pd.DataFrame([{"término/term": "Global/Omnibus", "χ²": chi, "gl/df": bdf, "p": bp}] +
                                                 [{"término/term": c, "χ²": v[0], "gl/df": v[1], "p": v[2]} for c, v in zip(X.columns, per)])
    if bp < .05:
        bad = [c for c, v in zip(X.columns, per) if v[2] < .05]
        who = f" (predictor(es): {', '.join(bad)})" if bad else ""
        res.notes.append((f"La prueba de Brant indica que no se cumple el supuesto de odds proporcionales{who}: el efecto podría "
                          "diferir según el punto de corte de la VD. Interpreta las OR como un resumen promedio y considera un modelo "
                          "de odds proporcionales parciales o una regresión logística multinomial.",
                          f"The Brant test indicates that the proportional-odds assumption is not met{who}: the effect may differ "
                          "across cut-points of the DV. Interpret the ORs as an average summary and consider a partial "
                          "proportional-odds model or multinomial logistic regression."))
    small = [used[i] for i in range(J) if counts[i] < 5]
    if small:
        res.notes.append((f"Categorías con menos de 5 casos ({', '.join(small)}): las estimaciones pueden ser inestables; "
                          "valora agrupar categorías adyacentes.",
                          f"Categories with fewer than 5 cases ({', '.join(small)}): estimates may be unstable; "
                          "consider merging adjacent categories."))
    # results
    res.rows.append(_row("Modelo/Model", "χ²", f"{k}", llr, llr_p, "R²_N", r2_n, None, bounded=True))
    z = stats.norm.ppf(.975)
    coef = []
    for i, name in enumerate(X.columns):
        b, se = beta[i], bse[i]
        zval = b / se
        p = 2 * stats.norm.sf(abs(zval))
        lo, hi = b - z * se, b + z * se
        coef.append({"término/term": name, "B": b, "EE/SE": se, "z": zval, "p": p, "OR": np.exp(b),
                     "OR_IC95_inf": np.exp(lo), "OR_IC95_sup": np.exp(hi)})
        res.rows.append(_row(name, "z", None, zval, p, "OR", np.exp(b), (np.exp(lo), np.exp(hi))))
    res.extra_tables["coefficients"] = pd.DataFrame(coef)
    res.extra_tables["thresholds"] = pd.DataFrame([{"umbral/threshold": f"{used[j]} | {used[j + 1]}", "τ": thr[j], "EE/SE": thr_se[j]}
                                                   for j in range(J - 1)])
    res.extra_tables["model"] = pd.DataFrame([{"χ²(LR)": llr, "gl/df": k, "p": llr_p, "-2LL": -2 * fit.llf,
                                               "R²_McFadden": r2_mf, "R²_Nagelkerke": r2_n}])
    res.notes.append(("Modelo de odds proporcionales (logit acumulado), logit P(Y ≤ j) = τ_j − xβ: una OR > 1 indica mayor probabilidad "
                      f"de puntuar en categorías más altas de {d.dv_name} por cada unidad del predictor (manteniendo constantes los demás), "
                      "y la misma OR se aplica a todos los puntos de corte de la VD.",
                      "Proportional-odds (cumulative logit) model, logit P(Y ≤ j) = τ_j − xβ: an OR > 1 indicates a higher probability "
                      f"of scoring in higher categories of {d.dv_name} per unit of the predictor (holding the others constant), "
                      "and the same OR applies to every cut-point of the DV."))
    if d.iv_type != "nominal":
        res.figures.append(_plot_ordinal(X.iloc[:, 0].to_numpy(float), X, beta, thr, 0, used, X.columns[0], outdir))

# ------------------------------------------------------------------ simple mediation (X → M → Y)
N_BOOT_MED = 5000


def _dichotomous(df, col, levels, what="mediación", what_en="mediation"):
    """0/1 coding of a dichotomous nominal column. Returns (vector, label, (level0, level1))."""
    levels = [str(x) for x in (levels or sorted(df[col].astype(str).unique()))]
    present = sorted(set(df[col].astype(str)))
    if len(present) != 2:
        raise DataError(f"Para {what} con una variable nominal ({col}) se necesitan exactamente 2 categorías (dicotómica) / "
                        f"{what_en} with a nominal variable ({col}) needs exactly 2 categories (dichotomous)")
    if len(levels) >= 2 and set(levels[:2]) == set(present):
        zero, one = levels[0], levels[1]
    else:
        zero, one = present
    x = (df[col].astype(str) == one).to_numpy(float)
    return x, f"{col}({one})", (zero, one)


def _mediation_x(d, df):
    """Return the numeric X vector (continuous or 0/1 for a dichotomous nominal IV)."""
    if d.iv_type != "nominal":
        return df[d.iv_name].to_numpy(float), d.iv_name
    x, lab, _ = _dichotomous(df, d.iv_name, d.levels)
    return x, lab


def _ols_path(y, *predictors):
    X = sm.add_constant(np.column_stack([np.asarray(p, float) for p in predictors]))
    return sm.OLS(np.asarray(y, float), X).fit()


def bootstrap_indirect(x, m, y, n_boot=N_BOOT_MED, seed=0):
    """Percentile bootstrap CI for the OLS indirect effect a×b (X→M→Y).

    Returns (ab_point, lo, hi, ab_samples). Matches PROCESS model 4 / lavaan observed-variable mediation
    with percentile (not bias-corrected) bootstrap.
    """
    x, m, y = map(lambda v: np.asarray(v, float), (x, m, y))
    n = len(x)
    a = _ols_path(m, x).params[1]
    b = _ols_path(y, x, m).params[2]
    ab0 = float(a * b)
    rng = np.random.default_rng(seed)
    samples = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        ai = _ols_path(m[idx], x[idx]).params[1]
        bi = _ols_path(y[idx], x[idx], m[idx]).params[2]
        samples[i] = ai * bi
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return ab0, float(lo), float(hi), samples


def _mediation(d, df, res, outdir):
    x, x_lab = _mediation_x(d, df)
    m = df[d.mediator].to_numpy(float)
    y = df[d.dv_name].to_numpy(float)
    if d.dv_type != "continuous":
        raise DataError("La mediación lineal requiere VD cuantitativa / linear mediation requires a continuous DV")
    if np.ptp(x) == 0 or np.ptp(m) == 0 or np.ptp(y) == 0:
        raise DataError("X, M o Y no varían / X, M or Y has no variance")
    res.descriptives = _desc({x_lab: x, d.mediator: m, d.dv_name: y})
    # assumptions on residuals of the outcome model Y ~ X + M
    fit_ymx = _ols_path(y, x, m)
    w, p = _shapiro(fit_ymx.resid)
    bp = het_breuschpagan(fit_ymx.resid, sm.add_constant(np.column_stack([x, m])))
    res.assumptions += [
        {"key": "a_linearity", "detail": "inspección / visual (X, M, Y)", "p": None, "ok": True},
        {"key": "a_normality", "detail": f"residuos Y~X+M: W = {E.fmt_num(w, True, 3)}, {E.fmt_p(p)}", "p": p, "ok": not p < .05},
        {"key": "a_homoscedasticity", "detail": f"LM = {bp[0]:.2f}, {E.fmt_p(bp[1])}", "p": bp[1], "ok": not bp[1] < .05},
    ]
    fa = _ols_path(m, x)
    fc = _ols_path(y, x)
    fymx = fit_ymx
    a, a_se, a_t, a_p = map(float, (fa.params[1], fa.bse[1], fa.tvalues[1], fa.pvalues[1]))
    c, c_se, c_t, c_p = map(float, (fc.params[1], fc.bse[1], fc.tvalues[1], fc.pvalues[1]))
    cp, cp_se, cp_t, cp_p = map(float, (fymx.params[1], fymx.bse[1], fymx.tvalues[1], fymx.pvalues[1]))
    b, b_se, b_t, b_p = map(float, (fymx.params[2], fymx.bse[2], fymx.tvalues[2], fymx.pvalues[2]))
    ab, lo, hi, _ = bootstrap_indirect(x, m, y, n_boot=N_BOOT_MED, seed=0)
    # standardized paths (for reporting magnitude of a×b on an r-like metric when X continuous)
    sx, sm_, sy = np.std(x, ddof=1), np.std(m, ddof=1), np.std(y, ddof=1)
    a_std = a * sx / sm_ if sm_ else np.nan
    b_std = b * sm_ / sy if sy else np.nan
    ab_std = a_std * b_std if np.isfinite(a_std) and np.isfinite(b_std) else np.nan
    df_a, df_c, df_b = int(fa.df_resid), int(fc.df_resid), int(fymx.df_resid)
    res.rows += [
        _row(f"a ({x_lab} → {d.mediator})", "t", f"{df_a}", a_t, a_p, "a", a, (a - 1.96 * a_se, a + 1.96 * a_se)),
        _row(f"b ({d.mediator} → {d.dv_name} | {x_lab})", "t", f"{df_b}", b_t, b_p, "b", b, (b - 1.96 * b_se, b + 1.96 * b_se)),
        _row(f"c (total {x_lab} → {d.dv_name})", "t", f"{df_c}", c_t, c_p, "c", c, (c - 1.96 * c_se, c + 1.96 * c_se)),
        _row(f"c′ (directo/direct {x_lab} → {d.dv_name} | {d.mediator})", "t", f"{df_b}", cp_t, cp_p, "c′", cp,
             (cp - 1.96 * cp_se, cp + 1.96 * cp_se)),
        _row("a × b (indirecto/indirect)", "a×b", None, ab, None, "a×b", ab, (lo, hi)),
    ]
    res.extra_tables["paths"] = pd.DataFrame([
        {"senda/path": "a", "desde/from": x_lab, "hacia/to": d.mediator, "coef": a, "EE/SE": a_se, "t": a_t, "p": a_p, "β": a_std},
        {"senda/path": "b", "desde/from": d.mediator, "hacia/to": d.dv_name, "coef": b, "EE/SE": b_se, "t": b_t, "p": b_p, "β": b_std},
        {"senda/path": "c", "desde/from": x_lab, "hacia/to": d.dv_name, "coef": c, "EE/SE": c_se, "t": c_t, "p": c_p, "β": c * sx / sy if sy else np.nan},
        {"senda/path": "c′", "desde/from": x_lab, "hacia/to": d.dv_name, "coef": cp, "EE/SE": cp_se, "t": cp_t, "p": cp_p, "β": cp * sx / sy if sy else np.nan},
        {"senda/path": "a×b", "desde/from": x_lab, "hacia/to": d.dv_name, "coef": ab, "EE/SE": np.nan, "t": np.nan, "p": np.nan, "β": ab_std},
    ])
    res.extra_tables["indirect"] = pd.DataFrame([{
        "a×b": ab, "IC95_inf/CI95_low": lo, "IC95_sup/CI95_high": hi, "remuestreos/resamples": N_BOOT_MED,
        "método/method": "bootstrap percentil / percentile bootstrap",
    }])
    excludes0 = (lo > 0) or (hi < 0)
    a_s, b_s, ab_s, lo_s, hi_s = (E.fmt_num(v, False) for v in (a, b, ab, lo, hi))
    if excludes0:
        concl_es = (f"El IC 95% bootstrap percentil [{lo_s}, {hi_s}] no incluye el 0, lo que respalda un efecto indirecto "
                    f"de {x_lab} sobre {d.dv_name} a través de {d.mediator}.")
        concl_en = (f"The percentile bootstrap 95% CI [{lo_s}, {hi_s}] does not include 0, which supports an indirect effect "
                    f"of {x_lab} on {d.dv_name} through {d.mediator}.")
    else:
        concl_es = (f"El IC 95% bootstrap percentil [{lo_s}, {hi_s}] incluye el 0, por lo que no se respalda un efecto "
                    f"indirecto de {x_lab} sobre {d.dv_name} a través de {d.mediator}.")
        concl_en = (f"The percentile bootstrap 95% CI [{lo_s}, {hi_s}] includes 0, so an indirect effect of {x_lab} on "
                    f"{d.dv_name} through {d.mediator} is not supported.")
    res.notes.append((
        f"Mediación simple (modelo 4 de Hayes): a = {a_s} ({x_lab} → {d.mediator}), b = {b_s} ({d.mediator} → {d.dv_name} | {x_lab}), "
        f"efecto indirecto a×b = {ab_s}. {concl_es} "
        f"Las sendas se estiman por MCO; el IC del efecto indirecto usa {N_BOOT_MED} remuestreos bootstrap percentil (semilla 0).",
        f"Simple mediation (Hayes model 4): a = {a_s} ({x_lab} → {d.mediator}), b = {b_s} ({d.mediator} → {d.dv_name} | {x_lab}), "
        f"indirect effect a×b = {ab_s}. {concl_en} "
        f"Paths are OLS estimates; the indirect-effect CI uses {N_BOOT_MED} percentile bootstrap resamples (seed 0).",
    ))
    # path-coefficient figure
    fig, ax = plt.subplots(figsize=(6, 3.2))
    labels = ["a", "b", "c′", "a×b"]
    vals = [a, b, cp, ab]
    colors = [PALETTE[0], PALETTE[1], PALETTE[2], ACCENT]
    ax.barh(labels[::-1], vals[::-1], color=colors[::-1], height=0.6)
    ax.axvline(0, color="#94A3B8", lw=1)
    ax.set_xlabel("Coeficiente / coefficient")
    ax.set_title(f"{x_lab} → {d.mediator} → {d.dv_name}")
    ax.spines[["top", "right"]].set_visible(False)
    # shade bootstrap CI for ab
    y_ab = list(labels[::-1]).index("a×b")
    ax.plot([lo, hi], [y_ab, y_ab], color="#1E293B", lw=2, solid_capstyle="round")
    ax.plot([lo, hi], [y_ab, y_ab], "|", color="#1E293B", ms=10)
    res.figures.append(_save(fig, outdir, "fig_mediacion.png"))

# ------------------------------------------------------------------ moderation (X × W → Y, Hayes model 1)
def simple_slopes(fit, w_values, ix=1, iw=2, ixw=3):
    """Conditional effect of X at given (model-metric) values of W: θ = b1 + b3·w.

    SE = sqrt(V11 + 2w·V13 + w²·V33) from the coefficient covariance matrix of `fit` (OLS or HC3);
    t with the model's residual df (Aiken & West, 1991; Hayes, 2022). Returns a list of dicts.
    """
    b = np.asarray(fit.params, float)
    V = np.asarray(fit.cov_params(), float)
    df_r = float(fit.df_resid)
    tcrit = stats.t.ppf(.975, df_r)
    out = []
    for w in w_values:
        theta = b[ix] + b[ixw] * w
        se = float(np.sqrt(V[ix, ix] + 2 * w * V[ix, ixw] + w ** 2 * V[ixw, ixw]))
        tv = theta / se
        p = 2 * stats.t.sf(abs(tv), df_r)
        out.append({"w": float(w), "theta": float(theta), "se": se, "t": float(tv), "p": float(p),
                    "ci": (float(theta - tcrit * se), float(theta + tcrit * se))})
    return out


def _moderation_var(d, df, col, vtype, levels):
    """Numeric vector, label, dichotomous level names (or None) and mean used for centring."""
    if vtype == "nominal":
        v, lab, lv = _dichotomous(df, col, levels, "moderación", "moderation")
        return v, lab, lv, 0.0
    v = df[col].to_numpy(float)
    return v, col, None, (float(v.mean()) if d.center else 0.0)


def _moderation(d, df, res, outdir):
    if d.dv_type != "continuous":
        raise DataError("La moderación lineal requiere VD cuantitativa / linear moderation requires a continuous DV")
    x, x_lab, x_lv, mx = _moderation_var(d, df, d.iv_name, d.iv_type, d.levels)
    w, w_lab, w_lv, mw = _moderation_var(d, df, d.moderator, d.moderator_type, d.moderator_levels)
    y = df[d.dv_name].to_numpy(float)
    if np.ptp(x) == 0 or np.ptp(w) == 0 or np.ptp(y) == 0:
        raise DataError("X, W o Y no varían / X, W or Y has no variance")
    n = len(y)
    if n < 8:
        raise DataError("Muy pocos casos para estimar la interacción (< 8) / too few cases to estimate the interaction (< 8)")
    xc, wc = x - mx, w - mw
    xw = xc * wc
    int_lab = f"{x_lab} × {w_lab}"
    res.descriptives = _desc({x_lab: x, w_lab: w, d.dv_name: y})
    X_full = pd.DataFrame({"const": 1.0, x_lab: xc, w_lab: wc, int_lab: xw})
    full = sm.OLS(y, X_full).fit()
    reduced = sm.OLS(y, X_full.iloc[:, :3]).fit()
    bp = het_breuschpagan(full.resid, X_full)
    sw, sp = _shapiro(full.resid)
    vifs = [variance_inflation_factor(X_full.values, i) for i in range(1, 4)]
    res.assumptions += [
        {"key": "a_linearity", "detail": "inspección / visual (gráfico de la interacción / interaction plot)", "p": None, "ok": True},
        {"key": "a_normality", "detail": f"residuos/residuals: W = {E.fmt_num(sw, True, 3)}, {E.fmt_p(sp)}", "p": sp, "ok": not sp < .05},
        {"key": "a_homoscedasticity", "detail": f"LM = {bp[0]:.2f}, {E.fmt_p(bp[1])}", "p": bp[1], "ok": not bp[1] < .05},
        {"key": "a_multicollinearity", "detail": "VIF máx./max = " + f"{max(vifs):.2f}", "p": None, "ok": max(vifs) < 5},
    ]
    robust = bp[1] < .05
    fit = full.get_robustcov_results("HC3") if robust else full
    if robust:
        res.notes.append(("Heterocedasticidad detectada: errores típicos robustos HC3 para los coeficientes y las pendientes simples "
                          "(el ΔR² y su prueba F usan MCO).",
                          "Heteroscedasticity detected: HC3 robust standard errors for the coefficients and simple slopes "
                          "(ΔR² and its F test use OLS)."))
    df2 = int(full.df_resid)
    params, bse, tv, pv = map(np.asarray, (fit.params, fit.bse, fit.tvalues, fit.pvalues))
    ci = np.asarray(fit.conf_int())
    # R² change for the interaction (nested-model F test, 1 df)
    dr2 = float(full.rsquared - reduced.rsquared)
    f_ch = dr2 / ((1 - full.rsquared) / df2)
    p_ch = float(stats.f.sf(f_ch, 1, df2))
    f2 = dr2 / (1 - full.rsquared)
    # main rows: interaction first (shown in the summary card), then the conditional first-order effects
    res.rows.append(_row(int_lab, "t", f"{df2}", tv[3], pv[3], "f²", f2, None))
    names = list(X_full.columns)
    coef = []
    for i, name in enumerate(names):
        coef.append({"término/term": "(constante/intercept)" if i == 0 else name, "b": params[i], "EE/SE": bse[i], "t": tv[i],
                     "p": pv[i], "IC95_inf/CI95_low": ci[i, 0], "IC95_sup/CI95_high": ci[i, 1]})
    res.extra_tables["coefficients"] = pd.DataFrame(coef)
    res.extra_tables["r2_change"] = pd.DataFrame([{
        "R² (X, W)": reduced.rsquared, "R² (X, W, X × W)": full.rsquared, "ΔR²": dr2, "F": f_ch, "gl1/df1": 1, "gl2/df2": df2,
        "p": p_ch, "f²": f2}])
    res.extra_tables["model"] = pd.DataFrame([{"R²": full.rsquared, "R²_ajust/adj": full.rsquared_adj, "F": full.fvalue,
                                               "gl1/df1": int(full.df_model), "gl2/df2": df2, "p": full.f_pvalue}])
    # simple slopes of X at the mean of W and ±1 SD (continuous W) or at each category (dichotomous W)
    if w_lv is None:
        sdw, m0 = float(np.std(w, ddof=1)), float(w.mean())
        probes = [(m0 + k * sdw - mw, m0 + k * sdw, tag) for k, tag in ((-1, "M − 1 DT/SD"), (0, "M"), (1, "M + 1 DT/SD"))]
    else:
        probes = [(0.0, 0.0, w_lv[0]), (1.0, 1.0, w_lv[1])]
    slopes = simple_slopes(fit, [p[0] for p in probes])
    ss_rows = []
    for (wm, wraw, tag), s_ in zip(probes, slopes):
        wtxt = tag if w_lv is not None else f"{E.fmt_num(wraw)} ({tag})"
        res.rows.append(_row(f"{x_lab} | {d.moderator} = {wtxt}", "t", f"{df2}", s_["t"], s_["p"], "B", s_["theta"], s_["ci"]))
        ss_rows.append({f"{d.moderator} (W)": wtxt, "efecto de X / effect of X": s_["theta"], "EE/SE": s_["se"], "t": s_["t"],
                        "p": s_["p"], "IC95_inf/CI95_low": s_["ci"][0], "IC95_sup/CI95_high": s_["ci"][1]})
    res.extra_tables["simple_slopes"] = pd.DataFrame(ss_rows)
    # plain-language interpretation
    b3 = float(params[3])
    sig_int = pv[3] < d.alpha
    fmt = E.fmt_num
    cen_es = "; predictores cuantitativos centrados en la media" if d.center and (x_lv is None or w_lv is None) else ""
    cen_en = "; continuous predictors mean-centred" if d.center and (x_lv is None or w_lv is None) else ""
    def _slope_txt(lang):
        parts = []
        for (wm, wraw, tag), s_ in zip(probes, slopes):
            wtxt = tag if w_lv is not None else f"{fmt(wraw)} ({tag.replace('DT/SD', 'DT' if lang == 'es' else 'SD')})"
            parts.append(f"{d.moderator} = {wtxt}: B = {fmt(s_['theta'])}, {E.fmt_p(s_['p'])}")
        return "; ".join(parts)
    lo_s, hi_s = slopes[0], slopes[-1]
    if sig_int:
        if w_lv is None:
            conc_es = (f"La variable {d.moderator} moderó la relación entre {x_lab} y {d.dv_name}: el efecto de {x_lab} "
                       f"{'aumentó' if b3 > 0 else 'disminuyó'} a medida que aumentaba {d.moderator} "
                       f"(B = {fmt(lo_s['theta'])} con {d.moderator} bajo, −1 DT, frente a B = {fmt(hi_s['theta'])} con {d.moderator} alto, +1 DT).")
            conc_en = (f"The variable {d.moderator} moderated the relationship between {x_lab} and {d.dv_name}: the effect of {x_lab} "
                       f"{'increased' if b3 > 0 else 'decreased'} as {d.moderator} increased "
                       f"(B = {fmt(lo_s['theta'])} at low {d.moderator}, −1 SD, vs. B = {fmt(hi_s['theta'])} at high {d.moderator}, +1 SD).")
        else:
            conc_es = (f"La variable {d.moderator} moderó la relación entre {x_lab} y {d.dv_name}: el efecto de {x_lab} fue "
                       f"B = {fmt(lo_s['theta'])} en «{w_lv[0]}» y B = {fmt(hi_s['theta'])} en «{w_lv[1]}».")
            conc_en = (f"The variable {d.moderator} moderated the relationship between {x_lab} and {d.dv_name}: the effect of {x_lab} was "
                       f"B = {fmt(lo_s['theta'])} in “{w_lv[0]}” and B = {fmt(hi_s['theta'])} in “{w_lv[1]}”.")
    else:
        conc_es = (f"La interacción no fue estadísticamente significativa, por lo que no se respalda que {d.moderator} modere la relación "
                   f"entre {x_lab} y {d.dv_name}; las pendientes simples se muestran solo como descripción.")
        conc_en = (f"The interaction was not statistically significant, so moderation of the {x_lab}–{d.dv_name} relationship by "
                   f"{d.moderator} is not supported; simple slopes are shown for description only.")
    res.notes.append((
        f"Moderación (modelo 1 de Hayes{cen_es}): la interacción X × W (B = {fmt(b3)}) añadió ΔR² = {fmt(dr2, True, 3)} a la varianza "
        f"explicada, F(1, {df2}) = {fmt(f_ch)}, {E.fmt_p(p_ch)}. {conc_es} Pendientes simples de {x_lab}: {_slope_txt('es')}.",
        f"Moderation (Hayes model 1{cen_en}): the X × W interaction (B = {fmt(b3)}) added ΔR² = {fmt(dr2, True, 3)} to the explained "
        f"variance, F(1, {df2}) = {fmt(f_ch)}, {E.fmt_p(p_ch)}. {conc_en} Simple slopes of {x_lab}: {_slope_txt('en')}.",
    ))
    if x_lv is None and w_lv is None and not d.center:
        res.notes.append(("Sin centrar, los coeficientes de X y W son efectos condicionales cuando la otra variable vale 0, "
                          "lo que puede no tener sentido en tu escala.",
                          "Without centring, the X and W coefficients are conditional effects when the other variable is 0, "
                          "which may be meaningless on your scale."))
    res.figures.append(_plot_moderation(x, y, mx, mw, params, probes, w_lv, x_lv, x_lab, d.moderator, d.dv_name, outdir))


def _plot_moderation(x, y, mx, mw, params, probes, w_lv, x_lv, x_lab, w_name, y_lab, outdir, name="fig_moderacion.png"):
    """Predicted Y across X at each probed value of W (lines), over the raw data."""
    b0, b1, b2, b3 = (float(v) for v in params)
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    colors = [PALETTE[0], ACCENT, PALETTE[1]] if len(probes) == 3 else [PALETTE[0], PALETTE[1]]
    if x_lv is None:
        ax.scatter(x, y, s=14, alpha=.35, color="#64748B", edgecolor="none")
        xs = np.linspace(np.min(x), np.max(x), 50)
    else:
        jit = np.random.default_rng(1).uniform(-.06, .06, len(x))
        ax.scatter(x + jit, y, s=14, alpha=.35, color="#64748B", edgecolor="none")
        xs = np.array([0.0, 1.0])
        ax.set_xticks([0, 1], list(x_lv))
    for (wm, wraw, tag), col in zip(probes, colors):
        yhat = b0 + b1 * (xs - mx) + b2 * wm + b3 * (xs - mx) * wm
        lab = tag if w_lv is not None else f"{E.fmt_num(wraw)} ({tag})"
        ax.plot(xs, yhat, color=col, lw=2.4, marker="o" if x_lv is not None else None, label=f"{w_name} = {lab}")
    ax.set_xlabel(x_lab)
    ax.set_ylabel(y_lab)
    ax.set_title(f"{x_lab} × {w_name} → {y_lab}")
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, outdir, name)


# ------------------------------------------------------------------ reliability (Cronbach's α, McDonald's ω)
N_BOOT_OMEGA = 1000


def cronbach_alpha(X):
    """Raw (covariance-based) Cronbach's α of an n × k item matrix (Cronbach, 1951)."""
    X = np.asarray(X, float)
    k = X.shape[1]
    return float(k / (k - 1) * (1 - X.var(axis=0, ddof=1).sum() / X.sum(axis=1).var(ddof=1)))


def feldt_ci(alpha, n, k, level=0.95):
    """Exact CI for α assuming (1 − α)/(1 − α̂) ~ F(n − 1, (n − 1)(k − 1)) (Feldt, Woodruff & Salih, 1987)."""
    df1, df2 = n - 1, (n - 1) * (k - 1)
    q = (1 - level) / 2
    return (float(1 - (1 - alpha) * stats.f.ppf(1 - q, df1, df2)), float(1 - (1 - alpha) * stats.f.ppf(q, df1, df2)))


def feldt_test(alpha, n, k, alpha0):
    """Feldt (1965) F test of H₀: α = alpha0. F = (1 − alpha0) / (1 − α̂); two-sided p."""
    df1, df2 = n - 1, (n - 1) * (k - 1)
    f = (1 - alpha0) / (1 - alpha) if alpha < 1 else np.inf
    p = 2 * min(stats.f.sf(f, df1, df2), stats.f.cdf(f, df1, df2))
    return float(f), df1, df2, float(min(p, 1.0))


def one_factor_ml(X):
    """Standardized loadings and uniquenesses of a one-factor model fitted by maximum likelihood (correlation metric)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fa = Factor(np.asarray(X, float), n_factor=1, method="ml").fit()
    lam = np.real(np.asarray(fa.loadings, dtype=complex)).ravel()
    psi = np.real(np.asarray(fa.uniqueness, dtype=complex)).ravel()
    if lam.sum() < 0:
        lam = -lam
    return lam, psi


def mcdonald_omega(X, lam=None, psi=None):
    """McDonald's (1999) ω total from a one-factor ML model on the item covariances:
    ω = (Σλᵢ)² / [(Σλᵢ)² + Σψᵢ] with unstandardized loadings λᵢ·sᵢ and uniquenesses ψᵢ·sᵢ²."""
    X = np.asarray(X, float)
    if lam is None:
        lam, psi = one_factor_ml(X)
    sd = X.std(axis=0, ddof=1)
    num = float((lam * sd).sum()) ** 2
    return num / (num + float((psi * sd ** 2).sum()))


def one_factor_fit(X, lam, psi):
    """Bartlett-corrected likelihood-ratio χ² of the one-factor model (as R `factanal`), df and RMSEA."""
    X = np.asarray(X, float)
    n, p = X.shape
    dfm = ((p - 1) ** 2 - (p + 1)) / 2
    if dfm <= 0:
        return None
    R = np.corrcoef(X, rowvar=False)
    S = np.outer(lam, lam) + np.diag(psi)
    fml = np.linalg.slogdet(S)[1] - np.linalg.slogdet(R)[1] + np.trace(R @ np.linalg.inv(S)) - p
    chi2 = max(float((n - 1 - (2 * p + 5) / 6 - 2 / 3) * fml), 0.0)
    pval = float(stats.chi2.sf(chi2, dfm))
    rmsea = float(np.sqrt(max(chi2 - dfm, 0) / (dfm * (n - 1))))
    return chi2, int(dfm), pval, rmsea


def bootstrap_omega(X, n_boot=N_BOOT_OMEGA, seed=0):
    """Percentile bootstrap 95% CI of ω (resamples with a constant item are skipped)."""
    X = np.asarray(X, float)
    n = len(X)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        Xb = X[rng.integers(0, n, n)]
        if np.any(np.ptp(Xb, axis=0) == 0):
            continue
        try:
            w = mcdonald_omega(Xb)
        except (np.linalg.LinAlgError, ValueError):
            continue
        if np.isfinite(w):
            vals.append(w)
    if len(vals) < n_boot / 2:
        return np.nan, np.nan
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def reliability_label(v):
    """Orientative label for a reliability coefficient (George & Mallery, 2003)."""
    if v is None or not np.isfinite(v):
        return None
    for thr, key in ((.9, "rel_excellent"), (.8, "rel_good"), (.7, "rel_acceptable"), (.6, "rel_questionable"), (.5, "rel_poor")):
        if v >= thr:
            return key
    return "rel_unacceptable"


def _reliability(d, df, res, outdir):
    from .i18n import t as _t
    items, scale = list(d.items), d.dv_name
    X = df[items].to_numpy(float)
    n, k = X.shape
    if n < max(10, k + 2):
        raise DataError(f"Muy pocos casos para estimar la fiabilidad (N = {n}; mínimo {max(10, k + 2)}) / "
                        f"too few cases to estimate reliability (N = {n}; minimum {max(10, k + 2)})")
    lo_s, hi_s = d.scale_min, d.scale_max
    for it in d.reverse_items:
        j = items.index(it)
        if X[:, j].min() < lo_s or X[:, j].max() > hi_s:
            raise DataError(f"El ítem inverso {it} tiene valores fuera de la escala {lo_s:g}–{hi_s:g}: revisa el mínimo y el máximo / "
                            f"reverse-keyed item {it} has values outside the {lo_s:g}–{hi_s:g} range: check the minimum and maximum")
        X[:, j] = lo_s + hi_s - X[:, j]
    const = [it for it, v in zip(items, np.ptp(X, axis=0)) if v == 0]
    if const:
        raise DataError(f"Ítems sin variabilidad / items with no variance: {const}")
    total = X.sum(axis=1)
    res.descriptives = _desc({f"{scale} (total)": total})
    alpha = cronbach_alpha(X)
    a_lo, a_hi = feldt_ci(alpha, n, k)
    f_stat, df1, df2, p_f = feldt_test(alpha, n, k, d.alpha_null)
    R = np.corrcoef(X, rowvar=False)
    r_bar = float(R[np.triu_indices(k, 1)].mean())
    alpha_std = k * r_bar / (1 + (k - 1) * r_bar)
    lam, psi = one_factor_ml(X)
    omega = mcdonald_omega(X, lam, psi)
    o_lo, o_hi = bootstrap_omega(X)
    fit = one_factor_fit(X, lam, psi)
    if fit is None:
        res.assumptions.append({"key": "a_unidimensionality", "p": None, "ok": True,
                                "detail": "k = 3: modelo saturado (gl = 0), no evaluable / saturated model (df = 0), not testable"})
    else:
        chi2, dfm, p_fit, rmsea = fit
        res.assumptions.append({"key": "a_unidimensionality", "p": p_fit, "ok": rmsea <= .08,
                                "detail": f"χ²({dfm}) = {chi2:.2f}, {E.fmt_p(p_fit)}, RMSEA = {E.fmt_num(rmsea, True, 3)}"})
    rows = []
    for j, it in enumerate(items):
        rest = total - X[:, j]
        rows.append({"ítem/item": it, "inverso/reversed": "sí/yes" if it in d.reverse_items else "no",
                     "M": X[:, j].mean(), "DT/SD": X[:, j].std(ddof=1),
                     "r ítem-resto/item-rest": float(np.corrcoef(X[:, j], rest)[0, 1]),
                     "α si se elimina/if deleted": cronbach_alpha(np.delete(X, j, axis=1)),
                     "λ (carga/loading)": float(lam[j])})
    items_tab = pd.DataFrame(rows)
    res.extra_tables["reliability"] = pd.DataFrame([{
        "k": k, "N": n, "α": alpha, "α IC95_inf/CI95_low": a_lo, "α IC95_sup/CI95_high": a_hi, "α estandarizado/standardized": alpha_std,
        "r media entre ítems/mean inter-item r": r_bar, "ω": omega, "ω IC95_inf/CI95_low": o_lo, "ω IC95_sup/CI95_high": o_hi}])
    res.extra_tables["items"] = items_tab
    res.rows += [
        _row("α de Cronbach / Cronbach's α", "F", f"{df1}, {df2}", f_stat, p_f, "α", alpha, (a_lo, a_hi), bounded=True),
        _row("ω de McDonald / McDonald's ω", "ω", None, omega, None, "ω", omega, (o_lo, o_hi), bounded=True),
    ]
    fmt = lambda v: E.fmt_num(v, True)  # noqa: E731
    lab = reliability_label(alpha)
    c0 = fmt(d.alpha_null)
    if p_f < d.alpha:
        t_es = (f"El α fue significativamente {'superior' if alpha > d.alpha_null else 'inferior'} a {c0}, "
                f"F({df1}, {df2}) = {E.fmt_num(f_stat)}, {E.fmt_p(p_f)}.")
        t_en = (f"α was significantly {'higher' if alpha > d.alpha_null else 'lower'} than {c0}, "
                f"F({df1}, {df2}) = {E.fmt_num(f_stat)}, {E.fmt_p(p_f)}.")
    else:
        t_es = f"El α no difirió significativamente de {c0}, F({df1}, {df2}) = {E.fmt_num(f_stat)}, {E.fmt_p(p_f)}."
        t_en = f"α did not differ significantly from {c0}, F({df1}, {df2}) = {E.fmt_num(f_stat)}, {E.fmt_p(p_f)}."
    ir = items_tab["r ítem-resto/item-rest"]
    inv_es = f"; ítems inversos recodificados: {', '.join(d.reverse_items)}" if d.reverse_items else ""
    inv_en = f"; reverse-scored items: {', '.join(d.reverse_items)}" if d.reverse_items else ""
    o_ci = f", IC 95% [{fmt(o_lo)}, {fmt(o_hi)}] (bootstrap percentil, {N_BOOT_OMEGA} remuestreos)" if np.isfinite(o_lo) else ""
    o_ci_en = f", 95% CI [{fmt(o_lo)}, {fmt(o_hi)}] (percentile bootstrap, {N_BOOT_OMEGA} resamples)" if np.isfinite(o_lo) else ""
    res.notes.append((
        f"Fiabilidad de la escala {scale} ({k} ítems{inv_es}): la consistencia interna fue {_t(lab, 'es')} según α (George y Mallery, 2003), "
        f"α de Cronbach = {fmt(alpha)}, IC 95% [{fmt(a_lo)}, {fmt(a_hi)}] (Feldt et al., 1987), y ω de McDonald = {fmt(omega)}{o_ci}. "
        f"{t_es} La correlación media entre ítems fue de {fmt(r_bar)} y las correlaciones ítem-resto corregidas oscilaron entre "
        f"{fmt(ir.min())} y {fmt(ir.max())}.",
        f"Reliability of the {scale} scale ({k} items{inv_en}): internal consistency was {_t(lab, 'en')} according to α (George & Mallery, 2003), "
        f"Cronbach's α = {fmt(alpha)}, 95% CI [{fmt(a_lo)}, {fmt(a_hi)}] (Feldt et al., 1987), and McDonald's ω = {fmt(omega)}{o_ci_en}. "
        f"{t_en} The mean inter-item correlation was {fmt(r_bar)} and corrected item-rest correlations ranged from "
        f"{fmt(ir.min())} to {fmt(ir.max())}."))
    neg = items_tab.loc[ir < 0, "ítem/item"].tolist()
    low = items_tab.loc[(ir >= 0) & (ir < .30), "ítem/item"].tolist()
    if neg:
        res.notes.append((f"Los ítems {', '.join(neg)} correlacionan negativamente con el resto de la escala: comprueba si son ítems "
                          "inversos que no se han indicado como tales.",
                          f"Items {', '.join(neg)} correlate negatively with the rest of the scale: check whether they are reverse-keyed "
                          "items that were not marked as such."))
    if low:
        res.notes.append((f"Los ítems {', '.join(low)} tienen una correlación ítem-resto < .30 (discriminación baja).",
                          f"Items {', '.join(low)} have an item-rest correlation < .30 (low discrimination)."))
    gain = items_tab[items_tab["α si se elimina/if deleted"] > alpha + .01]
    if len(gain):
        g = gain.sort_values("α si se elimina/if deleted", ascending=False).iloc[0]
        res.notes.append((f"Eliminar {g['ítem/item']} elevaría α a {fmt(g['α si se elimina/if deleted'])}; decide por criterios de contenido, "
                          "no solo estadísticos, y sin eliminar ítems de un instrumento validado.",
                          f"Deleting {g['ítem/item']} would raise α to {fmt(g['α si se elimina/if deleted'])}; decide on content grounds, "
                          "not only statistical ones, and do not drop items from a validated instrument."))
    if alpha > .95:
        res.notes.append(("Un α > .95 puede indicar ítems redundantes (Streiner, 2003).",
                          "α > .95 may indicate redundant items (Streiner, 2003)."))
    if np.any(psi < .005):
        res.notes.append(("Caso Heywood en el modelo de un factor (unicidad ≈ 0): interpreta ω con cautela.",
                          "Heywood case in the one-factor model (uniqueness ≈ 0): interpret ω with caution."))
    # item-rest correlation plot
    fig, ax = plt.subplots(figsize=(6.2, max(2.4, .42 * k + 1)))
    colors = [PALETTE[0] if v >= .30 else ("#BE123C" if v < 0 else ACCENT) for v in ir]
    ax.barh(items[::-1], ir.to_numpy()[::-1], color=colors[::-1], height=.6)
    ax.axvline(.30, color="#475569", lw=1, ls="--")
    ax.axvline(0, color="#94A3B8", lw=1)
    ax.set_xlabel("r ítem-resto corregida / corrected item-rest r")
    ax.set_title(f"{scale}: α = {fmt(alpha)} · ω = {fmt(omega)}")
    ax.spines[["top", "right"]].set_visible(False)
    res.figures.append(_save(fig, outdir, "fig_fiabilidad.png"))


# ------------------------------------------------------------------ inter-rater agreement (Cohen's κ, Fleiss' κ, ICC)
N_BOOT_FLEISS = 1000


def kappa_label(v):
    """Orientative label for κ (Landis & Koch, 1977)."""
    if v is None or not np.isfinite(v):
        return None
    if v < 0:
        return "kap_poor"
    for thr, key in ((.80, "kap_perfect"), (.60, "kap_substantial"), (.40, "kap_moderate"), (.20, "kap_fair")):
        if v > thr:
            return key
    return "kap_slight"


def icc_label(v):
    """Orientative label for an ICC (Koo & Li, 2016)."""
    if v is None or not np.isfinite(v):
        return None
    for thr, key in ((.90, "icc_excellent"), (.75, "icc_good"), (.50, "icc_moderate")):
        if v > thr:
            return key
    return "icc_poor"


def agreement_label(test, v):
    return icc_label(v) if test == "icc" else kappa_label(v)


def _cat_label(v):
    """Category label of a rating as text (1.0 -> '1', ' a ' -> 'a')."""
    if isinstance(v, (float, np.floating)) and float(v).is_integer():
        return str(int(v))
    return str(v).strip()


def _ratings(df, raters, cats):
    R = df[raters].apply(lambda col: col.map(_cat_label))
    bad = sorted(set(R.to_numpy().ravel()) - set(cats))
    if bad:
        raise DataError(f"Valores que no están entre las categorías indicadas ({', '.join(cats)}): {bad} / "
                        f"values not among the declared categories: {bad}")
    return R


def cohen_kappa(r1, r2, cats, weighted=False):
    """Cohen's κ (quadratic-weighted if `weighted`) with the asymptotic SE and 95% CI of Fleiss, Cohen & Everitt (1969)
    and the SE under H₀: κ = 0, via statsmodels (validated against SAS PROC FREQ)."""
    from statsmodels.stats.inter_rater import cohens_kappa as _ck
    idx = {c: i for i, c in enumerate(cats)}
    tab = np.zeros((len(cats), len(cats)))
    for a, b in zip(r1, r2):
        tab[idx[a], idx[b]] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        r = _ck(tab, wt="quadratic") if weighted else _ck(tab)
    return {"kappa": float(r.kappa), "se": float(r.std_kappa), "se0": float(r.std_kappa0),
            "ci": (float(r.kappa_low), float(r.kappa_upp)), "table": tab}


def fleiss_kappa_se0(counts):
    """Fleiss' κ and its SE under H₀: κ = 0 (Fleiss, Nee & Landis, 1979) from an n × c matrix of category counts."""
    from statsmodels.stats.inter_rater import fleiss_kappa as _fk
    counts = np.asarray(counts, float)
    n, m = counts.shape[0], counts[0].sum()
    p = counts.sum(axis=0) / (n * m)
    pq = p * (1 - p)
    s = pq.sum()
    se0 = np.sqrt(2) / (s * np.sqrt(n * m * (m - 1))) * np.sqrt(max(s ** 2 - float(np.sum(pq * (1 - 2 * p))), 0))
    return float(_fk(counts)), float(se0)


def icc_two_way(Y, level=0.95):
    """Two-way ICCs (McGraw & Wong, 1996) of an n subjects × k raters matrix: dict form -> (icc, lo, hi), plus mean squares."""
    Y = np.asarray(Y, float)
    n, k = Y.shape
    gm = Y.mean()
    ssr = k * np.sum((Y.mean(axis=1) - gm) ** 2)
    ssc = n * np.sum((Y.mean(axis=0) - gm) ** 2)
    sse = np.sum((Y - gm) ** 2) - ssr - ssc
    msr, msc, mse = ssr / (n - 1), ssc / (k - 1), sse / ((n - 1) * (k - 1))
    q = (1 - level) / 2
    df1, df2 = n - 1, (n - 1) * (k - 1)
    a1 = (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)
    c1 = (msr - mse) / (msr + (k - 1) * mse)
    ak = (msr - mse) / (msr + (msc - mse) / n)
    ck = (msr - mse) / msr
    # consistency: exact F limits
    f0 = msr / mse
    fl, fu = f0 / stats.f.ppf(1 - q, df1, df2), f0 * stats.f.ppf(1 - q, df2, df1)
    c1_ci = ((fl - 1) / (fl + k - 1), (fu - 1) / (fu + k - 1))
    ck_ci = (1 - 1 / fl, 1 - 1 / fu)
    # absolute agreement: Satterthwaite df (McGraw & Wong, 1996, Table 7, case 2A)
    aa = k * a1 / (n * (1 - a1))
    bb = 1 + k * a1 * (n - 1) / (n * (1 - a1))
    v = (aa * msc + bb * mse) ** 2 / ((aa * msc) ** 2 / (k - 1) + (bb * mse) ** 2 / df2)
    fs, fs2 = stats.f.ppf(1 - q, n - 1, v), stats.f.ppf(1 - q, v, n - 1)
    den = k * msc + (k * n - k - n) * mse
    lo = n * (msr - fs * mse) / (fs * den + n * msr)
    hi = n * (fs2 * msr - mse) / (den + n * fs2 * msr)
    a1_ci = (lo, hi)
    ak_ci = (lo * k / (1 + lo * (k - 1)), hi * k / (1 + hi * (k - 1)))
    return {"A,1": (a1, *a1_ci), "C,1": (c1, *c1_ci), "A,k": (ak, *ak_ci), "C,k": (ck, *ck_ci),
            "ms": (msr, msc, mse), "n": n, "k": k}


def icc_test(form, ms, n, k, rho0):
    """F test of H₀: ICC = rho0 (McGraw & Wong, 1996, Table 8, two-way model); returns F, df1, df2 and a two-sided p."""
    msr, msc, mse = ms
    df1, df2 = n - 1, (n - 1) * (k - 1)
    if form in ("C,1", "C,k"):
        f = msr / mse * ((1 - rho0) / (1 + (k - 1) * rho0) if form == "C,1" else (1 - rho0))
    else:
        kk = k if form == "A,1" else 1
        a = kk * rho0 / (n * (1 - rho0))
        b = 1 + kk * rho0 * (n - 1) / (n * (1 - rho0))
        f = msr / (a * msc + b * mse)
        df2 = (a * msc + b * mse) ** 2 / ((a * msc) ** 2 / (k - 1) + (b * mse) ** 2 / ((n - 1) * (k - 1)))
    p = 2 * min(stats.f.sf(f, df1, df2), stats.f.cdf(f, df1, df2))
    return float(f), df1, float(df2), float(min(p, 1.0))


def _agreement(d, df, res, outdir):
    from .i18n import t as _t
    raters, what = list(d.raters), d.dv_name
    n, k = len(df), len(raters)
    if n < 10:
        raise DataError(f"Muy pocos casos evaluados para estimar el acuerdo (N = {n}; mínimo 10) / "
                        f"too few rated cases to estimate agreement (N = {n}; minimum 10)")
    fmt = lambda v: E.fmt_num(v, True)  # noqa: E731
    c0 = fmt(d.agree_null) if d.agree_null else "0"
    if res.test == "icc":
        _agreement_icc(d, df, res, outdir, raters, what, n, k, fmt, c0, _t)
    else:
        _agreement_kappa(d, df, res, outdir, raters, what, n, k, fmt, c0, _t)


def _h0_sentence(coef_es, coef_en, est, null, c0, stat_txt, p, alpha, chance=False):
    """APA sentence for the test of H₀: coefficient = null (c0 = formatted null; `chance` adds a gloss when null = 0)."""
    c_es = c0 + (" (acuerdo esperado por azar)" if chance and null == 0 else "")
    c_en = c0 + (" (chance agreement)" if chance and null == 0 else "")
    if not np.isfinite(p):
        return "", ""
    if p < alpha:
        hi = est > null
        return (f"{coef_es} fue significativamente {'superior' if hi else 'inferior'} a {c_es}, {stat_txt}, {E.fmt_p(p)}.",
                f"{coef_en} was significantly {'higher' if hi else 'lower'} than {c_en}, {stat_txt}, {E.fmt_p(p)}.")
    return (f"{coef_es} no difirió significativamente de {c_es}, {stat_txt}, {E.fmt_p(p)}.",
            f"{coef_en} did not differ significantly from {c_en}, {stat_txt}, {E.fmt_p(p)}.")


def _agreement_kappa(d, df, res, outdir, raters, what, n, k, fmt, c0, _t):
    cats = list(d.dv_levels)
    R = _ratings(df, raters, cats)
    ordinal = d.dv_type == "ordinal"
    M = R.to_numpy()
    unanimous = float(np.mean([len(set(row)) == 1 for row in M]))
    freq = pd.DataFrame({r: [int((R[r] == c).sum()) for c in cats] for r in raters}, index=cats)
    freq.insert(0, "categoría/category", cats)
    res.extra_tables["categories"] = freq.reset_index(drop=True)
    if res.test == "kappa":
        main = cohen_kappa(M[:, 0], M[:, 1], cats, weighted=ordinal)
        unw = cohen_kappa(M[:, 0], M[:, 1], cats) if ordinal else main
        kap, (lo, hi) = main["kappa"], main["ci"]
        if d.agree_null == 0:
            z = kap / main["se0"] if main["se0"] > 0 else np.nan
        else:
            z = (kap - d.agree_null) / main["se"] if main["se"] > 0 else np.nan
        p = float(2 * stats.norm.sf(abs(z))) if np.isfinite(z) else np.nan
        sym = "κ_w" if ordinal else "κ"
        lab_es = "κ de Cohen ponderada cuadrática" if ordinal else "κ de Cohen"
        lab_en = "Quadratic-weighted Cohen's κ" if ordinal else "Cohen's κ"
        res.rows.append(_row(f"{lab_es} / {lab_en}", "z", None, z, p, sym, kap, (lo, hi), bounded=True))
        if ordinal:
            res.rows.append(_row("κ de Cohen sin ponderar / unweighted Cohen's κ", "κ", None, unw["kappa"], None, "κ", unw["kappa"], unw["ci"], bounded=True))
        ct = pd.DataFrame(main["table"].astype(int), index=cats, columns=cats)
        ct.insert(0, f"{raters[0]} \\ {raters[1]}", cats)
        res.extra_tables["crosstab"] = ct.reset_index(drop=True)
        tab = main["table"]
        po = float(np.trace(tab) / tab.sum())
        summary = {"N": n, "k": 2, "% acuerdo/agreement": 100 * po, sym: kap, "EE/SE": main["se"],
                   "IC95_inf/CI95_low": lo, "IC95_sup/CI95_high": hi}
        if ordinal:
            summary["κ (sin ponderar/unweighted)"] = unw["kappa"]
        res.extra_tables["agreement"] = pd.DataFrame([summary])
        if d.agree_null == 0:
            st_es = st_en = f"z = {E.fmt_num(z)}"
        else:
            st_es, st_en = f"z = {E.fmt_num(z)} (H₀: κ = {c0})", f"z = {E.fmt_num(z)} (H₀: κ = {c0})"
        h_es, _ = _h0_sentence(f"La {sym}", f"{sym}", kap, d.agree_null, c0, st_es, p, d.alpha, chance=True)
        _, h_en = _h0_sentence(f"La {sym}", f"{sym}", kap, d.agree_null, c0, st_en, p, d.alpha, chance=True)
        lab = kappa_label(kap)
        res.notes.append((
            f"Acuerdo entre {raters[0]} y {raters[1]} al clasificar {what} ({len(cats)} categorías{', ordenadas' if ordinal else ''}; N = {n}): "
            f"los evaluadores coincidieron en el {100 * po:.1f}% de los casos y el acuerdo corregido por azar fue {_t(lab, 'es')} "
            f"(Landis y Koch, 1977), {lab_es} = {fmt(kap)}, IC 95% [{fmt(lo)}, {fmt(hi)}]"
            + (f" (κ sin ponderar = {fmt(unw['kappa'])})" if ordinal else "") + f". {h_es}",
            f"Agreement between {raters[0]} and {raters[1]} when classifying {what} ({len(cats)} {'ordered ' if ordinal else ''}categories; N = {n}): "
            f"the raters agreed on {100 * po:.1f}% of cases and chance-corrected agreement was {_t(lab, 'en')} "
            f"(Landis & Koch, 1977), {lab_en} = {fmt(kap)}, 95% CI [{fmt(lo)}, {fmt(hi)}]"
            + (f" (unweighted κ = {fmt(unw['kappa'])})" if ordinal else "") + f". {h_en}"))
        if po >= .85 and kap < .60:
            res.notes.append(("El porcentaje de acuerdo es alto pero κ es baja: ocurre cuando una categoría es muy frecuente o los evaluadores "
                              "difieren en sus marginales (paradojas de κ; Feinstein y Cicchetti, 1990). Informa ambos valores y la tabla.",
                              "Percentage agreement is high but κ is low: this happens when one category is very frequent or the raters' "
                              "marginals differ (κ paradoxes; Feinstein & Cicchetti, 1990). Report both values and the table."))
        # heatmap of the contingency table
        fig, ax = plt.subplots(figsize=(1.1 * len(cats) + 2.6, 1.0 * len(cats) + 1.8))
        ax.imshow(tab, cmap="Greens")
        ax.grid(False)
        for i in range(len(cats)):
            for j in range(len(cats)):
                ax.text(j, i, int(tab[i, j]), ha="center", va="center", fontsize=10,
                        color="white" if tab[i, j] > tab.max() / 2 else "#1E293B", fontweight="bold" if i == j else "normal")
        ax.set_xticks(range(len(cats)), cats)
        ax.set_yticks(range(len(cats)), cats)
        ax.set_xlabel(raters[1])
        ax.set_ylabel(raters[0])
        ax.set_title(f"{what}: {sym} = {fmt(kap)} · {100 * po:.0f}%")
        res.figures.append(_save(fig, outdir, "fig_acuerdo.png"))
        return
    # Fleiss' κ (3+ raters)
    counts = np.array([[int((row == c).sum()) for c in cats] for row in M])
    kap, se0 = fleiss_kappa_se0(counts)
    rng = np.random.default_rng(0)
    boots = []
    with np.errstate(invalid="ignore", divide="ignore"):
        for _ in range(N_BOOT_FLEISS):
            kb = fleiss_kappa_se0(counts[rng.integers(0, n, n)])[0]
            if np.isfinite(kb):
                boots.append(kb)
    lo, hi = (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))) if len(boots) > N_BOOT_FLEISS / 2 else (np.nan, np.nan)
    if d.agree_null == 0:
        z = kap / se0 if se0 > 0 else np.nan
    else:
        se_b = float(np.std(boots, ddof=1)) if len(boots) > 1 else np.nan
        z = (kap - d.agree_null) / se_b if se_b and np.isfinite(se_b) and se_b > 0 else np.nan
    p = float(2 * stats.norm.sf(abs(z))) if np.isfinite(z) else np.nan
    res.rows.append(_row("κ de Fleiss / Fleiss' κ", "z", None, z, p, "κ", kap, (lo, hi), bounded=True))
    pairs = float(np.mean(((counts * (counts - 1)).sum(axis=1)) / (k * (k - 1))))
    res.extra_tables["agreement"] = pd.DataFrame([{"N": n, "k": k, "% unanimidad/unanimous": 100 * unanimous,
                                                   "% acuerdo por pares/pairwise agreement": 100 * pairs, "κ": kap,
                                                   "IC95_inf/CI95_low": lo, "IC95_sup/CI95_high": hi}])
    st_es = f"z = {E.fmt_num(z)}" + ("" if d.agree_null == 0 else f" (H₀: κ = {c0}; EE bootstrap)")
    st_en = f"z = {E.fmt_num(z)}" + ("" if d.agree_null == 0 else f" (H₀: κ = {c0}; bootstrap SE)")
    h_es, _ = _h0_sentence("La κ", "κ", kap, d.agree_null, c0, st_es, p, d.alpha, chance=True)
    _, h_en = _h0_sentence("La κ", "κ", kap, d.agree_null, c0, st_en, p, d.alpha, chance=True)
    lab = kappa_label(kap)
    ci_es = f", IC 95% [{fmt(lo)}, {fmt(hi)}] (bootstrap percentil, {N_BOOT_FLEISS} remuestreos)" if np.isfinite(lo) else ""
    ci_en = f", 95% CI [{fmt(lo)}, {fmt(hi)}] (percentile bootstrap, {N_BOOT_FLEISS} resamples)" if np.isfinite(lo) else ""
    res.notes.append((
        f"Acuerdo entre {k} evaluadores al clasificar {what} ({len(cats)} categorías; N = {n}): todos coincidieron en el "
        f"{100 * unanimous:.1f}% de los casos (acuerdo medio por pares = {100 * pairs:.1f}%) y el acuerdo corregido por azar fue "
        f"{_t(lab, 'es')} (Landis y Koch, 1977), κ de Fleiss = {fmt(kap)}{ci_es}. {h_es}",
        f"Agreement among {k} raters when classifying {what} ({len(cats)} categories; N = {n}): all raters agreed on "
        f"{100 * unanimous:.1f}% of cases (mean pairwise agreement = {100 * pairs:.1f}%) and chance-corrected agreement was "
        f"{_t(lab, 'en')} (Landis & Koch, 1977), Fleiss' κ = {fmt(kap)}{ci_en}. {h_en}"))
    if ordinal:
        res.notes.append(("La κ de Fleiss trata las categorías como nominales; con categorías ordenadas puedes analizar también los "
                          "pares de evaluadores con κ ponderada o puntuar las categorías y usar el CCI.",
                          "Fleiss' κ treats categories as nominal; with ordered categories you can also analyse rater pairs with "
                          "weighted κ or score the categories and use the ICC."))
    # category use by rater
    fig, ax = plt.subplots(figsize=(6.4, max(2.6, .45 * k + 1.2)))
    left = np.zeros(k)
    for j, c in enumerate(cats):
        vals = freq[raters].iloc[j].to_numpy(float) / n
        ax.barh(raters[::-1], vals[::-1], left=left[::-1], color=PALETTE[j % len(PALETTE)], label=c, height=.6)
        left += vals
    ax.set_xlim(0, 1)
    ax.set_xlabel("proporción de casos / share of cases")
    ax.legend(frameon=False, fontsize=8, ncol=min(len(cats), 5), loc="upper center", bbox_to_anchor=(.5, -.25))
    ax.set_title(f"{what}: κ = {fmt(kap)}")
    ax.spines[["top", "right"]].set_visible(False)
    res.figures.append(_save(fig, outdir, "fig_acuerdo.png"))


def _agreement_icc(d, df, res, outdir, raters, what, n, k, fmt, c0, _t):
    Y = df[raters].to_numpy(float)
    if np.ptp(Y.mean(axis=1)) == 0:
        raise DataError("Todos los casos tienen la misma puntuación media: el CCI no está definido / "
                        "all cases have the same mean score: the ICC is undefined")
    res.descriptives = _desc({r: Y[:, j] for j, r in enumerate(raters)})
    out = icc_two_way(Y)
    ms = out["ms"]
    a1, lo, hi = out["A,1"]
    f, df1, df2, p = icc_test("A,1", ms, n, k, d.agree_null)
    resid = Y - Y.mean(axis=1, keepdims=True) - Y.mean(axis=0, keepdims=True) + Y.mean()
    w, pw = _shapiro(resid.ravel())
    res.assumptions.append({"key": "a_normality", "p": pw, "ok": not pw < .05,
                            "detail": f"residuos / residuals: W = {E.fmt_num(w, True, 3)}, {E.fmt_p(pw)}"})
    res.rows.append(_row("CCI(A,1) / ICC(A,1)", "F", f"{df1}, {df2:.2f}", f, p, "ICC(A,1)", a1, (lo, hi), bounded=True))
    rows = []
    names = {"A,1": ("acuerdo absoluto, un evaluador", "absolute agreement, single rater"),
             "C,1": ("consistencia, un evaluador", "consistency, single rater"),
             "A,k": (f"acuerdo absoluto, media de {k}", f"absolute agreement, mean of {k}"),
             "C,k": (f"consistencia, media de {k}", f"consistency, mean of {k}")}
    for form in ("A,1", "C,1", "A,k", "C,k"):
        v, l_, h_ = out[form]
        ff, d1, d2, pp = icc_test(form, ms, n, k, d.agree_null)
        rows.append({"forma/form": f"({form})", "tipo/type": f"{names[form][0]} / {names[form][1]}", "CCI/ICC": v,
                     "IC95_inf/CI95_low": l_, "IC95_sup/CI95_high": h_, "F": ff, "gl1/df1": d1, "gl2/df2": d2, "p": pp})
    tab = pd.DataFrame(rows)
    res.extra_tables["icc"] = tab
    # systematic rater differences (rater bias): F = MSC / MSE
    fb = ms[1] / ms[2]
    pb = float(stats.f.sf(fb, k - 1, (n - 1) * (k - 1)))
    lab = icc_label(a1)
    st_txt = f"F({df1}, {E.fmt_num(df2)}) = {E.fmt_num(f)}" + ("" if d.agree_null == 0 else f" (H₀: CCI = {c0})")
    st_en = f"F({df1}, {E.fmt_num(df2)}) = {E.fmt_num(f)}" + ("" if d.agree_null == 0 else f" (H₀: ICC = {c0})")
    h_es, _ = _h0_sentence("El CCI(A,1)", "ICC(A,1)", a1, d.agree_null, c0, st_txt, p, d.alpha)
    _, h_en = _h0_sentence("El CCI(A,1)", "ICC(A,1)", a1, d.agree_null, c0, st_en, p, d.alpha)
    ak, akl, akh = out["A,k"]
    c1 = out["C,1"][0]
    res.notes.append((
        f"Acuerdo entre {k} evaluadores al puntuar {what} (N = {n}): según un CCI de dos factores, acuerdo absoluto y un evaluador, "
        f"el acuerdo interjueces fue {_t(lab, 'es')} (Koo y Li, 2016), CCI(A,1) = {fmt(a1)}, IC 95% [{fmt(lo)}, {fmt(hi)}]. {h_es} "
        f"La consistencia fue CCI(C,1) = {fmt(c1)} y, para la media de los {k} evaluadores, CCI(A,{k}) = {fmt(ak)}, IC 95% [{fmt(akl)}, {fmt(akh)}].",
        f"Agreement among {k} raters when scoring {what} (N = {n}): based on a two-way, absolute-agreement, single-rater ICC, "
        f"inter-rater reliability was {_t(lab, 'en')} (Koo & Li, 2016), ICC(A,1) = {fmt(a1)}, 95% CI [{fmt(lo)}, {fmt(hi)}]. {h_en} "
        f"Consistency was ICC(C,1) = {fmt(c1)} and, for the mean of the {k} raters, ICC(A,{k}) = {fmt(ak)}, 95% CI [{fmt(akl)}, {fmt(akh)}]."))
    if pb < d.alpha:
        means = ", ".join(f"{r} M = {E.fmt_num(m)}" for r, m in zip(raters, Y.mean(axis=0)))
        res.notes.append((f"Los evaluadores difirieron sistemáticamente en su nivel medio de puntuación, F({k - 1}, {(n - 1) * (k - 1)}) = "
                          f"{E.fmt_num(fb)}, {E.fmt_p(pb)} ({means}); por eso el acuerdo absoluto es menor que la consistencia. "
                          "Revisa los criterios de puntuación o entrena a los evaluadores.",
                          f"Raters differed systematically in their mean score level, F({k - 1}, {(n - 1) * (k - 1)}) = "
                          f"{E.fmt_num(fb)}, {E.fmt_p(pb)} ({means}); hence absolute agreement is lower than consistency. "
                          "Review the scoring criteria or train the raters."))
    # profile plot: each subject (sorted by mean) with every rater's score
    order = np.argsort(Y.mean(axis=1))
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    xs = np.arange(1, n + 1)
    ax.vlines(xs, Y[order].min(axis=1), Y[order].max(axis=1), color="#CBD5E1", lw=1.2)
    for j, r in enumerate(raters):
        ax.plot(xs, Y[order, j], "o", ms=4.5, color=PALETTE[j % len(PALETTE)], label=r, alpha=.9)
    ax.set_xlabel("casos ordenados por la media / cases sorted by mean")
    ax.set_ylabel(what)
    ax.set_title(f"{what}: CCI(A,1) = {fmt(a1)}")
    ax.legend(frameon=False, fontsize=8, ncol=min(k, 4))
    ax.spines[["top", "right"]].set_visible(False)
    res.figures.append(_save(fig, outdir, "fig_acuerdo.png"))


# ------------------------------------------------------------------ multilevel (linear mixed-effects) model
def fit_mixed(y, X, groups, Z=None, reml=True):
    """Fit a linear mixed model (statsmodels MixedLM) with several optimizers and keep the fit with the highest finite
    (restricted) log-likelihood, which guards against an optimizer stopping at a degenerate point. Returns (fit, warnings)."""
    model = sm.MixedLM(y, X, groups, exog_re=Z)
    best, msgs = None, []
    for method in ("bfgs", "lbfgs", "powell"):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                fit = model.fit(reml=reml, method=method)
            except (np.linalg.LinAlgError, ValueError):  # pragma: no cover
                continue
        if not np.isfinite(fit.llf):
            continue
        if best is None or fit.llf > best.llf + 1e-8:
            best, msgs = fit, [str(w.message) for w in caught]
    if best is None:
        raise DataError("No se pudo estimar el modelo multinivel (revisa los datos) / the multilevel model could not be estimated (check the data)")
    return best, msgs


def lrt_mixture(lr, df_low):
    """p value of a likelihood-ratio test of variance components on the boundary: 50:50 mixture of χ²(df_low) and χ²(df_low + 1)
    (Self & Liang, 1987); df_low = 0 is the test of a single variance (point mass at 0)."""
    lr = max(float(lr), 0.0)
    if lr <= 0:
        return 1.0
    low = 0.0 if df_low == 0 else stats.chi2.sf(lr, df_low)
    return float(0.5 * low + 0.5 * stats.chi2.sf(lr, df_low + 1))


def icc_null(fit):
    """ICC of a random-intercept null model: τ00 / (τ00 + σ²)."""
    tau = float(np.asarray(fit.cov_re)[0, 0])
    return tau / (tau + float(fit.scale))


def nakagawa_r2(fit, X, Z=None):
    """Marginal and conditional R² (Nakagawa & Schielzeth, 2013), with Johnson's (2014) extension for random slopes:
    the random-effects variance is the mean of diag(Z Σ Zᵀ)."""
    beta = np.asarray(fit.fe_params)
    Xa = np.asarray(X, float)
    var_f = float(np.var(Xa[:, 1:] @ beta[1:], ddof=1)) if Xa.shape[1] > 1 else 0.0
    S = np.asarray(fit.cov_re, float)
    Za = np.ones((Xa.shape[0], 1)) if Z is None else np.asarray(Z, float)
    var_r = float(np.mean(np.einsum("ij,jk,ik->i", Za, S, Za)))
    total = var_f + var_r + float(fit.scale)
    return var_f / total, (var_f + var_r) / total


def _plot_multilevel(df, d, fit, focal, level1, fixed_names, means, outdir):
    """Cluster-specific (BLUP) regression lines for the focal predictor plus the fixed (average) line (other predictors at their mean)."""
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    beta = fit.fe_params
    others = sum(beta[p] * (df[p].mean() - means[p]) for p in fixed_names if p != focal)
    b1 = beta[focal]
    b0 = beta["const"] + others - b1 * means[focal]     # back to the original scale of the focal predictor
    x_all = df[focal].to_numpy(float)
    if level1:
        ax.scatter(x_all, df[d.dv_name], s=9, alpha=.25, color="#3730A3", edgecolor="none")
        for i, (g, sub) in enumerate(df.groupby(d.cluster, sort=False)):
            u = fit.random_effects[g]
            u0 = float(u.iloc[0])
            u1 = float(u[focal]) if focal in u.index else 0.0
            xs = np.array([sub[focal].min(), sub[focal].max()], float)
            ax.plot(xs, b0 + u0 + (b1 + u1) * xs, color=PALETTE[0], alpha=.35, lw=1,
                    label=f"cada {d.cluster} / each {d.cluster}" if i == 0 else None)
    else:
        means = df.groupby(d.cluster, sort=False).agg(x=(focal, "mean"), y=(d.dv_name, "mean"))
        ax.scatter(means["x"], means["y"], s=26, alpha=.75, color="#3730A3", edgecolor="none")
    xs = np.linspace(np.min(x_all), np.max(x_all), 50)
    ax.plot(xs, b0 + b1 * xs, color=ACCENT, lw=2.6, label="efecto fijo / fixed effect")
    ax.set_xlabel(focal)
    ax.set_ylabel(d.dv_name + ("" if level1 else f" (media por {d.cluster} / {d.cluster} mean)"))
    ax.set_title(f"{d.dv_name} ~ {focal}" + ("" if level1 else " (nivel 2 / level 2)"))
    ax.legend(loc="best")
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, outdir, "fig_multinivel.png")


def _plot_caterpillar(fit, cluster, outdir):
    """Random intercepts (BLUPs) with approximate 95% intervals from their conditional variances, sorted."""
    rows = []
    for g, u in fit.random_effects.items():
        v = np.asarray(fit.random_effects_cov[g], float)[0, 0]
        rows.append((str(g), float(u.iloc[0]), 1.96 * np.sqrt(max(v, 0.0))))
    rows.sort(key=lambda r: r[1])
    k = len(rows)
    fig, ax = plt.subplots(figsize=(6.4, max(2.6, min(.16 * k + 1.2, 9))))
    y = np.arange(k)
    est = np.array([r[1] for r in rows])
    err = np.array([r[2] for r in rows])
    colors = [PALETTE[0] if abs(e) > h else "#94A3B8" for e, h in zip(est, err)]
    ax.errorbar(est, y, xerr=err, fmt="none", ecolor="#CBD5E1", lw=1.2)
    ax.scatter(est, y, color=colors, s=18, zorder=3)
    ax.axvline(0, color=ACCENT, lw=1.4, ls="--")
    ax.set_yticks(y, [r[0] for r in rows] if k <= 40 else [""] * k)
    ax.set_xlabel(f"desviación del intercepto por {cluster} / random intercept (BLUP)")
    ax.set_title(f"{cluster}: interceptos aleatorios / random intercepts")
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, outdir, "fig_interceptos.png")


def _mixedlm(d, df, res, outdir):
    preds, y_name, cl = list(d.predictors), d.dv_name, d.cluster
    df = df.copy()
    df[cl] = df[cl].astype(str).str.strip()
    sizes = df.groupby(cl).size()
    J, n = len(sizes), len(df)
    if J < 3:
        raise DataError(f"Se necesitan al menos 3 grupos de nivel 2 en {cl} (hay {J}) / at least 3 level-2 clusters are needed in {cl} (found {J})")
    if n < J + len(preds) + 3:
        raise DataError("Muy pocas observaciones para el número de grupos y predictores / too few observations for the number of clusters and predictors")
    const = [c for c in preds + [y_name] if df[c].std() == 0]
    if const:
        raise DataError(f"Variables sin variabilidad / variables with no variance: {const}")
    y = df[y_name].astype(float)
    groups = df[cl].to_numpy()
    P = df[preds].astype(float)
    means = P.mean() if d.center else P.mean() * 0
    X = sm.add_constant(P - means, has_constant="add")     # grand-mean centring (default): the intercept is the expected value at the means
    X0 = X[["const"]]
    Z = X[["const", d.random_slope]] if d.random_slope else None
    res.descriptives = _desc({c: df[c] for c in [y_name] + preds})
    # predictor level: level 2 if constant within every cluster; otherwise share of its variance between clusters
    level, between = {}, {}
    for p in preds:
        cm = df.groupby(cl)[p].transform("mean")
        level[p] = 2 if np.allclose(df[p], cm) else 1
        between[p] = float(np.var(cm, ddof=0) / np.var(df[p], ddof=0))
    if d.random_slope and level[d.random_slope] == 2:
        raise DataError(f"{d.random_slope} no varía dentro de los grupos (es de nivel 2): no puede tener pendiente aleatoria / "
                        f"{d.random_slope} does not vary within clusters (level 2): it cannot have a random slope")
    # 1) null model: ICC and likelihood-ratio test of the intercept variance against OLS
    null_reml, w0 = fit_mixed(y, X0, groups)
    null_ml, _ = fit_mixed(y, X0, groups, reml=False)
    ols0 = sm.OLS(y, X0).fit()
    lr0 = 2 * (null_ml.llf - ols0.llf)
    p0 = lrt_mixture(lr0, 0)
    tau0, sig0 = float(np.asarray(null_reml.cov_re)[0, 0]), float(null_reml.scale)
    icc = icc_null(null_reml)
    m_bar = n / J
    deff = 1 + (m_bar - 1) * icc
    # 2) full model (REML) and, for the omnibus test of the fixed effects, ML fits with the same random part
    full, w1 = fit_mixed(y, X, groups, Z)
    full_ml, _ = fit_mixed(y, X, groups, Z, reml=False)
    base_ml, _ = fit_mixed(y, X0, groups, Z, reml=False)
    lr_f = max(2 * (full_ml.llf - base_ml.llf), 0.0)
    df_f = len(preds)
    p_f = float(stats.chi2.sf(lr_f, df_f))
    r2m, r2c = nakagawa_r2(full, X, Z)
    S = np.asarray(full.cov_re, float)
    warn = w0 + w1
    # 3) random slope: REML likelihood-ratio test against the random-intercept model with the same fixed effects
    slope_test = None
    if d.random_slope:
        ri, _ = fit_mixed(y, X, groups)
        lr_s = max(2 * (full.llf - ri.llf), 0.0)
        slope_test = (lr_s, lrt_mixture(lr_s, 1))
    # assumptions
    resid = np.asarray(full.resid, float)
    w, p_w = _shapiro(resid)
    blup = np.array([float(u.iloc[0]) for u in full.random_effects.values()])
    w_b, p_b = _shapiro(blup)
    bp = het_breuschpagan(resid, X)
    res.assumptions += [
        {"key": "a_n_clusters", "detail": f"J = {J}; n/grupo = {sizes.min()}–{sizes.max()} (M = {m_bar:.1f})", "p": None, "ok": J >= 30},
        {"key": "a_normality", "detail": f"residuos nivel 1/level-1 residuals: W = {E.fmt_num(w, True, 3)}, {E.fmt_p(p_w)}", "p": p_w, "ok": not p_w < .05},
        {"key": "a_normality", "detail": f"interceptos aleatorios/random intercepts: W = {E.fmt_num(w_b, True, 3)}, {E.fmt_p(p_b)}", "p": p_b, "ok": not p_b < .05},
        {"key": "a_homoscedasticity", "detail": f"LM = {bp[0]:.2f}, {E.fmt_p(bp[1])}", "p": bp[1], "ok": not bp[1] < .05},
    ]
    # results
    res.rows.append(_row("Modelo/Model", "χ²", f"{df_f}", lr_f, p_f, "R²m", r2m, bounded=True))
    fe, se = np.asarray(full.fe_params), np.asarray(full.bse_fe)
    zc = stats.norm.ppf(.975)
    coef = []
    for i, name in enumerate(X.columns):
        z = fe[i] / se[i]
        pz = float(2 * stats.norm.sf(abs(z)))
        lo, hi = fe[i] - zc * se[i], fe[i] + zc * se[i]
        coef.append({"término/term": "intercepto/intercept" if name == "const" else name,
                     "nivel/level": "" if name == "const" else str(level[name]), "B": fe[i], "EE/SE": se[i], "z": z, "p": pz,
                     "IC95_inf/CI95_low": lo, "IC95_sup/CI95_high": hi})
        if name != "const":
            res.rows.append(_row(name, "z", None, z, pz, "B", fe[i], (lo, hi)))
    res.extra_tables["ml_null"] = pd.DataFrame([{"J": J, "N": n, "τ₀₀": tau0, "σ²": sig0, "CCI/ICC": icc,
                                                 "efecto de diseño/design effect": deff, "χ² LRT": lr0, "p": p0}])
    res.extra_tables["fixed"] = pd.DataFrame(coef)
    rand = [{"componente/component": f"intercepto/intercept ({cl})", "varianza/variance": S[0, 0], "DT/SD": np.sqrt(S[0, 0])}]
    if d.random_slope:
        rand.append({"componente/component": f"{d.random_slope} ({cl})", "varianza/variance": S[1, 1], "DT/SD": np.sqrt(S[1, 1])})
        corr = S[0, 1] / np.sqrt(S[0, 0] * S[1, 1]) if S[0, 0] > 0 and S[1, 1] > 0 else np.nan
        rand.append({"componente/component": "r intercepto–pendiente / intercept–slope", "varianza/variance": np.nan, "DT/SD": corr})
    rand.append({"componente/component": "residual", "varianza/variance": float(full.scale), "DT/SD": np.sqrt(full.scale)})
    res.extra_tables["random"] = pd.DataFrame(rand)
    fit_row = {"R²m (marginal)": r2m, "R²c (condicional/conditional)": r2c, "−2LL (REML)": -2 * full.llf,
               "AIC (ML)": full_ml.aic, "BIC (ML)": full_ml.bic, "χ² (efectos fijos/fixed effects)": lr_f, "gl/df": df_f, "p": p_f}
    if slope_test:
        fit_row.update({"χ² (pendiente aleatoria/random slope)": slope_test[0], "p (pendiente/slope)": slope_test[1]})
    res.extra_tables["model"] = pd.DataFrame([fit_row])
    # APA paragraph
    fmt = lambda v: E.fmt_num(v, True)  # noqa: E731
    num = lambda v: E.fmt_num(v)  # noqa: E731
    res.notes.append((
        f"Las {n} observaciones estaban agrupadas en {J} unidades de {cl} (entre {sizes.min()} y {sizes.max()} por grupo; M = {m_bar:.1f}). "
        f"En el modelo nulo, el {icc:.0%} de la varianza de {y_name} se debió a diferencias entre grupos, CCI = {fmt(icc)} "
        f"(τ₀₀ = {num(tau0)}, σ² = {num(sig0)}); la varianza del intercepto fue "
        f"{'estadísticamente significativa' if p0 < d.alpha else 'no significativa'}, χ²(1) = {num(lr0)}, {E.fmt_p(p0)} "
        f"(razón de verosimilitudes frente a la regresión ordinaria, mezcla de χ²; Self y Liang, 1987), con un efecto de diseño de {deff:.2f}.",
        f"The {n} observations were nested in {J} {cl} units ({sizes.min()} to {sizes.max()} per cluster; M = {m_bar:.1f}). "
        f"In the null model, {icc:.0%} of the variance in {y_name} was due to between-cluster differences, ICC = {fmt(icc)} "
        f"(τ₀₀ = {num(tau0)}, σ² = {num(sig0)}); the intercept variance was "
        f"{'statistically significant' if p0 < d.alpha else 'not significant'}, χ²(1) = {num(lr0)}, {E.fmt_p(p0)} "
        f"(likelihood ratio against ordinary regression, χ² mixture; Self & Liang, 1987), with a design effect of {deff:.2f}."))
    sl_es = sl_en = ""
    if d.random_slope:
        corr = rand[2]["DT/SD"]
        sig_s = slope_test[1] < d.alpha
        sl_es = (f" La pendiente de {d.random_slope} {'varió' if sig_s else 'no varió'} significativamente entre grupos, "
                 f"τ₁₁ = {num(S[1, 1])} (DT = {num(np.sqrt(S[1, 1]))}; r con el intercepto = {fmt(corr)}), χ²(1, 2) = {num(slope_test[0])}, "
                 f"{E.fmt_p(slope_test[1])} (mezcla de χ²).")
        sl_en = (f" The slope of {d.random_slope} {'varied' if sig_s else 'did not vary'} significantly across clusters, "
                 f"τ₁₁ = {num(S[1, 1])} (SD = {num(np.sqrt(S[1, 1]))}; r with the intercept = {fmt(corr)}), χ²(1, 2) = {num(slope_test[0])}, "
                 f"{E.fmt_p(slope_test[1])} (χ² mixture).")
    res.notes.append((
        f"En el modelo completo (REML), la varianza del intercepto entre grupos fue τ₀₀ = {num(S[0, 0])} y la residual σ² = {num(full.scale)}; "
        f"los predictores explicaron un R² marginal = {fmt(r2m)} y, junto con los efectos aleatorios, un R² condicional = {fmt(r2c)} "
        f"(Nakagawa y Schielzeth, 2013).{sl_es} Los efectos fijos se informan como coeficientes no estandarizados (B) con pruebas z de Wald"
        + ("; los predictores se centraron en la media general, de modo que el intercepto es el valor esperado en la media de todos ellos." if d.center else "."),
        f"In the full model (REML), the between-cluster intercept variance was τ₀₀ = {num(S[0, 0])} and the residual variance σ² = {num(full.scale)}; "
        f"the predictors explained a marginal R² = {fmt(r2m)} and, together with the random effects, a conditional R² = {fmt(r2c)} "
        f"(Nakagawa & Schielzeth, 2013).{sl_en} Fixed effects are reported as unstandardized coefficients (B) with Wald z tests"
        + ("; predictors were grand-mean centred, so the intercept is the expected value at the mean of all of them." if d.center else ".")))
    if J < 30:
        res.notes.append((f"Solo hay {J} grupos de nivel 2: las varianzas y los errores típicos de los predictores de nivel 2 pueden estar sesgados y las "
                          "pruebas z ser algo liberales (Maas y Hox, 2005). Con pocos grupos, considera la corrección de Kenward-Roger (p. ej., lmerTest en R).",
                          f"There are only {J} level-2 clusters: variances and the standard errors of level-2 predictors may be biased and z tests somewhat "
                          "liberal (Maas & Hox, 2005). With few clusters, consider the Kenward-Roger correction (e.g., lmerTest in R)."))
    mixed_l1 = [p for p in preds if level[p] == 1 and between[p] > .10]
    if mixed_l1:
        res.notes.append((f"Los predictores de nivel 1 {', '.join(mixed_l1)} tienen una parte importante de su varianza entre grupos "
                          f"({', '.join(f'{between[p]:.0%}' for p in mixed_l1)}): su coeficiente mezcla el efecto intragrupo y el efecto entre grupos. "
                          "Para separarlos, centra cada predictor en la media de su grupo y añade la media del grupo como predictor de nivel 2 (Enders y Tofighi, 2007).",
                          f"The level-1 predictors {', '.join(mixed_l1)} have a sizeable share of their variance between clusters "
                          f"({', '.join(f'{between[p]:.0%}' for p in mixed_l1)}): their coefficient mixes the within- and between-cluster effects. "
                          "To separate them, centre each predictor at its cluster mean and add the cluster mean as a level-2 predictor (Enders & Tofighi, 2007)."))
    if tau0 < 1e-6 * (tau0 + sig0) or S[0, 0] < 1e-6 * (S[0, 0] + full.scale):
        res.notes.append(("La varianza entre grupos se estimó en ≈ 0 (ajuste singular): los datos apenas muestran dependencia y el modelo equivale "
                          "prácticamente a una regresión ordinaria.",
                          "The between-cluster variance was estimated at ≈ 0 (singular fit): the data show little dependence and the model is "
                          "practically equivalent to ordinary regression."))
    if not (full.converged and null_reml.converged) or any("converge" in m.lower() for m in warn):
        res.notes.append(("El algoritmo de estimación mostró problemas de convergencia: interpreta los resultados con cautela "
                          "(simplifica los efectos aleatorios o reescala los predictores).",
                          "The estimation algorithm showed convergence problems: interpret the results with caution "
                          "(simplify the random effects or rescale the predictors)."))
    # figures
    focal = d.random_slope or next((p for p in preds if level[p] == 1), preds[0])
    res.figures.append(_plot_multilevel(df, d, full, focal, level[focal] == 1, preds, means, outdir))
    res.figures.append(_plot_caterpillar(full, cl, outdir))
