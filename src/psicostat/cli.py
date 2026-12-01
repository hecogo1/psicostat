"""Command line interface: psicostat wizard | plan | template | analyze | example | app."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

from .analysis import analyze
from .design import BENCHMARKS, DIRECTIONAL_TESTS, EQUIVALENCE_TESTS, Design, assumption_label, recommend
from .examples import EXAMPLES, example
from .i18n import t
from .power import explain, sample_size
from .report import build_report, to_docx, to_markdown
from .template import make_template


def _ask(prompt, default=None, choices=None, cast=str):
    while True:
        opts = ""
        if choices:
            opts = "\n" + "\n".join(f"  {i + 1}) {lab}" for i, (_, lab) in enumerate(choices)) + "\n"
        dflt = f" [{default}]" if default is not None else ""
        raw = input(f"{prompt}{opts}{dflt}: ").strip()
        if not raw and default is not None:
            raw = str(default)
        if choices:
            if raw.isdigit() and 1 <= int(raw) <= len(choices):
                return choices[int(raw) - 1][0]
            keys = [c[0] for c in choices]
            if raw in keys:
                return raw
            print("  ?")
            continue
        try:
            return cast(raw)
        except ValueError:
            print("  ?")


def _list(s):
    return [x.strip() for x in s.split(",") if x.strip()]


def wizard(lang="es"):
    """Interactive step-by-step questionnaire. Returns a Design."""
    print(f"\n=== {t('app_title', lang)} ===\n")
    print(t("step1", lang))
    title = _ask(t("q_title", lang), "")
    question = _ask(t("q_question", lang), "")
    analysis = _ask(t("q_analysis", lang), 1, [(a, t("an_" + a, lang)) for a in ("compare", "correlation", "regression", "association", "mediation",
                                                                                "moderation", "reliability", "agreement", "multilevel",
                                                                                "onesample")])
    kw = dict(title=title, question=question, analysis=analysis)
    print("\n" + t("step2", lang))
    if analysis == "compare":
        kw["design"] = _ask(t("q_design", lang), 1, [(x, t("d_" + x, lang)) for x in ("between", "within", "mixed")])
        kw["dv_type"] = _ask(t("q_dv_type", lang), 1, [(x, t("t_" + x, lang)) for x in ("continuous", "ordinal", "nominal")])
        kw["dv_name"] = _ask(t("q_dv_name", lang), "puntuacion")
        kw["iv_name"] = _ask(t("q_iv_name", lang), "grupo")
        kw["levels"] = _list(_ask(t("q_levels", lang), "g1,g2" if kw["design"] != "within" else "pre,post"))
        if kw["design"] == "mixed" or (kw["dv_type"] != "nominal" and _ask(t("q_n_factors", lang), 1, cast=int) == 2):
            kw["n_factors"] = 2
            kw["factor_b_name"] = _ask(t("q_factor_b_name", lang), "tiempo" if kw["design"] == "mixed" else "factor_b")
            kw["levels_b"] = _list(_ask(t("q_levels_b", lang), "pre,post" if kw["design"] == "mixed" else "b1,b2"))
        if kw["dv_type"] == "nominal" and kw["design"] == "between":
            kw["dv_levels"] = _list(_ask(t("q_dv_levels", lang), "si,no"))
        if kw["design"] == "between" and kw.get("n_factors", 1) == 1 and kw["dv_type"] == "continuous":
            kw["covariates"] = _list(_ask(t("q_covariates", lang), ""))
        if kw["design"] in ("within", "mixed"):
            kw["rho"] = _ask(t("q_rho", lang), 0.5, cast=float)
    elif analysis == "onesample":
        kw["dv_type"] = _ask(t("q_dv_type", lang), 1, [(x, t("t_" + x, lang)) for x in ("continuous", "ordinal", "nominal")])
        kw["dv_name"] = _ask(t("q_dv_name", lang), "puntuacion")
        if kw["dv_type"] == "nominal":
            kw["dv_levels"] = _list(_ask(t("q_dv_levels", lang), "si,no"))
            kw["expected_props"] = _ask(t("q_expected_props", lang), "")
        else:
            kw["test_value"] = _ask(t("q_test_value", lang), 0.0, cast=float)
    elif analysis == "association":
        kw.update(dv_type="nominal", iv_type="nominal")
        kw["iv_name"] = _ask(t("q_iv_name", lang), "var1")
        kw["levels"] = _list(_ask(t("q_levels", lang), "a,b"))
        kw["dv_name"] = _ask(t("q_dv_name", lang), "var2")
        kw["dv_levels"] = _list(_ask(t("q_dv_levels", lang), "si,no"))
    elif analysis == "mediation":
        kw["dv_type"] = "continuous"
        kw["iv_type"] = _ask(t("q_iv_type", lang), 1, [(x, t("t_" + x, lang)) for x in ("continuous", "nominal")])
        kw["iv_name"] = _ask(t("q_x_name", lang), "x")
        if kw["iv_type"] == "nominal":
            kw["levels"] = _list(_ask(t("q_levels", lang), "control,tratamiento"))
        kw["mediator"] = _ask(t("q_mediator", lang), "mediador")
        kw["dv_name"] = _ask(t("q_dv_name", lang), "y")
    elif analysis == "moderation":
        kw["dv_type"] = "continuous"
        kw["iv_type"] = _ask(t("q_iv_type", lang), 1, [(x, t("t_" + x, lang)) for x in ("continuous", "nominal")])
        kw["iv_name"] = _ask(t("q_x_name", lang), "x")
        if kw["iv_type"] == "nominal":
            kw["levels"] = _list(_ask(t("q_levels", lang), "control,tratamiento"))
        kw["moderator_type"] = _ask(t("q_moderator_type", lang), 1, [(x, t("t_" + x, lang)) for x in ("continuous", "nominal")])
        kw["moderator"] = _ask(t("q_moderator", lang), "w")
        if kw["moderator_type"] == "nominal":
            kw["moderator_levels"] = _list(_ask(t("q_moderator_levels", lang), "no,si"))
        kw["dv_name"] = _ask(t("q_dv_name", lang), "y")
    elif analysis == "reliability":
        kw["dv_name"] = _ask(t("q_scale_name", lang), "escala")
        kw["items"] = _list(_ask(t("q_items", lang), "item1,item2,item3,item4,item5"))
        kw["reverse_items"] = _list(_ask(t("q_reverse_items", lang), ""))
        kw["scale_min"] = _ask(t("q_scale_min", lang), 1, cast=float)
        kw["scale_max"] = _ask(t("q_scale_max", lang), 5, cast=float)
    elif analysis == "agreement":
        kw["dv_name"] = _ask(t("q_rated_name", lang), "diagnostico")
        kw["dv_type"] = _ask(t("q_rating_type", lang), 3, [(x, t("t_" + x, lang)) for x in ("continuous", "ordinal", "nominal")])
        if kw["dv_type"] != "continuous":
            kw["dv_levels"] = _list(_ask(t("q_categories", lang), "1,2,3,4,5" if kw["dv_type"] == "ordinal" else "a,b,c"))
        kw["raters"] = _list(_ask(t("q_raters", lang), "evaluador1,evaluador2"))
    elif analysis == "multilevel":
        kw["dv_name"] = _ask(t("q_dv_name", lang), "y")
        kw["cluster"] = _ask(t("q_cluster", lang), "clase")
        kw["predictors"] = _list(_ask(t("q_predictors", lang), "x1,x2"))
        kw["random_slope"] = _ask(t("q_random_slope", lang), "")
    else:
        kw["dv_type"] = _ask(t("q_dv_type", lang), 1, [(x, t("t_" + x, lang)) for x in ("continuous", "ordinal", "nominal")])
        kw["iv_type"] = _ask(t("q_iv_type", lang), 1, [(x, t("t_" + x, lang)) for x in ("continuous", "ordinal", "nominal")])
        kw["dv_name"] = _ask(t("q_dv_name", lang), "y")
        if analysis == "correlation":
            kw["iv_name"] = _ask(t("q_iv_name", lang), "x")
            kw["covariates"] = _list(_ask(t("q_covariates_partial", lang), ""))
        else:
            kw["predictors"] = _list(_ask(t("q_predictors", lang), "x1,x2"))
            if kw["dv_type"] == "nominal":
                kw["event_rate"] = _ask(t("q_event_rate", lang), 0.3, cast=float)
            elif kw["dv_type"] == "ordinal":
                kw["dv_levels"] = _list(_ask(t("q_dv_order", lang), "1,2,3,4,5"))
    kw["n_groups"] = max(len(kw.get("levels", [])), 2)
    print("\n" + t("step3", lang))
    print("  " + t("effect_help", lang))
    if analysis == "reliability":
        kw["alpha_null"] = _ask(t("q_alpha_null", lang), 0.70, cast=float)
        rel = BENCHMARKS["rel"]
        kw["effect_label"] = _ask(("α de Cronbach esperado" if lang == "es" else "Expected Cronbach's α"), 2,
                                  [(x, f"α = {rel[x]:.2f}") for x in ("small", "medium", "large")])
    elif analysis == "agreement":
        kw["agree_null"] = _ask(t("q_agree_null", lang), 0.40, cast=float)
        agr = BENCHMARKS["agr"]
        kw["effect_label"] = _ask(("Acuerdo esperado (κ o CCI)" if lang == "es" else "Expected agreement (κ or ICC)"), 2,
                                  [(x, f"{agr[x]:.2f}") for x in ("small", "medium", "large")])
    else:
        if analysis == "multilevel":
            kw["cluster_size"] = _ask(t("q_cluster_size", lang), 20, cast=int)
            kw["icc_plan"] = _ask(t("q_icc_plan", lang), 0.10, cast=float)
        kw["effect_label"] = _ask(t("q_effect_label", lang), 2, [(x, t(x, lang)) for x in ("small", "medium", "large")])
    custom = _ask(t("q_effect_custom", lang), "")
    kw["effect_size"] = float(custom) if custom else None
    kw["alpha"] = _ask(t("q_alpha", lang), 0.05, cast=float)
    kw["power"] = _ask(t("q_power", lang), 0.80, cast=float)
    kw["dropout"] = _ask(t("q_dropout", lang), 0.0, cast=float)
    d = Design(**kw)
    if recommend(d).test in DIRECTIONAL_TESTS:
        if d.analysis == "onesample":
            mu = f"{d.dv_name} {{}} μ₀ = {d.test_value:g}"
            opts = [("two-sided", "bilateral / two-sided"), ("greater", "unilateral: " + mu.format(">")),
                    ("less", "unilateral: " + mu.format("<"))]
        elif d.analysis == "correlation":
            opts = [("two-sided", "bilateral / two-sided"), ("greater", f"relación positiva / positive ({d.iv_name}, {d.dv_name})"),
                    ("less", f"relación negativa / negative ({d.iv_name}, {d.dv_name})")]
        else:
            a, b = d.levels[0], d.levels[1]
            opts = [("two-sided", "bilateral / two-sided"), ("greater", f"unilateral: {a} > {b}"), ("less", f"unilateral: {a} < {b}")]
        alt = _ask("Hipótesis (unilateral solo si la dirección se predijo de antemano)" if lang == "es"
                   else "Hypothesis (one-sided only if the direction was predicted in advance)", 1, opts)
        if alt != "two-sided":
            kw["alternative"] = alt
            d = Design(**kw)
    if recommend(d).test in EQUIVALENCE_TESTS and d.alternative == "two-sided":
        eq = _ask("Prueba de equivalencia (TOST): efecto mínimo de interés Δ en d de Cohen (0 = no)" if lang == "es"
                  else "Equivalence test (TOST): smallest effect of interest Δ in Cohen's d (0 = no)", 0.0, cast=float)
        if eq > 0:
            kw["equivalence_bound"] = eq
            d = Design(**kw)
    return d


def _with_alternative(d: Design, alternative, equivalence=None, equivalence_units=None):
    upd = {}
    if alternative is not None:
        upd["alternative"] = alternative
    if equivalence is not None:
        upd["equivalence_bound"] = equivalence
    if equivalence_units is not None:
        upd["equivalence_units"] = equivalence_units
    return Design.from_dict({**d.to_dict(), **upd}) if upd else d


def print_plan(d: Design, lang="es"):
    rec = recommend(d)
    ss = sample_size(d, rec)
    print(f"\n{t('recommended', lang)}: {rec.label(lang)}")
    print(f"{t('fallback', lang)}: {rec.fallback_label(lang)}")
    print(f"{t('assumptions', lang)}:")
    for a in rec.assumptions:
        print(f"  - {assumption_label(a, lang)}")
    for n in rec.notes_text(lang):
        print(f"  * {n}")
    if ss.get("multilevel"):
        extra = f" ({ss['groups']} {'grupos de' if lang == 'es' else 'clusters of'} {ss['n_per_group']})"
    else:
        extra = f" ({ss['n_per_group']} {t('per_group', lang)})" if ss["n_per_group"] and ss["groups"] > 1 else ""
    print(f"\n{t('sample_size', lang)}: N = {ss['n_total']}" + extra)
    print(explain(ss, lang))
    return rec, ss


def write_template(d: Design, n: int, out: str):
    tpl, dic = make_template(d, n)
    tpl.to_csv(out, index=False)
    dic_path = os.path.splitext(out)[0] + "_diccionario.csv"
    dic.to_csv(dic_path, index=False)
    return out, dic_path


def run_analysis(d: Design, csv, outdir, langs=("es", "en"), formats=("md", "docx")):
    os.makedirs(outdir, exist_ok=True)
    res = analyze(d, csv, outdir=os.path.join(outdir, "figuras"))
    paths = []
    for lang in langs:
        rep = build_report(res, lang)
        if "md" in formats:
            p = os.path.join(outdir, f"informe_{lang}.md")
            to_markdown(rep, p, rel_to=outdir)
            paths.append(p)
        if "docx" in formats:
            p = os.path.join(outdir, f"informe_{lang}.docx")
            to_docx(rep, p)
            paths.append(p)
    return res, paths


def main(argv=None):
    ap = argparse.ArgumentParser(prog="psicostat", description="PsicoStat: methods & statistics assistant for psychology")
    ap.add_argument("--lang", choices=("es", "en"), default="es")
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("wizard", help="asistente interactivo / interactive wizard")
    w.add_argument("--out", default="estudio", help="carpeta de salida / output folder")
    p = sub.add_parser("plan", help="prueba recomendada y N / recommended test and N")
    p.add_argument("design")
    p.add_argument("--alternative", choices=("two-sided", "greater", "less"), default=None,
                   help="hipótesis bilateral o unilateral (nivel 1 > nivel 2 = greater) / two- or one-sided hypothesis")
    p.add_argument("--equivalence", type=float, default=None, metavar="DELTA",
                   help="prueba de equivalencia TOST con límites ±DELTA (t de Welch o pareada) / TOST equivalence test with bounds ±DELTA")
    p.add_argument("--equivalence-units", choices=("d", "raw"), default=None,
                   help="unidades de DELTA: d de Cohen o escala de la VD / units of DELTA: Cohen's d or raw DV scale")
    tp = sub.add_parser("template", help="plantilla CSV / CSV template")
    tp.add_argument("design")
    tp.add_argument("--n", type=int, default=None)
    tp.add_argument("--out", default="plantilla.csv")
    a = sub.add_parser("analyze", help="analizar CSV / analyse CSV")
    a.add_argument("design")
    a.add_argument("csv")
    a.add_argument("--alternative", choices=("two-sided", "greater", "less"), default=None,
                   help="hipótesis bilateral o unilateral / two- or one-sided hypothesis")
    a.add_argument("--equivalence", type=float, default=None, metavar="DELTA",
                   help="prueba de equivalencia TOST con límites ±DELTA (t de Welch o pareada) / TOST equivalence test with bounds ±DELTA")
    a.add_argument("--equivalence-units", choices=("d", "raw"), default=None,
                   help="unidades de DELTA: d de Cohen o escala de la VD / units of DELTA: Cohen's d or raw DV scale")
    a.add_argument("--out", default="resultados")
    a.add_argument("--formats", default="md,docx")
    a.add_argument("--decimal-comma", action="store_true", help="coma decimal en el informe en español / decimal comma in the Spanish report")
    e = sub.add_parser("example", help="crear ejemplo / create example")
    e.add_argument("name", choices=EXAMPLES)
    e.add_argument("--out", default=None)
    sub.add_parser("app", help="abrir la interfaz web / launch web UI")
    args = ap.parse_args(argv)
    # Windows consoles often use a legacy code page (cp1252) that cannot print η², χ², →, etc.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure") and (stream.encoding or "").lower().replace("-", "") != "utf8":
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):  # pragma: no cover
                pass
    lang = args.lang

    if args.cmd == "wizard":
        d = wizard(lang)
        os.makedirs(args.out, exist_ok=True)
        d.to_json(os.path.join(args.out, "diseno.json"))
        _, ss = print_plan(d, lang)
        tpl, dic = write_template(d, ss["n_total"], os.path.join(args.out, "plantilla.csv"))
        print(f"\n→ {os.path.join(args.out, 'diseno.json')}\n→ {tpl}\n→ {dic}")
        print(("\nRellena la plantilla y ejecuta:" if lang == "es" else "\nFill in the template and run:") +
              f"\n  psicostat analyze {os.path.join(args.out, 'diseno.json')} {tpl} --out {os.path.join(args.out, 'resultados')}")
    elif args.cmd == "plan":
        print_plan(_with_alternative(Design.from_json(args.design), args.alternative, args.equivalence, args.equivalence_units), lang)
    elif args.cmd == "template":
        d = Design.from_json(args.design)
        n = args.n or sample_size(d)["n_total"]
        for x in write_template(d, n, args.out):
            print(f"→ {x}")
    elif args.cmd == "analyze":
        d = _with_alternative(Design.from_json(args.design), args.alternative, args.equivalence, args.equivalence_units)
        if args.decimal_comma:
            d.decimal_comma = True
        res, paths = run_analysis(d, args.csv, args.out, formats=tuple(args.formats.split(",")))
        rep = build_report(res, lang)
        print("\n".join(rep["results"]))
        print()
        for x in paths:
            print(f"→ {x}")
    elif args.cmd == "example":
        d, df = example(args.name)
        out = args.out or f"ejemplo_{args.name}"
        os.makedirs(out, exist_ok=True)
        d.to_json(os.path.join(out, "diseno.json"))
        df.to_csv(os.path.join(out, "datos.csv"), index=False)
        print(f"→ {out}/diseno.json\n→ {out}/datos.csv")
    elif args.cmd == "app":
        app = os.path.join(os.path.dirname(__file__), "app.py")
        sys.exit(subprocess.call([sys.executable, "-m", "streamlit", "run", app]))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
