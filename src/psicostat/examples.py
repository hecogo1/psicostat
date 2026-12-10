"""Simulated example datasets (reproducible) for demos, tutorials and tests."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .design import Design


def _ids(n):
    return [f"P{i + 1:03d}" for i in range(n)]


def example(name: str, seed: int = 42):
    """Return (Design, DataFrame) for an example name. See EXAMPLES for the list."""
    rng = np.random.default_rng(seed)
    if name == "ttest":
        d = Design(title="Terapia breve y ansiedad", question="¿Reduce la terapia breve la ansiedad frente a un grupo control?",
                   analysis="compare", design="between", n_groups=2, levels=["terapia", "control"],
                   dv_name="ansiedad", iv_name="grupo")
        n = 40
        df = pd.DataFrame({"id": _ids(2 * n), "grupo": ["terapia"] * n + ["control"] * n,
                           "ansiedad": np.r_[rng.normal(20, 5, n), rng.normal(24, 5, n)].round(1)})
    elif name == "mannwhitney":
        d = Design(title="Satisfacción por modalidad", analysis="compare", design="between", n_groups=2,
                   levels=["online", "presencial"], dv_type="ordinal", dv_name="satisfaccion", iv_name="modalidad")
        n = 30
        df = pd.DataFrame({"id": _ids(2 * n), "modalidad": ["online"] * n + ["presencial"] * n,
                           "satisfaccion": np.r_[rng.integers(1, 6, n), np.clip(rng.integers(2, 7, n), 1, 5)]})
    elif name == "paired":
        d = Design(title="Pre-post mindfulness", analysis="compare", design="within", n_groups=2, levels=["pre", "post"],
                   dv_name="estres", iv_name="momento")
        n = 35
        pre = rng.normal(30, 6, n)
        df = pd.DataFrame({"id": _ids(n), "estres_pre": pre.round(1), "estres_post": (pre - 3 + rng.normal(0, 4, n)).round(1)})
    elif name == "anova":
        d = Design(title="Método de estudio y rendimiento", analysis="compare", design="between", n_groups=3,
                   levels=["lectura", "subrayado", "autoevaluacion"], dv_name="rendimiento", iv_name="metodo")
        n = 30
        df = pd.DataFrame({"id": _ids(3 * n), "metodo": np.repeat(d.levels, n),
                           "rendimiento": np.r_[rng.normal(6, 1.5, n), rng.normal(6.3, 1.5, n), rng.normal(7.4, 1.5, n)].round(2)})
    elif name == "factorial":
        d = Design(title="Feedback × dificultad", analysis="compare", design="between", n_factors=2, n_groups=2,
                   levels=["sin_feedback", "feedback"], levels_b=["facil", "dificil"], dv_name="aciertos",
                   iv_name="feedback", factor_b_name="dificultad")
        rows = []
        mu = {("sin_feedback", "facil"): 15, ("sin_feedback", "dificil"): 9, ("feedback", "facil"): 16, ("feedback", "dificil"): 13}
        for (a, b), m in mu.items():
            for v in rng.normal(m, 3, 25):
                rows.append({"feedback": a, "dificultad": b, "aciertos": round(v, 1)})
        df = pd.DataFrame(rows)
        df.insert(0, "id", _ids(len(df)))
    elif name == "ancova":
        d = Design(title="Intervención en depresión controlando línea base", analysis="compare", design="between",
                   n_groups=2, levels=["intervencion", "control"], covariates=["depresion_pre"],
                   dv_name="depresion_post", iv_name="grupo")
        n = 40
        pre = rng.normal(25, 6, 2 * n)
        grp = np.repeat(d.levels, n)
        post = 5 + .7 * pre - np.where(grp == "intervencion", 4, 0) + rng.normal(0, 4, 2 * n)
        df = pd.DataFrame({"id": _ids(2 * n), "grupo": grp, "depresion_pre": pre.round(1), "depresion_post": post.round(1)})
    elif name == "rm":
        d = Design(title="Memoria a lo largo de tres sesiones", analysis="compare", design="within", n_groups=3,
                   levels=["s1", "s2", "s3"], dv_name="recuerdo", iv_name="sesion")
        n = 30
        subj = rng.normal(0, 3, n)
        df = pd.DataFrame({"id": _ids(n), **{f"recuerdo_{lv}": (10 + m + subj + rng.normal(0, 2, n)).round(1)
                                              for lv, m in zip(d.levels, (0, 1.5, 2.5))}})
    elif name == "mixed":
        d = Design(title="Tratamiento × tiempo", analysis="compare", design="mixed", n_groups=2, levels=["tcc", "lista_espera"],
                   levels_b=["pre", "post", "seguimiento"], dv_name="sintomas", iv_name="grupo", factor_b_name="tiempo")
        n = 25
        rows = []
        for g, eff in (("tcc", (0, -6, -5)), ("lista_espera", (0, -1, -1))):
            s = rng.normal(0, 4, n)
            for i in range(n):
                rows.append({"grupo": g, **{f"sintomas_{t}": round(30 + e + s[i] + rng.normal(0, 3), 1)
                                             for t, e in zip(d.levels_b, eff)}})
        df = pd.DataFrame(rows)
        df.insert(0, "id", _ids(len(df)))
    elif name == "chi2":
        d = Design(title="Género y búsqueda de ayuda", analysis="association", n_groups=2, levels=["mujer", "hombre"],
                   dv_levels=["si", "no"], iv_name="genero", dv_name="busca_ayuda", dv_type="nominal")
        n = 100
        g = rng.choice(d.levels, n)
        y = np.where(rng.random(n) < np.where(g == "mujer", .6, .35), "si", "no")
        df = pd.DataFrame({"id": _ids(n), "genero": g, "busca_ayuda": y})
    elif name == "correlation":
        d = Design(title="Horas de sueño y bienestar", analysis="correlation", iv_name="sueno", dv_name="bienestar", iv_type="continuous")
        n = 80
        x = rng.normal(7, 1, n)
        df = pd.DataFrame({"id": _ids(n), "sueno": x.round(2), "bienestar": (20 + 2 * x + rng.normal(0, 3, n)).round(1)})
    elif name == "regression":
        d = Design(title="Predictores del burnout", analysis="regression", iv_type="continuous",
                   predictors=["carga", "apoyo", "autoeficacia"], dv_name="burnout")
        n = 120
        X = rng.normal(0, 1, (n, 3))
        y = 50 + 5 * X[:, 0] - 3 * X[:, 1] - 2 * X[:, 2] + rng.normal(0, 6, n)
        df = pd.DataFrame({"id": _ids(n), "carga": X[:, 0].round(2), "apoyo": X[:, 1].round(2), "autoeficacia": X[:, 2].round(2),
                           "burnout": y.round(1)})
    elif name == "logistic":
        d = Design(title="Predicción del abandono terapéutico", analysis="regression", dv_type="nominal", iv_type="continuous",
                   predictors=["alianza", "edad"], dv_name="abandono", event_rate=.3)
        n = 200
        al, age = rng.normal(0, 1, n), rng.normal(35, 10, n)
        p = 1 / (1 + np.exp(-(-1 - .9 * al + .02 * (age - 35))))
        df = pd.DataFrame({"id": _ids(n), "alianza": al.round(2), "edad": age.round(0), "abandono": (rng.random(n) < p).astype(int)})
    elif name == "ordinal":
        d = Design(title="Satisfacción con la terapia (ítem Likert)", analysis="regression", dv_type="ordinal", iv_type="continuous",
                   predictors=["alianza", "sesiones"], dv_name="satisfaccion", dv_levels=["1", "2", "3", "4", "5"])
        n = 150
        al, ses = rng.normal(0, 1, n), rng.poisson(10, n)
        lat = .9 * al + .05 * (ses - 10) + rng.logistic(0, 1, n)
        df = pd.DataFrame({"id": _ids(n), "alianza": al.round(2), "sesiones": ses,
                           "satisfaccion": np.searchsorted([-2, -.8, .6, 2], lat) + 1})
    elif name == "mediation":
        d = Design(title="Estrés, rumiación y depresión", question="¿La rumiación media la relación entre estrés y depresión?",
                   analysis="mediation", iv_type="continuous", iv_name="estres", mediator="rumiacion", dv_name="depresion")
        n = 120
        x = rng.normal(0, 1, n)
        m = 0.5 * x + rng.normal(0, 1, n)
        y = 0.4 * m + 0.2 * x + rng.normal(0, 1, n)
        df = pd.DataFrame({"id": _ids(n), "estres": x.round(2), "rumiacion": m.round(2), "depresion": y.round(2)})
    elif name == "moderation":
        d = Design(title="Estrés, apoyo social y ansiedad", question="¿Amortigua el apoyo social el efecto del estrés sobre la ansiedad?",
                   analysis="moderation", iv_type="continuous", iv_name="estres", moderator="apoyo", dv_name="ansiedad",
                   effect_label="small")
        n = 150
        x = rng.normal(20, 5, n)
        w = rng.normal(30, 6, n)
        y = 10 + 0.6 * (x - 20) - 0.15 * (w - 30) - 0.03 * (x - 20) * (w - 30) + rng.normal(0, 3, n)
        df = pd.DataFrame({"id": _ids(n), "estres": x.round(1), "apoyo": w.round(1), "ansiedad": y.round(1)})
    elif name == "reliability":
        items = [f"bien{i}" for i in range(1, 7)]
        d = Design(title="Fiabilidad de una escala de bienestar", question="¿Es fiable la escala de bienestar de 6 ítems en esta muestra?",
                   analysis="reliability", dv_name="bienestar", items=items, reverse_items=["bien3", "bien6"],
                   scale_min=1, scale_max=5)
        n = 180
        f = rng.normal(0, 1, n)
        lam = np.array([.80, .75, .70, .70, .65, .55])
        z = f[:, None] * lam + rng.normal(0, 1, (n, 6)) * np.sqrt(1 - lam ** 2)
        x = np.clip(np.round(3 + 1.1 * z), 1, 5).astype(int)
        x[:, [2, 5]] = 6 - x[:, [2, 5]]          # reverse-keyed items as answered
        df = pd.DataFrame({"id": _ids(n), **{it: x[:, j] for j, it in enumerate(items)}})
    elif name == "kappa":
        cats = ["ansiedad", "depresion", "otro"]
        d = Design(title="Acuerdo diagnóstico entre dos psicólogas", question="¿Coinciden dos psicólogas al clasificar las entrevistas clínicas?",
                   analysis="agreement", dv_type="nominal", dv_name="diagnostico", dv_levels=cats, raters=["psicologa_a", "psicologa_b"])
        n = 90
        true = rng.choice(3, n, p=[.40, .35, .25])
        r1 = np.where(rng.random(n) < .85, true, rng.choice(3, n))
        r2 = np.where(rng.random(n) < .80, true, rng.choice(3, n))
        df = pd.DataFrame({"id": _ids(n), "psicologa_a": [cats[i] for i in r1], "psicologa_b": [cats[i] for i in r2]})
    elif name == "icc":
        raters = ["juez1", "juez2", "juez3"]
        d = Design(title="Fiabilidad interjueces de la escala de habilidades terapéuticas",
                   question="¿Puntúan de forma concordante tres jueces las grabaciones de sesiones (0–10)?",
                   analysis="agreement", dv_type="continuous", dv_name="habilidades", raters=raters)
        n = 40
        true = rng.normal(6, 1.5, n)
        bias = np.array([0.0, 0.3, -0.4])
        x = np.clip(true[:, None] + bias + rng.normal(0, .7, (n, 3)), 0, 10).round(1)
        df = pd.DataFrame({"id": _ids(n), **{r: x[:, j] for j, r in enumerate(raters)}})
    elif name == "multilevel":
        d = Design(title="Horas de estudio y rendimiento en matemáticas (alumnado anidado en clases)",
                   question="¿Predicen las horas de estudio y el tamaño de la clase el rendimiento, teniendo en cuenta que el alumnado está agrupado en clases?",
                   analysis="multilevel", dv_name="rendimiento", cluster="clase", predictors=["horas_estudio", "tamano_clase"],
                   random_slope="horas_estudio", cluster_size=20, icc_plan=0.15)
        J = 36
        sizes = rng.integers(14, 27, J)
        size_cl = rng.integers(18, 33, J)                  # level-2 predictor (class size)
        u0, u1 = rng.normal(0, 4.0, J), rng.normal(0, 0.6, J)
        rows = []
        for j in range(J):
            h = np.clip(rng.normal(5, 2, sizes[j]), 0, 12)
            yv = 62 + (2.0 + u1[j]) * (h - 5) - 0.35 * (size_cl[j] - 25) + u0[j] + rng.normal(0, 6, sizes[j])
            rows += [(f"C{j + 1:02d}", round(float(a), 1), int(size_cl[j]), round(float(b), 1)) for a, b in zip(h, yv)]
        df = pd.DataFrame(rows, columns=["clase", "horas_estudio", "tamano_clase", "rendimiento"])
        df.insert(0, "id", _ids(len(df)))
    elif name == "mcnemar":
        d = Design(title="Síntoma presente antes y después", analysis="compare", design="within", dv_type="nominal",
                   n_groups=2, levels=["antes", "despues"], dv_name="insomnio", iv_name="momento")
        n = 60
        a = (rng.random(n) < .6).astype(int)
        b = np.where(a == 1, (rng.random(n) < .5).astype(int), (rng.random(n) < .1).astype(int))
        df = pd.DataFrame({"id": _ids(n), "insomnio_antes": a, "insomnio_despues": b})
    elif name == "cochran":
        d = Design(title="Ítem resuelto en tres sesiones de entrenamiento",
                   question="¿Cambia la proporción de participantes que resuelven el ítem a lo largo de las sesiones?",
                   analysis="compare", design="within", dv_type="nominal", n_groups=3,
                   levels=["sesion1", "sesion2", "sesion3"], dv_name="resuelto", iv_name="sesion")
        n = 70
        skill = rng.normal(0, 1, n)
        cols = {f"resuelto_{lv}": (rng.random(n) < 1 / (1 + np.exp(-(1.5 * skill + c)))).astype(int)
                for lv, c in zip(d.levels, (-.8, 0.0, .9))}
        df = pd.DataFrame({"id": _ids(n), **cols})
    elif name == "equivalence":
        d = Design(title="Examen online frente a presencial",
                   question="¿Es la nota del examen online equivalente a la del presencial (diferencia menor que d = 0.4)?",
                   analysis="compare", design="between", n_groups=2, levels=["online", "presencial"],
                   dv_name="nota", iv_name="modalidad", effect_size=0.4, equivalence_bound=0.4)
        n = 150
        df = pd.DataFrame({"id": _ids(2 * n), "modalidad": ["online"] * n + ["presencial"] * n,
                           "nota": np.clip(np.r_[rng.normal(6.6, 1.5, n), rng.normal(6.7, 1.5, n)], 0, 10).round(1)})
    elif name == "partial":
        d = Design(title="Uso del móvil y sueño controlando el estrés",
                   question="¿Se relaciona el uso nocturno del móvil con la calidad del sueño al controlar el estrés y la edad?",
                   analysis="correlation", iv_name="uso_movil", dv_name="calidad_sueno", iv_type="continuous",
                   covariates=["estres", "edad"])
        n = 120
        edad = rng.uniform(18, 30, n)
        estres = rng.normal(20, 5, n)
        movil = 60 + 3 * (estres - 20) - 2 * (edad - 24) + rng.normal(0, 20, n)
        sueno = 12 - 0.25 * (estres - 20) - 0.02 * (movil - 60) + rng.normal(0, 2, n)
        df = pd.DataFrame({"id": _ids(n), "uso_movil": movil.round(0), "calidad_sueno": sueno.round(1),
                           "estres": estres.round(1), "edad": edad.round(0)})
    elif name == "onesample":
        d = Design(title="Ansiedad ante los exámenes frente a la norma",
                   question="¿Es la ansiedad ante los exámenes del alumnado de primer curso distinta de la media normativa (T = 50)?",
                   analysis="onesample", dv_name="ansiedad_T", test_value=50)
        n = 45
        df = pd.DataFrame({"id": _ids(n), "ansiedad_T": rng.normal(54, 10, n).round(0)})
    elif name == "goodness":
        d = Design(title="Estilos de apego en una muestra clínica",
                   question="¿Se distribuyen los estilos de apego de los pacientes como en la población general (60% seguro, 25% evitativo, 15% ansioso)?",
                   analysis="onesample", dv_type="nominal", dv_name="apego", dv_levels=["seguro", "evitativo", "ansioso"],
                   expected_props=[0.60, 0.25, 0.15])
        n = 120
        df = pd.DataFrame({"id": _ids(n), "apego": rng.choice(d.dv_levels, n, p=[.46, .32, .22])})
    else:
        raise KeyError(f"Unknown example '{name}'. Available: {', '.join(EXAMPLES)}")
    return d, df


EXAMPLES = ["ttest", "mannwhitney", "paired", "anova", "factorial", "ancova", "rm", "mixed", "chi2",
            "correlation", "regression", "logistic", "ordinal", "mediation", "moderation", "reliability", "kappa", "icc", "multilevel", "mcnemar", "cochran", "equivalence",
            "partial", "onesample", "goodness"]
