"""Generador de reportes LaTeX paso a paso usando PyLaTeX."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any, Dict, List


def _asegurar_pylatex() -> None:
    """Importa pylatex y, si no está en el entorno activo, intenta usar .venv local."""
    try:
        import pylatex  # noqa: F401
        return
    except ImportError:
        venv_root = Path(__file__).resolve().parent / ".venv"
        for pattern in ("lib/python*/site-packages", "lib64/python*/site-packages"):
            for site_pkg in sorted(venv_root.glob(pattern)):
                if str(site_pkg) not in sys.path:
                    sys.path.insert(0, str(site_pkg))
        import pylatex  # noqa: F401


_asegurar_pylatex()

from pylatex import Command, Document, Math, NoEscape, Package, Section, Subsection, Tabular
from pylatex.utils import escape_latex


def _fmt_num(val: Any) -> str:
    """Formatea números reales para tablas y expresiones LaTeX."""
    if not isinstance(val, (int, float)):
        return str(val)
    if isinstance(val, int):
        return str(val)
    a = abs(val)
    if a != 0 and (a < 1e-4 or a >= 1e6):
        return f"{val:.4e}"
    return f"{val:.8f}".rstrip("0").rstrip(".") or "0"


def expr_a_latex(expr: str) -> str:
    """Convierte una expresión matemática normalizada en Python a sintaxis LaTeX legible."""
    if not expr:
        return ""
    s = expr.strip()
    s = re.sub(r"\bexp\(([^()]+)\)", r"e^{\1}", s)
    s = re.sub(r"\bsqrt\(([^()]+)\)", r"\\sqrt{\1}", s)
    for fn in ("sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "log10", "log"):
        rep = r"\\ln" if fn == "log" else (r"\\log_{10}" if fn == "log10" else rf"\\{fn}")
        s = re.sub(rf"\b{fn}\b", rep, s)
    s = s.replace("**", "^")
    s = re.sub(r"\^([a-zA-Z0-9\-\.]+)", r"^{\1}", s)
    s = s.replace("*", r" \cdot ")
    s = re.sub(r"\bpi\b", r"\\pi", s)
    return s


def _agregar_tabla(doc: Document, columnas: List[str], filas: List[List[Any]]) -> None:
    """Inserta una tabla LaTeX centrada con formato booktabs."""
    if not filas:
        return
    spec = "c" + "r" * (len(columnas) - 1)
    with doc.create(Tabular(spec)) as tabla:
        tabla.add_hline()
        tabla.add_row([NoEscape(rf"\textbf{{{escape_latex(str(c))}}}") for c in columnas])
        tabla.add_hline()
        for fila in filas:
            celdas = [escape_latex(_fmt_num(v) if i > 0 else str(v)) for i, v in enumerate(fila)]
            tabla.add_row(celdas)
        tabla.add_hline()
    doc.append(NoEscape(r"\vspace{0.6em}"))


def _agregar_punto_fijo_o_newton(doc: Document, res: Dict[str, Any]) -> None:
    with doc.create(Section("Planteamiento")):
        doc.append(Math(data=[NoEscape(rf"f(x) = {expr_a_latex(res['expr_f'])} = 0")]))
        if res.get("expr_g"):
            doc.append(Math(data=[NoEscape(rf"x_{{i+1}} = g(x_i) = {expr_a_latex(res['expr_g'])}")]))
        if res.get("expr_df"):
            doc.append(Math(data=[NoEscape(rf"f'(x) = {expr_a_latex(res['expr_df'])}")]))
        doc.append(f"Valor inicial: x_0 = {_fmt_num(res.get('x0'))}, tolerancia = {_fmt_num(res.get('tol'))}%, ")
        doc.append(f"máximo de iteraciones = {res.get('max_iter')}.")
        if res.get("diagnostico"):
            doc.append(NoEscape(r"\par\medskip "))
            doc.append(res["diagnostico"]["mensaje"])

    with doc.create(Section("Tabla de iteraciones y resultado")):
        _agregar_tabla(doc, res["columnas"], res["filas"])
        if res.get("raiz") is not None:
            estado = "Convergencia alcanzada" if res.get("convergencia") else "Sin convergencia plena"
            doc.append(Math(data=[NoEscape(rf"x \approx {_fmt_num(res['raiz'])}")]))
            doc.append(f"{estado} (error relativo final: {_fmt_num(res.get('error_final'))}%).")


def _agregar_bairstow(doc: Document, res: Dict[str, Any]) -> None:
    with doc.create(Section("Planteamiento")):
        doc.append(Math(data=[NoEscape(rf"P(x) = {expr_a_latex(res['polinomio'])}")]))
        doc.append(
            f"Grado inicial n = {res.get('grado')}, semillas r_0 = {_fmt_num(res.get('r0'))}, "
            f"s_0 = {_fmt_num(res.get('s0'))}, tolerancia = {_fmt_num(res.get('tol'))}%."
        )

    with doc.create(Section("Etapas de deflación")):
        for et in res.get("etapas", []):
            with doc.create(Subsection(f"Etapa {et['etapa']} (grado {et['grado']})")):
                doc.append(Math(data=[NoEscape(rf"P(x) = {expr_a_latex(str(et['polinomio']))}")]))
                doc.append(f"Factor / método: {et['factor']}.")
                if et.get("iteraciones"):
                    cols = ["Iter", "b1", "b0", "dr", "ds", "r", "s", "Err r (%)", "Err s (%)"]
                    rows = [
                        [it["iter"], it["b1"], it["b0"], it["dr"], it["ds"], it["r"], it["s"], it["err_r"], it["err_s"]]
                        for it in et["iteraciones"]
                    ]
                    doc.append(NoEscape(r"\par\medskip"))
                    _agregar_tabla(doc, cols, rows)
                doc.append(NoEscape(r"\par Raíces extraídas: "))
                doc.append(", ".join(et.get("raices", [])))

    with doc.create(Section("Resumen de raíces")):
        for idx, r_txt in enumerate(res.get("raices", []), 1):
            doc.append(Math(data=[NoEscape(rf"x_{{{idx}}} = {escape_latex(r_txt)}")]))


def _agregar_diferenciacion(doc: Document, res: Dict[str, Any]) -> None:
    with doc.create(Section("Planteamiento y malla de evaluación")):
        doc.append(Math(data=[NoEscape(rf"f(x) = {expr_a_latex(res['expr_f'])}, \quad x_0 = {_fmt_num(res['x0'])}, \quad h = {_fmt_num(res['h'])}")]))
        malla_rows = [[p["etiqueta"], p["xk"], p["fxk"]] for p in res.get("malla", [])]
        _agregar_tabla(doc, ["Indice", "x_k", "f(x_k)"], malla_rows)

    with doc.create(Section("Fórmulas de diferencias finitas")):
        for grp in res.get("grupos", []):
            with doc.create(Subsection(grp["titulo"])):
                for item in grp.get("formulas", []):
                    doc.append(Math(data=[NoEscape(rf"\text{{{escape_latex(item['nombre'])}}}: \quad f'(x_0) \approx {_fmt_num(item['valor'])} \quad (\text{{Error: }} {_fmt_num(item['error'])}\%)")]))

    with doc.create(Section("Tabla comparativa")):
        _agregar_tabla(doc, res["columnas"], res["filas"])
        doc.append(Math(data=[NoEscape(rf"f'({_fmt_num(res['x0'])}) \approx {_fmt_num(res['exacta'])} \quad (\text{{Referencia}})")]))


def _agregar_integracion(doc: Document, res: Dict[str, Any]) -> None:
    with doc.create(Section("Planteamiento")):
        doc.append(
            Math(data=[NoEscape(rf"I = \int_{{{_fmt_num(res['a'])}}}^{{{_fmt_num(res['b'])}}} \left({expr_a_latex(res['expr_f'])}\right)\,dx")])
        )
        doc.append(
            f"Subintervalos: Trapecio n = {res.get('n_trap')}, Simpson n = {res.get('n_simp')}, "
            f"niveles Romberg k = {res.get('niveles_romberg')}."
        )

    romb = res.get("romberg_tabla", {})
    if romb.get("filas"):
        with doc.create(Section("Tabla triangular de Romberg")):
            cols = ["n"] + romb["encabezados"]
            filas = []
            for row in romb["filas"]:
                padded = list(row["valores"]) + [""] * (len(romb["encabezados"]) - len(row["valores"]))
                filas.append([row["n"]] + padded)
            _agregar_tabla(doc, cols, filas)

    with doc.create(Section("Cuadratura Gaussiana (Gauss-Legendre)")):
        for label, key in (("2 puntos", "gauss_2"), ("3 puntos", "gauss_3")):
            gdata = res.get(key)
            if not gdata:
                continue
            with doc.create(Subsection(f"Gauss-Legendre de {label}")):
                rows = [[idx, d["t"], d["w"], d["x"], d["fx"]] for idx, d in enumerate(gdata["detalle"], 1)]
                _agregar_tabla(doc, ["Nodo", "t_i", "w_i", "x_i", "f(x_i)"], rows)
                doc.append(Math(data=[NoEscape(rf"I_{{\text{{Gauss {label}}}}} \approx {_fmt_num(gdata['valor'])} \quad (\text{{Error: }} {_fmt_num(gdata['error'])}\%)")]))

    with doc.create(Section("Tabla comparativa de métodos")):
        _agregar_tabla(doc, res["columnas"], res["filas"])
        doc.append(Math(data=[NoEscape(rf"I_{{\text{{ref}}}} \approx {_fmt_num(res['valor_ref'])}")]))


def generar_documento_latex(resultado: Dict[str, Any]) -> str:
    """Genera un documento LaTeX completo con PyLaTeX a partir del diccionario de resultados."""
    doc = Document(documentclass="article", document_options=["11pt", "a4paper"])
    doc.packages.append(Package("geometry", options=["margin=2cm"]))
    doc.packages.append(Package("amsmath"))
    doc.packages.append(Package("amssymb"))
    doc.packages.append(Package("booktabs"))

    titulo = resultado.get("titulo", "Reporte de Métodos Numéricos")
    doc.preamble.append(Command("title", titulo))
    doc.preamble.append(Command("author", "Freddy Eduardo Riscanevo y Jean Pierre Diaz"))
    doc.preamble.append(Command("date", NoEscape(r"\today")))
    doc.append(NoEscape(r"\maketitle"))

    metodo = resultado.get("metodo")
    if metodo in ("punto_fijo", "newton"):
        _agregar_punto_fijo_o_newton(doc, resultado)
    elif metodo == "bairstow":
        _agregar_bairstow(doc, resultado)
    elif metodo == "diferenciacion":
        _agregar_diferenciacion(doc, resultado)
    elif metodo == "integracion":
        _agregar_integracion(doc, resultado)
    else:
        raise ValueError(f"Método no soportado para reporte LaTeX: {metodo}")

    return doc.dumps()
