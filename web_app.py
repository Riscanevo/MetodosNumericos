#!/usr/bin/env python3
"""Interfaz web local para la suite de métodos numéricos."""

from __future__ import annotations

import json
import math
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable, List, Optional
from urllib.parse import urlparse

from exercise import (
    _cuadratura_gaussiana,
    _simpson_1_3_compuesto,
    _simpson_3_8_compuesto,
    _trapecio_compuesto,
    construir_funcion,
    derivada_numerica,
    formatear_polinomio,
    formatear_raiz,
    resolver_cuadratica,
)
from latex_report import expr_a_latex, generar_documento_latex

ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"
PORT = 8765


def _muestrear_curva(f: Callable[[float], float], x_min: float, x_max: float, pasos: int = 80) -> List[List[float]]:
    """Muestrea puntos (x, f(x)) finitos para graficar en SVG."""
    if x_max <= x_min:
        x_min, x_max = x_min - 1.0, x_max + 1.0
    puntos: List[List[float]] = []
    dx = (x_max - x_min) / pasos
    for i in range(pasos + 1):
        xv = x_min + i * dx
        try:
            yv = f(xv)
            if math.isfinite(yv) and abs(yv) < 1e9:
                puntos.append([xv, yv])
        except Exception:
            continue
    return puntos


def _error_relativo(ref: float, aprox: float) -> float:
    if abs(ref) > 1e-15:
        return abs((ref - aprox) / ref) * 100.0
    return abs(ref - aprox) * 100.0


def _n(val: float, dec: int = 8) -> str:
    """Formatea un número de forma limpia tipo cuaderno (sin ceros innecesarios)."""
    if not math.isfinite(val):
        return str(val)
    a = abs(val)
    if a != 0 and (a < 1e-5 or a >= 1e7):
        return f"{val:.6e}"
    s = f"{val:.{dec}f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def solver_punto_fijo(expr_f: str, expr_g: str, x0: float, tol: float, max_iter: int) -> dict:
    f, ef = construir_funcion(expr_f)
    g, eg = construir_funcion(expr_g)
    diagnostico = None
    try:
        dg_x0 = abs(derivada_numerica(g, x0))
        diagnostico = {
            "g_prima": dg_x0,
            "ok": dg_x0 < 1.0,
            "mensaje": (
                f"$|g'(x_0)| \\approx {_n(dg_x0, 6)} < 1$. Condición suficiente de convergencia local cumplida."
                if dg_x0 < 1.0
                else f"$|g'(x_0)| \\approx {_n(dg_x0, 6)} \\geq 1$. La sucesión podría divergir."
            ),
        }
    except Exception:
        pass

    x_actual = x0
    historial = []
    avisos = []
    convergencia = False

    for i in range(1, max_iter + 1):
        try:
            x_sig = g(x_actual)
            f_sig = f(x_sig)
        except OverflowError:
            avisos.append(f"Detención en iteración {i}: desbordamiento numérico.")
            break
        except Exception as e:
            avisos.append(f"Error matemático en iteración {i}: {e}")
            break

        if abs(x_sig) > 1e12:
            avisos.append(f"Detención en iteración {i}: la secuencia diverge (|x| > 10^12).")
            break

        error_rel = abs((x_sig - x_actual) / x_sig) * 100.0 if abs(x_sig) > 1e-15 else abs(x_sig - x_actual) * 100.0
        historial.append({
            "iter": i,
            "xi": x_actual,
            "xnext": x_sig,
            "fx": f_sig,
            "error": error_rel,
            "pasos": [
                f"Evaluamos: $x_{{{i}}} = g({_n(x_actual)}) = \\mathbf{{{_n(x_sig)}}}$",
                f"Comprobación: $f({_n(x_sig)}) = \\mathbf{{{_n(f_sig, 6)}}}$",
                f"Error relativo: $\\varepsilon_r = \\left|\\dfrac{{{_n(x_sig)} - {_n(x_actual)}}}{{{_n(x_sig)}}}\\right| \\times 100 = \\mathbf{{{_n(error_rel, 6)}\\%}}$",
            ],
        })
        x_actual = x_sig
        if error_rel <= tol or abs(f_sig) <= 1e-14:
            convergencia = True
            break
    else:
        avisos.append(f"Se alcanzó el límite de {max_iter} iteraciones sin cumplir la tolerancia.")

    raiz = historial[-1]["xnext"] if historial else None
    xs = [x0] + [r["xnext"] for r in historial]
    span = max(1.0, (max(xs) - min(xs)) * 0.4)
    curva = _muestrear_curva(f, min(xs) - span, max(xs) + span)

    return {
        "metodo": "punto_fijo",
        "titulo": "Método iterativo secuencial (punto fijo)",
        "expr_f": ef,
        "expr_g": eg,
        "latex_f": expr_a_latex(ef),
        "latex_g": expr_a_latex(eg),
        "latex_expr": rf"f(x) = {expr_a_latex(ef)} = 0 \quad \Rightarrow \quad x_{{i+1}} = {expr_a_latex(eg)}",
        "x0": x0,
        "tol": tol,
        "max_iter": max_iter,
        "diagnostico": diagnostico,
        "historial": historial,
        "convergencia": convergencia,
        "raiz": raiz,
        "error_final": historial[-1]["error"] if historial else None,
        "avisos": avisos,
        "grafica": {
            "tipo": "funcion",
            "curva": curva,
            "raiz": raiz,
            "iterados": [{"x": r["xnext"], "y": r["fx"], "iter": r["iter"]} for r in historial],
        },
        "columnas": ["Iter", "xᵢ", "xᵢ₊₁ = g(xᵢ)", "f(xᵢ₊₁)", "Error (%)"],
        "filas": [[r["iter"], r["xi"], r["xnext"], r["fx"], r["error"]] for r in historial],
    }


def solver_newton(expr_f: str, expr_df: str, x0: float, tol: float, max_iter: int) -> dict:
    f, ef = construir_funcion(expr_f)
    df: Optional[Callable[[float], float]]
    if expr_df.strip():
        df, edf = construir_funcion(expr_df)
    else:
        df, edf = None, "Derivada numérica central automática"

    x_actual = x0
    historial = []
    avisos = []
    convergencia = False

    for i in range(1, max_iter + 1):
        try:
            fx = f(x_actual)
            dfx = df(x_actual) if df is not None else derivada_numerica(f, x_actual)
        except Exception as e:
            avisos.append(f"Error al evaluar en x = {x_actual}: {e}")
            break

        if abs(dfx) < 1e-14:
            avisos.append(f"Iteración {i}: derivada ≈ 0. Se perturbó xᵢ (+1e-4).")
            x_actual += 1e-4
            dfx = df(x_actual) if df is not None else derivada_numerica(f, x_actual)
            if abs(dfx) < 1e-14:
                avisos.append("No fue posible salir del punto estacionario. Cambia x₀.")
                break

        x_sig = x_actual - (fx / dfx)
        if abs(x_sig) > 1e12:
            avisos.append(f"Detención en iteración {i}: divergencia (|x| > 10^12).")
            break

        error_rel = abs((x_sig - x_actual) / x_sig) * 100.0 if abs(x_sig) > 1e-15 else abs(x_sig - x_actual) * 100.0
        historial.append({
            "iter": i,
            "xi": x_actual,
            "fx": fx,
            "dfx": dfx,
            "xnext": x_sig,
            "error": error_rel,
            "pasos": [
                f"Evaluamos: $f({_n(x_actual)}) = \\mathbf{{{_n(fx)}}}$",
                f"Derivada: $f'({_n(x_actual)}) = \\mathbf{{{_n(dfx)}}}$",
                f"Fórmula de Newton: $x_{{{i}}} = {_n(x_actual)} - \\dfrac{{{_n(fx)}}}{{{_n(dfx)}}} = \\mathbf{{{_n(x_sig)}}}$",
                f"Error relativo: $\\varepsilon_r = \\left|\\dfrac{{{_n(x_sig)} - {_n(x_actual)}}}{{{_n(x_sig)}}}\\right| \\times 100 = \\mathbf{{{_n(error_rel, 6)}\\%}}$",
            ],
        })
        x_actual = x_sig
        if error_rel <= tol or abs(fx) <= 1e-14:
            convergencia = True
            break
    else:
        avisos.append(f"Se alcanzó el límite de {max_iter} iteraciones sin cumplir la tolerancia.")

    raiz = historial[-1]["xnext"] if historial else None
    xs = [x0] + [r["xnext"] for r in historial]
    span = max(1.0, (max(xs) - min(xs)) * 0.4)
    curva = _muestrear_curva(f, min(xs) - span, max(xs) + span)

    return {
        "metodo": "newton",
        "titulo": "Método de Newton-Raphson",
        "expr_f": ef,
        "expr_df": edf,
        "latex_f": expr_a_latex(ef),
        "latex_df": expr_a_latex(edf) if edf != "Derivada numérica central automática" else edf,
        "latex_expr": rf"f(x) = {expr_a_latex(ef)}",
        "x0": x0,
        "tol": tol,
        "max_iter": max_iter,
        "historial": historial,
        "convergencia": convergencia,
        "raiz": raiz,
        "error_final": historial[-1]["error"] if historial else None,
        "avisos": avisos,
        "grafica": {
            "tipo": "funcion",
            "curva": curva,
            "raiz": raiz,
            "iterados": [{"x": r["xi"], "y": r["fx"], "iter": r["iter"]} for r in historial],
        },
        "columnas": ["Iter", "xᵢ", "f(xᵢ)", "f'(xᵢ)", "xᵢ₊₁", "Error (%)"],
        "filas": [[r["iter"], r["xi"], r["fx"], r["dfx"], r["xnext"], r["error"]] for r in historial],
    }


def solver_bairstow(coefs: List[float], r0: float, s0: float, tol: float, max_iter: int) -> dict:
    coefs = list(coefs)
    while len(coefs) > 1 and abs(coefs[0]) < 1e-14:
        coefs.pop(0)

    grado_inicial = len(coefs) - 1
    if grado_inicial < 1:
        raise ValueError("El polinomio debe ser de grado 1 o superior.")

    polinomio = formatear_polinomio(coefs)
    a = list(reversed(coefs))
    n = grado_inicial
    r, s = float(r0), float(s0)
    raices: List[complex] = []
    etapas = []
    avisos = []
    etapa = 1

    while n >= 3:
        pol_actual = formatear_polinomio(list(reversed(a[: n + 1])))
        iters = []
        convergio = False
        for it in range(1, max_iter + 1):
            b = [0.0] * (n + 1)
            c = [0.0] * (n + 1)
            b[n] = a[n]
            b[n - 1] = a[n - 1] + r * b[n]
            for k in range(n - 2, -1, -1):
                b[k] = a[k] + r * b[k + 1] + s * b[k + 2]
            c[n] = b[n]
            c[n - 1] = b[n - 1] + r * c[n]
            for k in range(n - 2, 0, -1):
                c[k] = b[k] + r * c[k + 1] + s * c[k + 2]

            det = (c[2] ** 2) - (c[3] * c[1])
            if abs(det) < 1e-14:
                avisos.append(f"Etapa {etapa}, iter {it}: determinante ≈ 0. Se perturbó (r, s).")
                r += 0.1
                s -= 0.1
                continue

            dr = (-b[1] * c[2] + b[0] * c[3]) / det
            ds = (-c[2] * b[0] + c[1] * b[1]) / det
            r_nuevo = r + dr
            s_nuevo = s + ds
            err_r = abs(dr / r_nuevo) * 100.0 if abs(r_nuevo) > 1e-15 else abs(dr) * 100.0
            err_s = abs(ds / s_nuevo) * 100.0 if abs(s_nuevo) > 1e-15 else abs(ds) * 100.0
            iters.append({
                "iter": it,
                "b1": b[1],
                "b0": b[0],
                "c1": c[1],
                "c2": c[2],
                "c3": c[3],
                "det": det,
                "dr": dr,
                "ds": ds,
                "r": r_nuevo,
                "s": s_nuevo,
                "err_r": err_r,
                "err_s": err_s,
                "pasos": [
                    f"División sintética: $b_1 = \\mathbf{{{_n(b[1], 6)}}}$, &nbsp; $b_0 = \\mathbf{{{_n(b[0], 6)}}}$",
                    f"Coeficientes: $c_1 = {_n(c[1], 6)}$, &nbsp; $c_2 = {_n(c[2], 6)}$, &nbsp; $c_3 = {_n(c[3], 6)}$",
                    f"Determinante: $\\Delta = c_2^2 - c_3 \\cdot c_1 = \\mathbf{{{_n(det, 6)}}}$",
                    f"Incrementos: $\\Delta r = \\mathbf{{{_n(dr)}}}$, &nbsp; $\\Delta s = \\mathbf{{{_n(ds)}}}$",
                    f"Nuevos parámetros: $r = {_n(r_nuevo)}$ $(\\varepsilon_r = {_n(err_r, 4)}\\%)$, &nbsp; $s = {_n(s_nuevo)}$ $(\\varepsilon_s = {_n(err_s, 4)}\\%)$",
                ],
            })
            r, s = r_nuevo, s_nuevo
            if (err_r <= tol and err_s <= tol) or (abs(b[0]) < 1e-12 and abs(b[1]) < 1e-12):
                convergio = True
                break
        else:
            avisos.append(f"Etapa {etapa}: máximo de iteraciones. Se usó la mejor aproximación.")

        x1, x2 = resolver_cuadratica(r, s)
        raices.extend([x1, x2])
        etapas.append({
            "etapa": etapa,
            "grado": n,
            "polinomio": pol_actual,
            "latex_polinomio": expr_a_latex(pol_actual),
            "factor": f"$x^2 - ({_n(r, 6)})x - ({_n(s, 6)})$",
            "convergio": convergio,
            "iteraciones": iters,
            "raices": [formatear_raiz(x1), formatear_raiz(x2)],
        })
        a = b[2 : n + 1]
        n -= 2
        etapa += 1

    if n == 2:
        pol_f = formatear_polinomio([a[2], a[1], a[0]])
        x1, x2 = resolver_cuadratica(-a[1] / a[2], -a[0] / a[2])
        raices.extend([x1, x2])
        etapas.append({
            "etapa": "final",
            "grado": 2,
            "polinomio": pol_f,
            "latex_polinomio": expr_a_latex(pol_f),
            "factor": "Fórmula cuadrática",
            "convergio": True,
            "iteraciones": [],
            "raices": [formatear_raiz(x1), formatear_raiz(x2)],
        })
    elif n == 1:
        pol_f = formatear_polinomio([a[1], a[0]])
        x1 = complex(-a[0] / a[1], 0.0)
        raices.append(x1)
        etapas.append({
            "etapa": "final",
            "grado": 1,
            "polinomio": pol_f,
            "latex_polinomio": expr_a_latex(pol_f),
            "factor": "Despeje lineal",
            "convergio": True,
            "iteraciones": [],
            "raices": [formatear_raiz(x1)],
        })

    raices_txt = [formatear_raiz(z) for z in raices]
    return {
        "metodo": "bairstow",
        "titulo": "Método de Bairstow",
        "polinomio": polinomio,
        "latex_expr": rf"P(x) = {expr_a_latex(polinomio)}",
        "grado": grado_inicial,
        "r0": r0,
        "s0": s0,
        "tol": tol,
        "max_iter": max_iter,
        "etapas": etapas,
        "raices": raices_txt,
        "avisos": avisos,
        "grafica": {
            "tipo": "complejo",
            "raices": [{"re": z.real, "im": z.imag, "label": f"x{idx}"} for idx, z in enumerate(raices, 1)],
        },
        "columnas": ["Iter", "b₁", "b₀", "Δr", "Δs", "r", "s", "Err r (%)", "Err s (%)"],
        "filas": [
            [it["iter"], it["b1"], it["b0"], it["dr"], it["ds"], it["r"], it["s"], it["err_r"], it["err_s"]]
            for et in etapas
            for it in et["iteraciones"]
        ],
    }


def solver_diferenciacion(expr_f: str, x0: float, h: float) -> dict:
    if h <= 0:
        raise ValueError("El tamaño de paso h debe ser estrictamente mayor que 0.")

    f, ef = construir_funcion(expr_f)
    puntos = {}
    malla = []
    for k in range(-4, 5):
        xk = x0 + k * h
        fxk = f(xk)
        etiqueta = "$x_0$" if k == 0 else (f"$x_0 + {k}h$" if k > 0 else f"$x_0 - {abs(k)}h$")
        puntos[k] = (xk, fxk)
        malla.append({"k": k, "etiqueta": etiqueta, "xk": xk, "fxk": fxk})

    exacta = derivada_numerica(f, x0, h=1e-8)
    f_m4, f_m3, f_m2, f_m1 = puntos[-4][1], puntos[-3][1], puntos[-2][1], puntos[-1][1]
    f_0 = puntos[0][1]
    f_p1, f_p2, f_p3, f_p4 = puntos[1][1], puntos[2][1], puntos[3][1], puntos[4][1]

    df_prog_2 = (f_p1 - f_0) / h
    df_regr_2 = (f_0 - f_m1) / h

    df_3_cent = (f_p1 - f_m1) / (2.0 * h)
    df_3_prog = (-3.0 * f_0 + 4.0 * f_p1 - f_p2) / (2.0 * h)
    df_3_regr = (3.0 * f_0 - 4.0 * f_m1 + f_m2) / (2.0 * h)

    df_5_cent = (f_m2 - 8.0 * f_m1 + 8.0 * f_p1 - f_p2) / (12.0 * h)
    df_5_prog = (-25.0 * f_0 + 48.0 * f_p1 - 36.0 * f_p2 + 16.0 * f_p3 - 3.0 * f_p4) / (12.0 * h)
    df_5_regr = (25.0 * f_0 - 48.0 * f_m1 + 36.0 * f_m2 - 16.0 * f_m3 + 3.0 * f_m4) / (12.0 * h)

    catalogo = [
        ("Diferencia Progresiva (2 pts)", "O(h)", df_prog_2),
        ("Diferencia Regresiva (2 pts)", "O(h)", df_regr_2),
        ("3 Puntos · Centrada", "O(h²)", df_3_cent),
        ("3 Puntos · Extremo Progresiva", "O(h²)", df_3_prog),
        ("3 Puntos · Extremo Regresiva", "O(h²)", df_3_regr),
        ("5 Puntos · Centrada", "O(h⁴)", df_5_cent),
        ("5 Puntos · Extremo Progresiva", "O(h⁴)", df_5_prog),
        ("5 Puntos · Extremo Regresiva", "O(h⁴)", df_5_regr),
    ]

    resultados = [
        {"nombre": nombre, "orden": orden, "valor": val, "error": _error_relativo(exacta, val)}
        for nombre, orden, val in catalogo
    ]
    mejor = min(resultados, key=lambda r: r["error"])

    grupos = [
        {
            "titulo": "1) Fórmulas de diferencia (2 puntos)",
            "formulas": resultados[0:2],
            "pasos": [
                f"<strong>Progresiva $O(h)$:</strong> $f'(x_0) \\approx \\dfrac{{f(x_0 + h) - f(x_0)}}{{h}} = \\dfrac{{{_n(f_p1)} - {_n(f_0)}}}{{{_n(h)}}} = \\mathbf{{{_n(df_prog_2, 10)}}}$ &nbsp; $(\\varepsilon = {_n(resultados[0]['error'], 6)}\\%)$",
                f"<strong>Regresiva $O(h)$:</strong> $f'(x_0) \\approx \\dfrac{{f(x_0) - f(x_0 - h)}}{{h}} = \\dfrac{{{_n(f_0)} - {_n(f_m1)}}}{{{_n(h)}}} = \\mathbf{{{_n(df_regr_2, 10)}}}$ &nbsp; $(\\varepsilon = {_n(resultados[1]['error'], 6)}\\%)$",
            ],
        },
        {
            "titulo": "2) Fórmulas de 3 puntos",
            "formulas": resultados[2:5],
            "pasos": [
                f"<strong>Centrada $O(h^2)$:</strong> $f'(x_0) \\approx \\dfrac{{f(x_0+h) - f(x_0-h)}}{{2h}} = \\dfrac{{{_n(f_p1)} - {_n(f_m1)}}}{{{_n(2*h)}}} = \\mathbf{{{_n(df_3_cent, 10)}}}$ &nbsp; $(\\varepsilon = {_n(resultados[2]['error'], 6)}\\%)$",
                f"<strong>Extremo Progresiva $O(h^2)$:</strong> $f'(x_0) \\approx \\dfrac{{-3f(x_0) + 4f(x_0+h) - f(x_0+2h)}}{{2h}} = \\dfrac{{-3({_n(f_0)}) + 4({_n(f_p1)}) - ({_n(f_p2)})}}{{{_n(2*h)}}} = \\mathbf{{{_n(df_3_prog, 10)}}}$ &nbsp; $(\\varepsilon = {_n(resultados[3]['error'], 6)}\\%)$",
                f"<strong>Extremo Regresiva $O(h^2)$:</strong> $f'(x_0) \\approx \\dfrac{{3f(x_0) - 4f(x_0-h) + f(x_0-2h)}}{{2h}} = \\dfrac{{3({_n(f_0)}) - 4({_n(f_m1)}) + ({_n(f_m2)})}}{{{_n(2*h)}}} = \\mathbf{{{_n(df_3_regr, 10)}}}$ &nbsp; $(\\varepsilon = {_n(resultados[4]['error'], 6)}\\%)$",
            ],
        },
        {
            "titulo": "3) Fórmulas de 5 puntos",
            "formulas": resultados[5:8],
            "pasos": [
                f"<strong>Centrada $O(h^4)$:</strong> $f'(x_0) \\approx \\dfrac{{f(x_0-2h) - 8f(x_0-h) + 8f(x_0+h) - f(x_0+2h)}}{{12h}} = \\dfrac{{{_n(f_m2)} - 8({_n(f_m1)}) + 8({_n(f_p1)}) - ({_n(f_p2)})}}{{{_n(12*h)}}} = \\mathbf{{{_n(df_5_cent, 10)}}}$ &nbsp; $(\\varepsilon = {_n(resultados[5]['error'], 6)}\\%)$",
                f"<strong>Extremo Progresiva $O(h^4)$:</strong> $f'(x_0) \\approx \\dfrac{{-25f(x_0) + 48f(x_0+h) - 36f(x_0+2h) + 16f(x_0+3h) - 3f(x_0+4h)}}{{12h}} = \\mathbf{{{_n(df_5_prog, 10)}}}$ &nbsp; $(\\varepsilon = {_n(resultados[6]['error'], 6)}\\%)$",
                f"<strong>Extremo Regresiva $O(h^4)$:</strong> $f'(x_0) \\approx \\dfrac{{25f(x_0) - 48f(x_0-h) + 36f(x_0-2h) - 16f(x_0-3h) + 3f(x_0-4h)}}{{12h}} = \\mathbf{{{_n(df_5_regr, 10)}}}$ &nbsp; $(\\varepsilon = {_n(resultados[7]['error'], 6)}\\%)$",
            ],
        },
    ]

    curva = _muestrear_curva(f, x0 - 4.0 * h, x0 + 4.0 * h)
    return {
        "metodo": "diferenciacion",
        "titulo": "Diferenciación numérica (2, 3 y 5 puntos)",
        "expr_f": ef,
        "latex_f": expr_a_latex(ef),
        "latex_expr": rf"f(x) = {expr_a_latex(ef)}, \quad x_0 = {x0}, \quad h = {h}",
        "x0": x0,
        "h": h,
        "exacta": exacta,
        "mejor": mejor,
        "malla": malla,
        "grupos": grupos,
        "avisos": [],
        "grafica": {
            "tipo": "diferenciacion",
            "curva": curva,
            "x0": x0,
            "fx0": f_0,
            "pendiente": exacta,
            "h": h,
            "malla": [[p["xk"], p["fxk"]] for p in malla],
        },
        "columnas": ["Método / Fórmula", "Orden", "Aproximación f'(x₀)", "Error Rel. (%)"],
        "filas": [[r["nombre"], r["orden"], r["valor"], r["error"]] for r in resultados],
    }


def solver_integracion(
    expr_f: str,
    a: float,
    b: float,
    n_trap: int,
    n_simp: int,
    niveles_romberg: int,
) -> dict:
    if n_trap < 1:
        raise ValueError("El número de subintervalos para Trapecio debe ser >= 1.")
    if n_simp < 2:
        raise ValueError("El número de subintervalos para Simpson debe ser >= 2.")
    if niveles_romberg < 2 or niveles_romberg > 10:
        raise ValueError("Los niveles de Romberg deben estar entre 2 y 10.")

    f, ef = construir_funcion(expr_f)
    _ = f(a)
    _ = f(b)
    _ = f((a + b) / 2.0)

    # Referencia de alta precisión (Romberg orden 9 -> 256 subintervalos)
    r_ref = [[0.0] * 9 for _ in range(9)]
    for i in range(9):
        r_ref[i][0] = _trapecio_compuesto(f, a, b, 2 ** i)
        for j in range(1, i + 1):
            factor = 4 ** j
            r_ref[i][j] = (factor * r_ref[i][j - 1] - r_ref[i - 1][j - 1]) / (factor - 1)
    valor_ref = r_ref[8][8]

    avisos = []

    # 1. Trapecio
    fa, fb = f(a), f(b)
    trap_simple = ((b - a) / 2.0) * (fa + fb)
    trap_comp = _trapecio_compuesto(f, a, b, n_trap)
    h_trap = (b - a) / n_trap

    # 2. Simpson
    if n_simp % 2 != 0:
        n_simp_13 = n_simp + 1
        avisos.append(f"Simpson 1/3 requiere n par. Se ajustó automáticamente n = {n_simp} → n = {n_simp_13}.")
    else:
        n_simp_13 = n_simp

    n_simp_38 = n_simp if n_simp % 3 == 0 else n_simp + (3 - n_simp % 3)
    if n_simp_38 != n_simp:
        avisos.append(f"Simpson 3/8 requiere n múltiplo de 3. Se ajustó n = {n_simp} → n = {n_simp_38}.")

    f_mid = f((a + b) / 2.0)
    simp_13_simple = ((b - a) / 6.0) * (fa + 4.0 * f_mid + fb)
    simp_13_comp = _simpson_1_3_compuesto(f, a, b, n_simp_13)
    simp_38_comp = _simpson_3_8_compuesto(f, a, b, n_simp_38)

    # 3. Romberg
    matriz_r = [[0.0] * niveles_romberg for _ in range(niveles_romberg)]
    for i in range(niveles_romberg):
        matriz_r[i][0] = _trapecio_compuesto(f, a, b, 2 ** i)
        for j in range(1, i + 1):
            factor = 4 ** j
            matriz_r[i][j] = (factor * matriz_r[i][j - 1] - matriz_r[i - 1][j - 1]) / (factor - 1)
    romberg_final = matriz_r[niveles_romberg - 1][niveles_romberg - 1]

    romberg_tabla = {
        "niveles": niveles_romberg,
        "encabezados": [f"O(h^{2 * (j + 1)})" for j in range(niveles_romberg)],
        "filas": [
            {"n": 2 ** i, "valores": [matriz_r[i][j] for j in range(i + 1)]}
            for i in range(niveles_romberg)
        ],
    }

    # 4. Cuadratura Gaussiana
    gauss_2_val, det_g2 = _cuadratura_gaussiana(f, a, b, 2)
    gauss_3_val, det_g3 = _cuadratura_gaussiana(f, a, b, 3)

    gauss_2 = {
        "valor": gauss_2_val,
        "error": _error_relativo(valor_ref, gauss_2_val),
        "detalle": [{"t": ti, "w": wi, "x": xi, "fx": fxi} for ti, wi, xi, fxi in det_g2],
    }
    gauss_3 = {
        "valor": gauss_3_val,
        "error": _error_relativo(valor_ref, gauss_3_val),
        "detalle": [{"t": ti, "w": wi, "x": xi, "fx": fxi} for ti, wi, xi, fxi in det_g3],
    }

    catalogo = [
        ("Trapecio Simple (n=1)", trap_simple),
        (f"Trapecio Compuesto (n={n_trap})", trap_comp),
        ("Simpson 1/3 Simple (n=2)", simp_13_simple),
        (f"Simpson 1/3 Compuesto (n={n_simp_13})", simp_13_comp),
        (f"Simpson 3/8 Compuesto (n={n_simp_38})", simp_38_comp),
        (f"Integración de Romberg (k={niveles_romberg})", romberg_final),
        ("Cuadratura Gaussiana (2 pts)", gauss_2_val),
        ("Cuadratura Gaussiana (3 pts)", gauss_3_val),
    ]
    comparativa = [
        {"nombre": nombre, "valor": val, "error": _error_relativo(valor_ref, val)}
        for nombre, val in catalogo
    ]
    mejor = min(comparativa, key=lambda r: r["error"])

    mitad = (b - a) / 2.0
    centro = (a + b) / 2.0

    secciones = [
        {
            "titulo": "1) Método del Trapecio (Simple y Compuesto)",
            "pasos": [
                f"<strong>Trapecio Simple $(n=1)$:</strong> $I \\approx \\dfrac{{b-a}}{{2}} \\left[f(a)+f(b)\\right] = \\dfrac{{{_n(b-a)}}}{{2}} \\left[{_n(fa, 6)} + {_n(fb, 6)}\\right] = \\mathbf{{{_n(trap_simple, 10)}}}$ &nbsp; $(\\varepsilon = {_n(comparativa[0]['error'], 6)}\\%)$",
                f"<strong>Trapecio Compuesto $(n={n_trap},\\, h={_n(h_trap, 6)})$:</strong> $I \\approx \\dfrac{{h}}{{2}} \\left[f(x_0) + 2\\sum_{{i=1}}^{{n-1}} f(x_i) + f(x_n)\\right] = \\mathbf{{{_n(trap_comp, 10)}}}$ &nbsp; $(\\varepsilon = {_n(comparativa[1]['error'], 6)}\\%)$",
            ],
        },
        {
            "titulo": "2) Reglas de Simpson (1/3 y 3/8)",
            "pasos": [
                f"<strong>Simpson 1/3 Simple $(n=2)$:</strong> $I \\approx \\dfrac{{b-a}}{{6}} \\left[f(a) + 4f\\!\\left(\\dfrac{{a+b}}{{2}}\\right) + f(b)\\right] = \\dfrac{{{_n(b-a)}}}{{6}} \\left[{_n(fa, 6)} + 4({_n(f_mid, 6)}) + {_n(fb, 6)}\\right] = \\mathbf{{{_n(simp_13_simple, 10)}}}$ &nbsp; $(\\varepsilon = {_n(comparativa[2]['error'], 6)}\\%)$",
                f"<strong>Simpson 1/3 Compuesto $(n={n_simp_13})$:</strong> $I \\approx \\dfrac{{h}}{{3}} \\left[f(x_0) + 4\\sum f_{{\\text{{impar}}}} + 2\\sum f_{{\\text{{par}}}} + f(x_n)\\right] = \\mathbf{{{_n(simp_13_comp, 10)}}}$ &nbsp; $(\\varepsilon = {_n(comparativa[3]['error'], 6)}\\%)$",
                f"<strong>Simpson 3/8 Compuesto $(n={n_simp_38})$:</strong> $I \\approx \\dfrac{{3h}}{{8}} \\left[f(x_0) + 3\\sum f_{{\\text{{no múlt. 3}}}} + 2\\sum f_{{\\text{{múlt. 3}}}} + f(x_n)\\right] = \\mathbf{{{_n(simp_38_comp, 10)}}}$ &nbsp; $(\\varepsilon = {_n(comparativa[4]['error'], 6)}\\%)$",
            ],
        },
        {
            "titulo": f"3) Extrapolación de Romberg ($k={niveles_romberg}$ niveles)",
            "pasos": [
                "Nivel inicial $R_{i,0}$ obtenido con Trapecio Compuesto para $n = 1, 2, 4, \\ldots$ subintervalos.",
                "Extrapolación de Richardson: $R_{i,j} = \\dfrac{4^j \\cdot R_{i,j-1} - R_{i-1,j-1}}{4^j - 1}$",
                f"Mejor aproximación: $R_{{{niveles_romberg-1},{niveles_romberg-1}}} = \\mathbf{{{_n(romberg_final, 10)}}}$ &nbsp; $(\\varepsilon = {_n(comparativa[5]['error'], 6)}\\%)$",
            ],
        },
        {
            "titulo": "4) Cuadratura Gaussiana (Gauss-Legendre 2 y 3 puntos)",
            "pasos": [
                f"<strong>Cambio de variable:</strong> $x = \\dfrac{{b-a}}{{2}} \\cdot t + \\dfrac{{a+b}}{{2}} = {_n(mitad, 6)} \\cdot t + {_n(centro, 6)},\\quad dx = {_n(mitad, 6)}\\,dt$",
                f"<strong>Gauss 2 puntos:</strong> $I \\approx \\dfrac{{b-a}}{{2}} \\sum_{{i=1}}^{{2}} w_i \\cdot f(x_i) = \\mathbf{{{_n(gauss_2_val, 10)}}}$ &nbsp; $(\\varepsilon = {_n(gauss_2['error'], 6)}\\%)$",
                f"<strong>Gauss 3 puntos:</strong> $I \\approx \\dfrac{{b-a}}{{2}} \\sum_{{i=1}}^{{3}} w_i \\cdot f(x_i) = \\mathbf{{{_n(gauss_3_val, 10)}}}$ &nbsp; $(\\varepsilon = {_n(gauss_3['error'], 6)}\\%)$",
            ],
        },
    ]

    x_lo, x_hi = min(a, b), max(a, b)
    margen = max(0.25, (x_hi - x_lo) * 0.15)
    curva = _muestrear_curva(f, x_lo - margen, x_hi + margen)
    nodos_trap = [[a + i * h_trap, f(a + i * h_trap)] for i in range(n_trap + 1)]

    return {
        "metodo": "integracion",
        "titulo": "Integración numérica (Trapecio, Simpson, Romberg y Gauss)",
        "expr_f": ef,
        "latex_expr": rf"\int_{{{a}}}^{{{b}}} \left({expr_a_latex(ef)}\right)\,dx",
        "a": a,
        "b": b,
        "n_trap": n_trap,
        "n_simp": n_simp,
        "niveles_romberg": niveles_romberg,
        "valor_ref": valor_ref,
        "romberg_final": romberg_final,
        "mejor": mejor,
        "secciones": secciones,
        "romberg_tabla": romberg_tabla,
        "gauss_2": gauss_2,
        "gauss_3": gauss_3,
        "avisos": avisos,
        "grafica": {
            "tipo": "integracion",
            "curva": curva,
            "a": a,
            "b": b,
            "nodos_trap": nodos_trap,
            "nodos_gauss3": [[d["x"], d["fx"]] for d in gauss_3["detalle"]],
        },
        "columnas": ["Método Numérico", "Integral Aproximada", "Error Rel. (%)"],
        "filas": [[r["nombre"], r["valor"], r["error"]] for r in comparativa],
    }


def ejecutar(payload: dict) -> dict:
    metodo = payload.get("metodo")
    if metodo == "punto_fijo":
        return solver_punto_fijo(
            str(payload["expr_f"]),
            str(payload["expr_g"]),
            float(payload["x0"]),
            float(payload["tol"]),
            int(payload["max_iter"]),
        )
    if metodo == "newton":
        return solver_newton(
            str(payload["expr_f"]),
            str(payload.get("expr_df") or ""),
            float(payload["x0"]),
            float(payload["tol"]),
            int(payload["max_iter"]),
        )
    if metodo == "bairstow":
        coefs_raw = payload.get("coefs", "")
        if isinstance(coefs_raw, str):
            partes = [p.strip() for p in coefs_raw.replace(";", " ").replace(",", " ").split() if p.strip()]
            coefs = [float(p) for p in partes]
        else:
            coefs = [float(c) for c in coefs_raw]
        return solver_bairstow(
            coefs,
            float(payload["r0"]),
            float(payload["s0"]),
            float(payload["tol"]),
            int(payload["max_iter"]),
        )
    if metodo == "diferenciacion":
        return solver_diferenciacion(
            str(payload["expr_f"]),
            float(payload["x0"]),
            float(payload["h"]),
        )
    if metodo == "integracion":
        return solver_integracion(
            str(payload["expr_f"]),
            float(payload["a"]),
            float(payload["b"]),
            int(payload["n_trap"]),
            int(payload["n_simp"]),
            int(payload["niveles_romberg"]),
        )
    raise ValueError("Método no reconocido. Usa punto_fijo, newton, bairstow, diferenciacion o integracion.")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        print(f"[web] {self.address_string()} {fmt % args}")

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            archivo = WEB_DIR / "index.html"
            self._send(200, archivo.read_bytes(), "text/html; charset=utf-8")
            return
        self._send(404, b"No encontrado", "text/plain; charset=utf-8")

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path not in ("/api/calcular", "/api/exportar_latex"):
            self._send(404, json.dumps({"ok": False, "error": "Ruta no encontrada"}).encode(), "application/json")
            return
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
            if path == "/api/calcular":
                resultado = ejecutar(payload)
                cuerpo = json.dumps({"ok": True, "resultado": resultado}, ensure_ascii=False).encode("utf-8")
                self._send(200, cuerpo, "application/json; charset=utf-8")
                return

            resultado = payload.get("resultado") or ejecutar(payload)
            tex = generar_documento_latex(resultado)
            nombre = f"reporte_{resultado.get('metodo', 'metodo')}.tex"
            cuerpo = json.dumps(
                {"ok": True, "latex": tex, "filename": nombre},
                ensure_ascii=False,
            ).encode("utf-8")
            self._send(200, cuerpo, "application/json; charset=utf-8")
        except Exception as e:
            cuerpo = json.dumps(
                {"ok": False, "error": str(e), "detalle": traceback.format_exc()},
                ensure_ascii=False,
            ).encode("utf-8")
            self._send(400, cuerpo, "application/json; charset=utf-8")


def main() -> None:
    servidor = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    url = f"http://127.0.0.1:{PORT}"
    print("=" * 60)
    print("  Interfaz WEB de Métodos Numéricos")
    print(f"  Ábrela en el navegador: {url}")
    print("  Ctrl+C para detener.")
    print("=" * 60)
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        print("\nServidor detenido.")
        servidor.server_close()


if __name__ == "__main__":
    main()
