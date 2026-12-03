import math
import cmath
import re
import sys
from typing import Callable, List, Tuple, Optional


# =====================================================================
# MÓDULO DE SEGURIDAD, SANITIZACIÓN Y VALIDACIÓN DE ENTRADAS
# =====================================================================

ENTORNO_MATEMATICO = {
    "x": 0.0,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "sinh": math.sinh,
    "cosh": math.cosh,
    "tanh": math.tanh,
    "exp": math.exp,
    "log": math.log,      # Logaritmo natural ln(x)
    "log10": math.log10,  # Logaritmo base 10
    "sqrt": math.sqrt,
    "abs": abs,
    "pi": math.pi,
    "e": math.e,
}


def normalizar_expresion(expr: str) -> str:
    """
    Corrige errores comunes de escritura matemática para evitar SyntaxError:
    - Reemplaza '^' por '**'
    - Traduce 'sen' -> 'sin' y 'ln' -> 'log'
    - Inserta '*' en multiplicaciones implícitas como '2x' o ')('
    """
    expr = expr.strip().lower()
    expr = expr.replace(",", ".")
    expr = expr.replace("^", "**")
    expr = re.sub(r"\bsen\b", "sin", expr)
    expr = re.sub(r"\bln\b", "log", expr)
    expr = re.sub(r"(\d)([a-z\(])", r"\1*\2", expr)
    expr = re.sub(r"(\))\s*([\da-z\(])", r"\1*\2", expr)
    expr = re.sub(r"\bx\s*\(", "x*(", expr)
    return expr


def construir_funcion(expr_raw: str) -> Tuple[Callable[[float], float], str]:
    """
    Construye una función evaluable segura a partir de texto y la valida.
    """
    expr_limpia = normalizar_expresion(expr_raw)
    codigo = compile(expr_limpia, "<expresion_usuario>", "eval")

    def f(x_val: float) -> float:
        entorno_local = ENTORNO_MATEMATICO.copy()
        entorno_local["x"] = float(x_val)
        resultado = eval(codigo, {"__builtins__": {}}, entorno_local)
        if isinstance(resultado, complex):
            raise ValueError(f"La evaluación en x = {x_val} produjo un número complejo: {resultado}")
        if math.isnan(resultado) or math.isinf(resultado):
            raise OverflowError(f"Desbordamiento o indeterminación matemática en x = {x_val}")
        return float(resultado)

    return f, expr_limpia


def derivada_numerica(f: Callable[[float], float], x: float, h: float = 1e-7) -> float:
    """
    Calcula f'(x) mediante diferencias finitas centrales con alta exactitud.
    """
    paso = max(h, abs(x) * h)
    return (f(x + paso) - f(x - paso)) / (2.0 * paso)


def leer_flotante(mensaje: str, por_defecto: Optional[float] = None) -> float:
    """Lee un número real de forma segura sin que el programa se rompa."""
    while True:
        try:
            sufijo = f" [{por_defecto}]: " if por_defecto is not None else ": "
            entrada = input(mensaje + sufijo).strip().replace(",", ".")
            if not entrada and por_defecto is not None:
                return float(por_defecto)
            return float(entrada)
        except ValueError:
            print("  [!] Entrada inválida. Por favor ingresa un número válido (ejemplo: 1.5 o -0.01).")


def leer_entero(mensaje: str, minimo: int = 1, por_defecto: Optional[int] = None) -> int:
    """Lee un número entero positivo validando el rango."""
    while True:
        try:
            sufijo = f" [{por_defecto}]: " if por_defecto is not None else ": "
            entrada = input(mensaje + sufijo).strip()
            if not entrada and por_defecto is not None:
                return por_defecto
            valor = int(entrada)
            if valor < minimo:
                print(f"  [!] El valor debe ser mayor o igual a {minimo}.")
                continue
            return valor
        except ValueError:
            print("  [!] Entrada inválida. Ingresa un número entero.")


def leer_funcion_interactiva(mensaje: str, valor_defecto: str) -> Tuple[Callable[[float], float], str]:
    """Solicita una expresión matemática y verifica que sea sintácticamente válida."""
    while True:
        entrada = input(f"{mensaje} [Por defecto: {valor_defecto}]: ").strip()
        if not entrada:
            entrada = valor_defecto
        try:
            f, expr_norm = construir_funcion(entrada)
            _ = f(1.2345)
            return f, expr_norm
        except ZeroDivisionError:
            return f, expr_norm
        except Exception as e:
            print(f"  [!] Error en la fórmula '{entrada}': {e}")
            print("      Usa 'x' como variable. Ejemplos válidos: exp(-x) - x, x^3 - 2*x - 5, cos(x) - x")


# =====================================================================
# 1. MÉTODO ITERATIVO SECUENCIAL (PUNTO FIJO)
# =====================================================================

def metodo_iterativo_secuencial(
    f: Callable[[float], float],
    g: Callable[[float], float],
    expr_f: str,
    expr_g: str,
    x0: float,
    tol: float = 1e-5,
    max_iter: int = 100
) -> None:
    print("\n" + "=" * 78)
    print(" 1. MÉTODO ITERATIVO SECUENCIAL (APROXIMACIONES SUCESIVAS / PUNTO FIJO)")
    print("=" * 78)
    print(f" • Ecuación original : f(x) = {expr_f} = 0")
    print(f" • Función iterativa : x_(i+1) = g(x_i) = {expr_g}")
    print(f" • Valor inicial     : x_0 = {x0}")
    print(f" • Tolerancia        : {tol}%  |  Máx. iteraciones: {max_iter}")
    print("-" * 78)

    try:
        dg_x0 = abs(derivada_numerica(g, x0))
        print(f" [Diagnóstico inicial] |g'(x_0)| ≈ {dg_x0:.6f}")
        if dg_x0 >= 1.0:
            print(" [Aviso] |g'(x_0)| >= 1. La sucesión podría divergir; se monitoreará cada paso.")
        else:
            print(" [OK] |g'(x_0)| < 1. Condición suficiente de convergencia local cumplida.")
    except Exception:
        pass

    print("\n--- DESARROLLO PASO A PASO ---")
    x_actual = x0
    historial = []

    for i in range(1, max_iter + 1):
        try:
            x_sig = g(x_actual)
            f_sig = f(x_sig)
        except OverflowError:
            print(f"\n [!] Detención preventiva en iteración {i}: Desbordamiento numérico (la función diverge).")
            break
        except Exception as e:
            print(f"\n [!] Error matemático en iteración {i} al evaluar en x = {x_actual:.6f}: {e}")
            break

        if abs(x_sig) > 1e12:
            print(f"\n [!] Detención preventiva en iteración {i}: La secuencia diverge (|x| > 10^12).")
            break

        if abs(x_sig) > 1e-15:
            error_rel = abs((x_sig - x_actual) / x_sig) * 100.0
        else:
            error_rel = abs(x_sig - x_actual) * 100.0

        historial.append((i, x_actual, x_sig, f_sig, error_rel))

        print(f"\nIteración {i}:")
        print(f"  1) Evaluamos x_{i} = g({x_actual:.8f}) = {x_sig:.8f}")
        print(f"  2) Comprobación en función original: f({x_sig:.8f}) = {f_sig:.4e}")
        print(f"  3) Error relativo: |({x_sig:.8f} - {x_actual:.8f}) / {x_sig:.8f}| * 100 = {error_rel:.6f}%")

        x_actual = x_sig

        if error_rel <= tol or abs(f_sig) <= 1e-14:
            print(f"\n  --> ¡Convergencia alcanzada en la iteración {i}! (Error {error_rel:.6f}% <= {tol}%)")
            break
    else:
        print(f"\n [!] Se alcanzó el límite de {max_iter} iteraciones sin cumplir la tolerancia.")

    if historial:
        print("\n--- TABLA RESUMEN DE ITERACIONES ---")
        print(f"{'Iter':^6} | {'x_i':^16} | {'x_(i+1) = g(x_i)':^18} | {'f(x_(i+1))':^14} | {'Error (%)':^12}")
        print("-" * 78)
        for it, xi, xnext, fx, err in historial:
            print(f"{it:^6d} | {xi:^16.8f} | {xnext:^18.8f} | {fx:^14.4e} | {err:^12.6f}")
        print("-" * 78)
        print(f" RAÍZ APROXIMADA FINAL: x ≈ {historial[-1][2]:.8f} (con error de {historial[-1][4]:.6f}%)")


# =====================================================================
# 2. MÉTODO DE NEWTON-RAPHSON
# =====================================================================

def metodo_newton_raphson(
    f: Callable[[float], float],
    df: Optional[Callable[[float], float]],
    expr_f: str,
    expr_df: str,
    x0: float,
    tol: float = 1e-5,
    max_iter: int = 100
) -> None:
    print("\n" + "=" * 78)
    print(" 2. MÉTODO DE NEWTON-RAPHSON")
    print("=" * 78)
    print(f" • Función           : f(x)  = {expr_f}")
    print(f" • Derivada          : f'(x) = {expr_df}")
    print(f" • Valor inicial     : x_0   = {x0}")
    print(f" • Tolerancia        : {tol}%  |  Máx. iteraciones: {max_iter}")
    print("-" * 78)

    print("\n--- DESARROLLO PASO A PASO ---")
    x_actual = x0
    historial = []

    for i in range(1, max_iter + 1):
        try:
            fx = f(x_actual)
            dfx = df(x_actual) if df is not None else derivada_numerica(f, x_actual)
        except Exception as e:
            print(f"\n [!] Error al evaluar la función en x = {x_actual:.8f}: {e}")
            break

        if abs(dfx) < 1e-14:
            print(f"\n [!] Alerta en iteración {i}: Derivada f'({x_actual:.6f}) ≈ 0 (tangente horizontal).")
            print("     Aplicando perturbación de seguridad (+1e-4) a x_i para evitar división por cero...")
            x_actual += 1e-4
            dfx = df(x_actual) if df is not None else derivada_numerica(f, x_actual)
            if abs(dfx) < 1e-14:
                print(" [!] No fue posible salir del punto estacionario. Cambia el valor inicial x_0.")
                break

        x_sig = x_actual - (fx / dfx)

        if abs(x_sig) > 1e12:
            print(f"\n [!] Detención preventiva en iteración {i}: Divergencia detectada (|x| > 10^12).")
            break

        if abs(x_sig) > 1e-15:
            error_rel = abs((x_sig - x_actual) / x_sig) * 100.0
        else:
            error_rel = abs(x_sig - x_actual) * 100.0

        historial.append((i, x_actual, fx, dfx, x_sig, error_rel))

        print(f"\nIteración {i}:")
        print(f"  1) Evaluamos f({x_actual:.8f})  = {fx:.8f}")
        print(f"  2) Evaluamos f'({x_actual:.8f}) = {dfx:.8f}")
        print(f"  3) Fórmula de Newton: x_{i} = {x_actual:.8f} - ({fx:.8f} / {dfx:.8f}) = {x_sig:.8f}")
        print(f"  4) Error relativo: |({x_sig:.8f} - {x_actual:.8f}) / {x_sig:.8f}| * 100 = {error_rel:.6f}%")

        x_actual = x_sig

        if error_rel <= tol or abs(fx) <= 1e-14:
            print(f"\n  --> ¡Convergencia alcanzada en la iteración {i}! (Error {error_rel:.6f}% <= {tol}%)")
            break
    else:
        print(f"\n [!] Se alcanzó el límite de {max_iter} iteraciones sin cumplir la tolerancia.")

    if historial:
        print("\n--- TABLA RESUMEN DE ITERACIONES ---")
        print(f"{'Iter':^5} | {'x_i':^14} | {'f(x_i)':^13} | {'f\'(x_i)':^13} | {'x_(i+1)':^14} | {'Error (%)':^10}")
        print("-" * 78)
        for it, xi, fxi, dfxi, xnext, err in historial:
            print(f"{it:^5d} | {xi:^14.8f} | {fxi:^13.4e} | {dfxi:^13.6f} | {xnext:^14.8f} | {err:^10.6f}")
        print("-" * 78)
        print(f" RAÍZ APROXIMADA FINAL: x ≈ {historial[-1][4]:.8f} (con error de {historial[-1][5]:.6f}%)")


# =====================================================================
# 3. MÉTODO DE BAIRSTOW (RAÍCES REALES Y COMPLEJAS DE POLINOMIOS)
# =====================================================================

def formatear_polinomio(coefs_mayor_a_menor: List[float]) -> str:
    grado = len(coefs_mayor_a_menor) - 1
    terminos = []
    for idx, c in enumerate(coefs_mayor_a_menor):
        exp = grado - idx
        if abs(c) < 1e-14:
            continue
        signo = " + " if c >= 0 and terminos else (" - " if c < 0 else "")
        val = abs(c)
        str_val = f"{val:g}" if not (abs(val - 1.0) < 1e-12 and exp > 0) else ""
        if exp > 1:
            terminos.append(f"{signo}{str_val}x^{exp}")
        elif exp == 1:
            terminos.append(f"{signo}{str_val}x")
        else:
            terminos.append(f"{signo}{val:g}")
    return "".join(terminos) if terminos else "0"


def formatear_raiz(z: complex) -> str:
    if abs(z.imag) < 1e-10:
        return f"{z.real:.8f} (Real)"
    signo = "+" if z.imag >= 0 else "-"
    return f"{z.real:.8f} {signo} {abs(z.imag):.8f}i (Compleja)"


def resolver_cuadratica(r: float, s: float) -> Tuple[complex, complex]:
    discriminante = (r ** 2) + (4.0 * s)
    raiz_disc = cmath.sqrt(discriminante)
    x1 = (r + raiz_disc) / 2.0
    x2 = (r - raiz_disc) / 2.0
    return x1, x2


def metodo_bairstow(
    coefs_mayor_a_menor: List[float],
    r0: float,
    s0: float,
    tol: float = 1e-4,
    max_iter: int = 100
) -> None:
    while len(coefs_mayor_a_menor) > 1 and abs(coefs_mayor_a_menor[0]) < 1e-14:
        coefs_mayor_a_menor.pop(0)

    grado_inicial = len(coefs_mayor_a_menor) - 1
    if grado_inicial < 1:
        print(" [!] El polinomio debe ser de grado 1 o superior.")
        return

    print("\n" + "=" * 78)
    print(" 3. MÉTODO DE BAIRSTOW (POLINOMIOS DE GRADO n)")
    print("=" * 78)
    print(f" • Polinomio P(x)    : {formatear_polinomio(coefs_mayor_a_menor)}")
    print(f" • Grado inicial     : n = {grado_inicial}")
    print(f" • Semillas iniciales: r_0 = {r0}, s_0 = {s0}")
    print(f" • Tolerancia        : {tol}%  |  Máx. iteraciones por factor: {max_iter}")
    print("-" * 78)

    a = list(reversed(coefs_mayor_a_menor))
    n = grado_inicial
    r, s = float(r0), float(s0)
    raices_encontradas: List[complex] = []
    etapa = 1

    while n >= 3:
        print(f"\n>>> ETAPA {etapa}: Buscando factor cuadrático (x^2 - r*x - s) para polinomio de grado {n}")
        Pol_actual = list(reversed(a[: n + 1]))
        print(f"    Polinomio actual: {formatear_polinomio(Pol_actual)}")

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
                print(f"  [!] Aviso en iteración {it}: Determinante cercano a cero ({det:.2e}).")
                print("      Perturbando ligeramente (r, s) para evitar división por cero...")
                r += 0.1
                s -= 0.1
                continue

            dr = (-b[1] * c[2] + b[0] * c[3]) / det
            ds = (-c[2] * b[0] + c[1] * b[1]) / det

            r_nuevo = r + dr
            s_nuevo = s + ds

            err_r = abs(dr / r_nuevo) * 100.0 if abs(r_nuevo) > 1e-15 else abs(dr) * 100.0
            err_s = abs(ds / s_nuevo) * 100.0 if abs(s_nuevo) > 1e-15 else abs(ds) * 100.0

            print(f"\n  Iteración {it} (Grado {n}):")
            print(f"    • Residuos de división sintética : b_1 = {b[1]:.6e},  b_0 = {b[0]:.6e}")
            print(f"    • Coeficientes del sistema 2x2   : c_1 = {c[1]:.6f}, c_2 = {c[2]:.6f}, c_3 = {c[3]:.6f}")
            print(f"    • Determinante (c_2^2 - c_3*c_1) : {det:.6f}")
            print(f"    • Incrementos                    : Δr = {dr:.8f},  Δs = {ds:.8f}")
            print(f"    • Nuevos parámetros              : r = {r_nuevo:.8f} (Err: {err_r:.5f}%),  s = {s_nuevo:.8f} (Err: {err_s:.5f}%)")

            r, s = r_nuevo, s_nuevo

            if (err_r <= tol and err_s <= tol) or (abs(b[0]) < 1e-12 and abs(b[1]) < 1e-12):
                print(f"\n  --> Factor cuadrático convergió en {it} iteraciones: (x^2 - ({r:.6f})x - ({s:.6f}))")
                break
        else:
            print(f"\n  [!] Se alcanzó el máximo de {max_iter} iteraciones en esta etapa. Usando mejor aproximación.")

        x1, x2 = resolver_cuadratica(r, s)
        raices_encontradas.extend([x1, x2])
        print(f"  --> Raíces extraídas de este factor:")
        print(f"      Raíz {len(raices_encontradas)-1}: {formatear_raiz(x1)}")
        print(f"      Raíz {len(raices_encontradas)}  : {formatear_raiz(x2)}")

        a = b[2 : n + 1]
        n -= 2
        etapa += 1

    if n == 2:
        print(f"\n>>> ETAPA FINAL: Polinomio residual de grado 2: {formatear_polinomio([a[2], a[1], a[0]])}")
        print("    Resolviendo directamente con fórmula general cuadrática:")
        r_final = -a[1] / a[2]
        s_final = -a[0] / a[2]
        x1, x2 = resolver_cuadratica(r_final, s_final)
        raices_encontradas.extend([x1, x2])
        print(f"      Raíz {len(raices_encontradas)-1}: {formatear_raiz(x1)}")
        print(f"      Raíz {len(raices_encontradas)}  : {formatear_raiz(x2)}")

    elif n == 1:
        print(f"\n>>> ETAPA FINAL: Polinomio residual lineal de grado 1: {formatear_polinomio([a[1], a[0]])}")
        x1 = complex(-a[0] / a[1], 0.0)
        raices_encontradas.append(x1)
        print(f"    Despeje directo: x = -({a[0]:.6f}) / ({a[1]:.6f}) = {formatear_raiz(x1)}")

    print("\n" + "=" * 78)
    print(f" RESUMEN FINAL: {len(raices_encontradas)} RAÍCES ENCONTRADAS PARA EL POLINOMIO")
    print("=" * 78)
    for idx, raiz in enumerate(raices_encontradas, 1):
        print(f"  x_{idx} = {formatear_raiz(raiz)}")
    print("=" * 78)


# =====================================================================
# 4. DIFERENCIACIÓN NUMÉRICA
# =====================================================================

def metodo_diferenciacion_numerica(
    f: Callable[[float], float],
    expr_f: str,
    x0: float,
    h: float
) -> None:
    if h <= 0:
        print(" [!] El tamaño de paso h debe ser estrictamente mayor que 0.")
        return

    print("\n" + "=" * 78)
    print(" 4. DIFERENCIACIÓN NUMÉRICA (DIFERENCIAS FINITAS, 3 PUNTOS Y 5 PUNTOS)")
    print("=" * 78)
    print(f" • Función           : f(x) = {expr_f}")
    print(f" • Punto de estudio  : x_0  = {x0}")
    print(f" • Tamaño de paso    : h    = {h}")
    print("-" * 78)

    try:
        # Evaluamos la malla de puntos necesarios desde x0 - 4h hasta x0 + 4h
        puntos = {k: (x0 + k * h, f(x0 + k * h)) for k in range(-4, 5)}
    except Exception as e:
        print(f" [!] Error al evaluar f(x) en la malla de puntos alrededor de x_0 = {x0}: {e}")
        return

    print("\n--- TABLA DE EVALUACIÓN DE PUNTOS EN LA MALLA ---")
    print(f"{'Índice':^10} | {'x_k':^18} | {'f(x_k)':^22}")
    print("-" * 56)
    for k in range(-4, 5):
        xk, fxk = puntos[k]
        etiqueta = "x_0" if k == 0 else (f"x_0 + {k}h" if k > 0 else f"x_0 - {abs(k)}h")
        print(f"{etiqueta:^10} | {xk:^18.8f} | {fxk:^22.10f}")
    print("-" * 56)

    # Valor de referencia de altísima precisión
    exacta = derivada_numerica(f, x0, h=1e-8)

    f_m4 = puntos[-4][1]
    f_m3 = puntos[-3][1]
    f_m2 = puntos[-2][1]
    f_m1 = puntos[-1][1]
    f_0  = puntos[0][1]
    f_p1 = puntos[1][1]
    f_p2 = puntos[2][1]
    f_p3 = puntos[3][1]
    f_p4 = puntos[4][1]

    # 1. Fórmula de diferencia (Progresiva y Regresiva - 2 puntos)
    df_prog_2 = (f_p1 - f_0) / h
    df_regr_2 = (f_0 - f_m1) / h

    # 2. Fórmula de 3 puntos (Extremo progresivo, Centrada, Extremo regresivo)
    df_3_prog = (-3.0 * f_0 + 4.0 * f_p1 - f_p2) / (2.0 * h)
    df_3_cent = (f_p1 - f_m1) / (2.0 * h)
    df_3_regr = (3.0 * f_0 - 4.0 * f_m1 + f_m2) / (2.0 * h)

    # 3. Fórmula de 5 puntos (Extremo progresivo, Centrada, Extremo regresivo)
    df_5_prog = (-25.0 * f_0 + 48.0 * f_p1 - 36.0 * f_p2 + 16.0 * f_p3 - 3.0 * f_p4) / (12.0 * h)
    df_5_cent = (f_m2 - 8.0 * f_m1 + 8.0 * f_p1 - f_p2) / (12.0 * h)
    df_5_regr = (25.0 * f_0 - 48.0 * f_m1 + 36.0 * f_m2 - 16.0 * f_m3 + 3.0 * f_m4) / (12.0 * h)

    def err_rel(aprox: float) -> float:
        return abs((exacta - aprox) / exacta) * 100.0 if abs(exacta) > 1e-15 else abs(exacta - aprox) * 100.0

    print("\n--- DESARROLLO PASO A PASO DE LAS FÓRMULAS ---")

    print("\n1) FÓRMULA DE DIFERENCIA (2 PUNTOS):")
    print(f"   • Progresiva: f'(x_0) ≈ [f(x_0 + h) - f(x_0)] / h")
    print(f"     = [{f_p1:.8f} - {f_0:.8f}] / {h} = {df_prog_2:.10f}  (Error: {err_rel(df_prog_2):.6f}%)")
    print(f"   • Regresiva : f'(x_0) ≈ [f(x_0) - f(x_0 - h)] / h")
    print(f"     = [{f_0:.8f} - {f_m1:.8f}] / {h} = {df_regr_2:.10f}  (Error: {err_rel(df_regr_2):.6f}%)")

    print("\n2) FÓRMULA DE 3 PUNTOS:")
    print(f"   • Centrada (O(h^2))           : f'(x_0) ≈ [f(x_0 + h) - f(x_0 - h)] / (2h)")
    print(f"     = [{f_p1:.8f} - {f_m1:.8f}] / {2*h} = {df_3_cent:.10f}  (Error: {err_rel(df_3_cent):.6f}%)")
    print(f"   • Extremo Progresiva (O(h^2)) : f'(x_0) ≈ [-3f(x_0) + 4f(x_0 + h) - f(x_0 + 2h)] / (2h)")
    print(f"     = [-3({f_0:.6f}) + 4({f_p1:.6f}) - ({f_p2:.6f})] / {2*h} = {df_3_prog:.10f}  (Error: {err_rel(df_3_prog):.6f}%)")
    print(f"   • Extremo Regresiva (O(h^2))  : f'(x_0) ≈ [3f(x_0) - 4f(x_0 - h) + f(x_0 - 2h)] / (2h)")
    print(f"     = [3({f_0:.6f}) - 4({f_m1:.6f}) + ({f_m2:.6f})] / {2*h} = {df_3_regr:.10f}  (Error: {err_rel(df_3_regr):.6f}%)")

    print("\n3) FÓRMULA DE 5 PUNTOS:")
    print(f"   • Centrada (O(h^4))           : f'(x_0) ≈ [f(x_0 - 2h) - 8f(x_0 - h) + 8f(x_0 + h) - f(x_0 + 2h)] / (12h)")
    print(f"     = [{f_m2:.6f} - 8({f_m1:.6f}) + 8({f_p1:.6f}) - ({f_p2:.6f})] / {12*h} = {df_5_cent:.10f}  (Error: {err_rel(df_5_cent):.6f}%)")
    print(f"   • Extremo Progresiva (O(h^4)) : f'(x_0) ≈ [-25f(x_0) + 48f(x_0+h) - 36f(x_0+2h) + 16f(x_0+3h) - 3f(x_0+4h)] / (12h)")
    print(f"     = {df_5_prog:.10f}  (Error: {err_rel(df_5_prog):.6f}%)")
    print(f"   • Extremo Regresiva (O(h^4))  : f'(x_0) ≈ [25f(x_0) - 48f(x_0-h) + 36f(x_0-2h) - 16f(x_0-3h) + 3f(x_0-4h)] / (12h)")
    print(f"     = {df_5_regr:.10f}  (Error: {err_rel(df_5_regr):.6f}%)")

    resultados = [
        ("Diferencia Progresiva (2 pts)", df_prog_2),
        ("Diferencia Regresiva (2 pts)", df_regr_2),
        ("3 Puntos - Centrada", df_3_cent),
        ("3 Puntos - Extremo Progresiva", df_3_prog),
        ("3 Puntos - Extremo Regresiva", df_3_regr),
        ("5 Puntos - Centrada", df_5_cent),
        ("5 Puntos - Extremo Progresiva", df_5_prog),
        ("5 Puntos - Extremo Regresiva", df_5_regr),
    ]

    print("\n--- TABLA COMPARATIVA DE DIFERENCIACIÓN NUMÉRICA ---")
    print(f"{'Método / Fórmula':<32} | {'Aproximación f\'(x_0)':^22} | {'Error Rel. (%)':^16}")
    print("-" * 78)
    for nombre, val in resultados:
        print(f"{nombre:<32} | {val:^22.10f} | {err_rel(val):^16.6f}")
    print("-" * 78)
    print(f" VALOR DE REFERENCIA EXACTO: f'({x0}) ≈ {exacta:.10f}")
    print("=" * 78)


# =====================================================================
# 5. INTEGRACIÓN NUMÉRICA
# =====================================================================

def _trapecio_compuesto(f: Callable[[float], float], a: float, b: float, n: int) -> float:
    h = (b - a) / n
    suma = 0.5 * (f(a) + f(b))
    for i in range(1, n):
        suma += f(a + i * h)
    return h * suma


def _simpson_1_3_compuesto(f: Callable[[float], float], a: float, b: float, n: int) -> float:
    h = (b - a) / n
    suma = f(a) + f(b)
    for i in range(1, n):
        coef = 4.0 if i % 2 != 0 else 2.0
        suma += coef * f(a + i * h)
    return (h / 3.0) * suma


def _simpson_3_8_compuesto(f: Callable[[float], float], a: float, b: float, n: int) -> float:
    h = (b - a) / n
    suma = f(a) + f(b)
    for i in range(1, n):
        coef = 2.0 if i % 3 == 0 else 3.0
        suma += coef * f(a + i * h)
    return (3.0 * h / 8.0) * suma


def _cuadratura_gaussiana(f: Callable[[float], float], a: float, b: float, puntos: int) -> Tuple[float, List[Tuple[float, float, float, float]]]:
    """
    Aplica Cuadratura de Gauss-Legendre de 2 o 3 puntos transformando [a, b] -> [-1, 1].
    """
    if puntos == 2:
        nodos = [-1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0)]
        pesos = [1.0, 1.0]
    else:
        nodos = [-math.sqrt(3.0 / 5.0), 0.0, math.sqrt(3.0 / 5.0)]
        pesos = [5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0]

    mitad_ancho = (b - a) / 2.0
    centro = (a + b) / 2.0
    suma = 0.0
    detalle = []

    for t_i, w_i in zip(nodos, pesos):
        x_i = centro + mitad_ancho * t_i
        fx_i = f(x_i)
        aporte = w_i * fx_i
        suma += aporte
        detalle.append((t_i, w_i, x_i, fx_i))

    return mitad_ancho * suma, detalle


def metodo_integracion_numerica(
    f: Callable[[float], float],
    expr_f: str,
    a: float,
    b: float,
    n_trap: int = 4,
    n_simp: int = 4,
    niveles_romberg: int = 4
) -> None:
    print("\n" + "=" * 78)
    print(" 5. INTEGRACIÓN NUMÉRICA (TRAPECIO, SIMPSON, ROMBERG Y CUADRATURA GAUSSIANA)")
    print("=" * 78)
    print(f" • Función           : f(x) = {expr_f}")
    print(f" • Intervalo         : [{a}, {b}]")
    print(f" • Subintervalos     : n_trapecio = {n_trap} | n_simpson = {n_simp} | Niveles Romberg = {niveles_romberg}")
    print("-" * 78)

    try:
        _ = f(a)
        _ = f(b)
        _ = f((a + b) / 2.0)
    except Exception as e:
        print(f" [!] Error al evaluar f(x) en el intervalo [{a}, {b}]: {e}")
        return

    # Referencia de alta precisión mediante Romberg de orden alto (k = 9 -> 256 subintervalos)
    R_ref = [[0.0] * 9 for _ in range(9)]
    for i in range(9):
        R_ref[i][0] = _trapecio_compuesto(f, a, b, 2 ** i)
        for j in range(1, i + 1):
            factor = 4 ** j
            R_ref[i][j] = (factor * R_ref[i][j - 1] - R_ref[i - 1][j - 1]) / (factor - 1)
    valor_ref = R_ref[8][8]

    def err_rel(aprox: float) -> float:
        return abs((valor_ref - aprox) / valor_ref) * 100.0 if abs(valor_ref) > 1e-15 else abs(valor_ref - aprox) * 100.0

    # 1. MÉTODO DEL TRAPECIO (Simple y Compuesto)
    trap_simple = ((b - a) / 2.0) * (f(a) + f(b))
    trap_comp = _trapecio_compuesto(f, a, b, n_trap)
    h_trap = (b - a) / n_trap

    print("\n--- 1) MÉTODO DEL TRAPECIO ---")
    print(f"   • Trapecio Simple (n=1): I ≈ [(b - a)/2] * [f(a) + f(b)] = {trap_simple:.10f}  (Err: {err_rel(trap_simple):.6f}%)")
    print(f"   • Trapecio Compuesto (n={n_trap}, h={h_trap:.6f}):")
    print(f"     I ≈ (h/2) * [f(x_0) + 2*Σf(x_i) + f(x_n)] = {trap_comp:.10f}  (Err: {err_rel(trap_comp):.6f}%)")

    # 2. MÉTODO DE SIMPSON (1/3 y 3/8)
    print("\n--- 2) MÉTODO DE SIMPSON ---")
    if n_simp % 2 != 0:
        n_simp_13 = n_simp + 1
        print(f"   [Aviso] Simpson 1/3 requiere n par. Ajustando n = {n_simp} -> n = {n_simp_13}.")
    else:
        n_simp_13 = n_simp

    simp_13_simple = ((b - a) / 6.0) * (f(a) + 4.0 * f((a + b) / 2.0) + f(b))
    simp_13_comp = _simpson_1_3_compuesto(f, a, b, n_simp_13)

    n_simp_38 = n_simp if n_simp % 3 == 0 else n_simp + (3 - n_simp % 3)
    simp_38_comp = _simpson_3_8_compuesto(f, a, b, n_simp_38)

    print(f"   • Simpson 1/3 Simple (n=2)             : I ≈ {simp_13_simple:.10f}  (Err: {err_rel(simp_13_simple):.6f}%)")
    print(f"   • Simpson 1/3 Compuesto (n={n_simp_13})         : I ≈ {simp_13_comp:.10f}  (Err: {err_rel(simp_13_comp):.6f}%)")
    print(f"   • Simpson 3/8 Compuesto (n={n_simp_38})         : I ≈ {simp_38_comp:.10f}  (Err: {err_rel(simp_38_comp):.6f}%)")

    # 3. INTEGRACIÓN DE ROMBERG
    print("\n--- 3) INTEGRACIÓN DE ROMBERG (TABLA TRIANGULAR R_{i,j}) ---")
    R = [[0.0] * niveles_romberg for _ in range(niveles_romberg)]
    for i in range(niveles_romberg):
        n_sub = 2 ** i
        R[i][0] = _trapecio_compuesto(f, a, b, n_sub)
        for j in range(1, i + 1):
            factor = 4 ** j
            R[i][j] = (factor * R[i][j - 1] - R[i - 1][j - 1]) / (factor - 1)

    encabezado = f"{'n':^6} | " + " | ".join([f"{f'O(h^{2*(j+1)})':^14}" for j in range(niveles_romberg)])
    print(encabezado)
    print("-" * len(encabezado))
    for i in range(niveles_romberg):
        fila_str = f"{2**i:^6d} | " + " | ".join([f"{R[i][j]:^14.8f}" for j in range(i + 1)])
        print(fila_str)
    romberg_final = R[niveles_romberg - 1][niveles_romberg - 1]
    print(f"\n   --> Mejor aproximación Romberg R[{niveles_romberg-1},{niveles_romberg-1}] = {romberg_final:.10f}  (Err: {err_rel(romberg_final):.6f}%)")

    # 4. MÉTODO DE CUADRATURA GAUSSIANA (2 y 3 puntos)
    print("\n--- 4) MÉTODO DE CUADRATURA GAUSSIANA (GAUSS-LEGENDRE) ---")
    print(f"   Cambio de variable: x = [(b - a)/2]*t + (a + b)/2 = {(b-a)/2:.6f}*t + {(a+b)/2:.6f}")

    gauss_2, det_g2 = _cuadratura_gaussiana(f, a, b, 2)
    print(f"\n   • Cuadratura Gaussiana de 2 puntos:")
    for idx, (ti, wi, xi, fxi) in enumerate(det_g2, 1):
        print(f"     Nodo {idx}: t_{idx} = {ti:+.6f}, w_{idx} = {wi:.6f} -> x_{idx} = {xi:.6f}, f(x_{idx}) = {fxi:.8f}")
    print(f"     Resultado Gauss 2 puntos: I ≈ {gauss_2:.10f}  (Err: {err_rel(gauss_2):.6f}%)")

    gauss_3, det_g3 = _cuadratura_gaussiana(f, a, b, 3)
    print(f"\n   • Cuadratura Gaussiana de 3 puntos:")
    for idx, (ti, wi, xi, fxi) in enumerate(det_g3, 1):
        print(f"     Nodo {idx}: t_{idx} = {ti:+.6f}, w_{idx} = {wi:.6f} -> x_{idx} = {xi:.6f}, f(x_{idx}) = {fxi:.8f}")
    print(f"     Resultado Gauss 3 puntos: I ≈ {gauss_3:.10f}  (Err: {err_rel(gauss_3):.6f}%)")

    # Tabla resumen comparativa
    resumen = [
        ("Trapecio Simple (n=1)", trap_simple),
        (f"Trapecio Compuesto (n={n_trap})", trap_comp),
        ("Simpson 1/3 Simple (n=2)", simp_13_simple),
        (f"Simpson 1/3 Compuesto (n={n_simp_13})", simp_13_comp),
        (f"Simpson 3/8 Compuesto (n={n_simp_38})", simp_38_comp),
        (f"Integración de Romberg (k={niveles_romberg})", romberg_final),
        ("Cuadratura Gaussiana (2 pts)", gauss_2),
        ("Cuadratura Gaussiana (3 pts)", gauss_3),
    ]

    print("\n--- TABLA COMPARATIVA DE INTEGRACIÓN NUMÉRICA ---")
    print(f"{'Método Numérico':<34} | {'Integral Aproximada':^22} | {'Error Rel. (%)':^14}")
    print("-" * 78)
    for nombre, val in resumen:
        print(f"{nombre:<34} | {val:^22.10f} | {err_rel(val):^14.6f}")
    print("-" * 78)
    print(f" VALOR DE REFERENCIA EXACTO: ∫[{a}, {b}] f(x) dx ≈ {valor_ref:.10f}")
    print("=" * 78)


# =====================================================================
# MENÚ PRINCIPAL INTERACTIVO Y CASOS DE PRUEBA
# =====================================================================

def menu_principal() -> None:
    while True:
        print("\n" + "#" * 78)
        print("   SUITE PROFESIONAL DE MÉTODOS NUMÉRICOS (PASO A PASO)")
        print("#" * 78)
        print("  1. Método Iterativo Secuencial (Punto Fijo / Aproximaciones Sucesivas)")
        print("  2. Método de Newton-Raphson")
        print("  3. Método de Bairstow (Polinomios con raíces reales y complejas)")
        print("  4. Diferenciación Numérica (Diferencia Prog./Regr., 3 puntos y 5 puntos)")
        print("  5. Integración Numérica (Trapecio, Simpson, Romberg y Cuadratura Gaussiana)")
        print("  6. Ejecutar DEMOSTRACIÓN COMPLETA de los 5 módulos (Ejercicios Clásicos)")
        print("  7. Salir")
        print("-" * 78)

        opcion = input("Selecciona una opción (1-7): ").strip()

        if opcion == "1":
            print("\n--- CONFIGURACIÓN: MÉTODO ITERATIVO SECUENCIAL ---")
            f, expr_f = leer_funcion_interactiva("Ingresa f(x) [de f(x) = 0]", "exp(-x) - x")
            g, expr_g = leer_funcion_interactiva("Ingresa el despeje g(x) [de x = g(x)]", "exp(-x)")
            x0 = leer_flotante("Valor inicial x_0", 0.0)
            tol = leer_flotante("Tolerancia porcentual (%)", 0.001)
            max_it = leer_entero("Máximo de iteraciones", 1, 50)
            metodo_iterativo_secuencial(f, g, expr_f, expr_g, x0, tol, max_it)

        elif opcion == "2":
            print("\n--- CONFIGURACIÓN: MÉTODO DE NEWTON-RAPHSON ---")
            f, expr_f = leer_funcion_interactiva("Ingresa la función f(x)", "exp(-x) - x")
            entrada_df = input("Ingresa la derivada f'(x) [Presiona ENTER para cálculo automático]: ").strip()
            if entrada_df:
                try:
                    df, expr_df = construir_funcion(entrada_df)
                    _ = df(1.0)
                except Exception as e:
                    print(f"  [!] Error en f'(x) ({e}). Se usará derivación numérica automática.")
                    df, expr_df = None, "Derivada numérica central automática"
            else:
                df, expr_df = None, "Derivada numérica central automática"

            x0 = leer_flotante("Valor inicial x_0", 0.0)
            tol = leer_flotante("Tolerancia porcentual (%)", 0.0001)
            max_it = leer_entero("Máximo de iteraciones", 1, 50)
            metodo_newton_raphson(f, df, expr_f, expr_df, x0, tol, max_it)

        elif opcion == "3":
            print("\n--- CONFIGURACIÓN: MÉTODO DE BAIRSTOW ---")
            grado = leer_entero("Ingresa el grado del polinomio (n >= 1)", 1, 5)
            coefs = []
            print(f"Ingresa los coeficientes desde x^{grado} hasta el término independiente x^0:")
            for exp in range(grado, -1, -1):
                c = leer_flotante(f"  Coeficiente de x^{exp}", 1.0 if exp == grado else 0.0)
                coefs.append(c)
            r0 = leer_flotante("Valor inicial r_0", -1.0)
            s0 = leer_flotante("Valor inicial s_0", -1.0)
            tol = leer_flotante("Tolerancia porcentual (%)", 0.01)
            max_it = leer_entero("Máximo de iteraciones por factor", 1, 100)
            metodo_bairstow(coefs, r0, s0, tol, max_it)

        elif opcion == "4":
            print("\n--- CONFIGURACIÓN: DIFERENCIACIÓN NUMÉRICA ---")
            f, expr_f = leer_funcion_interactiva("Ingresa la función f(x)", "x * exp(x)")
            x0 = leer_flotante("Punto de evaluación x_0", 2.0)
            h = leer_flotante("Tamaño de paso h (h > 0)", 0.1)
            metodo_diferenciacion_numerica(f, expr_f, x0, h)

        elif opcion == "5":
            print("\n--- CONFIGURACIÓN: INTEGRACIÓN NUMÉRICA ---")
            f, expr_f = leer_funcion_interactiva("Ingresa la función a integrar f(x)", "exp(-x^2)")
            a = leer_flotante("Límite inferior a", 0.0)
            b = leer_flotante("Límite superior b", 1.0)
            n_trap = leer_entero("Número de subintervalos n para Trapecio Compuesto", 1, 4)
            n_simp = leer_entero("Número de subintervalos n para Simpson Compuesto", 2, 4)
            niv_romb = leer_entero("Niveles k para Integración de Romberg (ej. 4)", 2, 4)
            metodo_integracion_numerica(f, expr_f, a, b, n_trap, n_simp, niv_romb)

        elif opcion == "6":
            # 1) Demo Iterativo Secuencial
            f1, ef1 = construir_funcion("exp(-x) - x")
            g1, eg1 = construir_funcion("exp(-x)")
            metodo_iterativo_secuencial(f1, g1, ef1, eg1, x0=0.0, tol=0.01, max_iter=50)

            # 2) Demo Newton-Raphson
            df1, edf1 = construir_funcion("-exp(-x) - 1")
            metodo_newton_raphson(f1, df1, ef1, edf1, x0=0.0, tol=0.0001, max_iter=50)

            # 3) Demo Bairstow
            coefs_demo = [1.0, -3.5, 2.75, 2.125, -3.875, 1.25]
            metodo_bairstow(coefs_demo, r0=-1.0, s0=-1.0, tol=0.01, max_iter=100)

            # 4) Demo Diferenciación Numérica: f(x) = x*e^x en x0 = 2.0 con h = 0.1
            f_diff, ef_diff = construir_funcion("x * exp(x)")
            metodo_diferenciacion_numerica(f_diff, ef_diff, x0=2.0, h=0.1)

            # 5) Demo Integración Numérica: ∫[0, 1] e^(-x^2) dx
            f_int, ef_int = construir_funcion("exp(-x^2)")
            metodo_integracion_numerica(f_int, ef_int, a=0.0, b=1.0, n_trap=4, n_simp=6, niveles_romberg=4)

        elif opcion == "7":
            print("\nSaliendo del programa. ¡Éxitos!")
            break
        else:
            print("  [!] Opción no reconocida. Por favor elige un número entre 1 y 7.")


if __name__ == "__main__":
    try:
        menu_principal()
    except (KeyboardInterrupt, EOFError):
        print("\n\nEjecución finalizada de forma segura por el usuario.")
        sys.exit(0)
