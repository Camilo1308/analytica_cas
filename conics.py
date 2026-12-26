"""
Analisi e classificazione di coniche.

Supporta:
- Circonferenza: x² + y² = r²
- Ellisse: x²/a² + y²/b² = 1
- Iperbole: x²/a² - y²/b² = 1
- Parabola: y = ax² + bx + c oppure x = ay² + by + c
- Conica generale: Ax² + Bxy + Cy² + Dx + Ey + F = 0

Per ogni conica calcola:
- Classificazione (tipo)
- Centro, vertici, fuochi
- Assi, eccentricità, direttrice (parabola)
- Asintoti (iperbole)
- Forma canonica
- Grafico con Plotly
"""

import re
import numpy as np
import traceback
import cmath
import sympy as sp
from sympy.parsing.sympy_parser import (parse_expr, standard_transformations,
                                        implicit_multiplication_application, convert_xor)
from typing import Dict, Any, List, Tuple, Optional


def _try_import_sympy():
    try:
        import sympy as sp
        return sp
    except ImportError:
        return None


def _format_number(x, precision: int = 6) -> str:
    """Formatta un numero in modo leggibile."""
    if isinstance(x, complex):
        if abs(x.imag) < 1e-10:
            x = x.real
        else:
            return f"{x.real:.{precision}g} + {x.imag:.{precision}g}i"
    if abs(x - round(x)) < 1e-9:
        return str(int(round(x)))
    return f"{x:.{precision}g}"


def _format_latex_number(x, precision: int = 6) -> str:
    """Formatta un numero in LaTeX."""
    if isinstance(x, complex):
        if abs(x.imag) < 1e-10:
            x = x.real
        else:
            sign = "+" if x.imag >= 0 else "-"
            return f"{x.real:.{precision}g} {sign} {abs(x.imag):.{precision}g}i"
    if abs(x - round(x)) < 1e-9:
        return str(int(round(x)))
    return f"{x:.{precision}g}"


# =============================================================================
# PARSING EQUAZIONE CONICA
# =============================================================================

def parse_conic_equation(eq_str: str) -> Dict[str, float]:
    """
    Parsa un'equazione di conica e restituisce i coefficienti A, B, C, D, E, F.
    
    Forma generale: A·x² + B·xy + C·y² + D·x + E·y + F = 0
    
    Esempi accettati:
        "x^2 + y^2 = 1"           → A=1, B=0, C=1, D=0, E=0, F=-1
        "x^2/4 + y^2/9 = 1"       → A=1/4, B=0, C=1/9, D=0, E=0, F=-1
        "y = x^2"                 → A=1, B=0, C=0, D=0, E=-1, F=0
        "x^2 - y^2 = 1"           → A=1, B=0, C=-1, D=0, E=0, F=-1
        "3x^2 + 2xy + 3y^2 - 4x - 4y + 1 = 0"
    """
    return dict(zip('ABCDEF', _coefficienti(eq_str)))


# =============================================================================
# CLASSIFICAZIONE
# =============================================================================

def classify_conic(A: float, B: float, C: float, D: float, E: float, F: float) -> Dict[str, Any]:
    """
    Classifica una conica dal discriminante e dagli invarianti.
    
    Δ = B² - 4AC  (discriminante)
    - Δ < 0: ellisse (o circonferenza o punto o vuota)
    - Δ = 0: parabola (o rette parallele o vuota)
    - Δ > 0: iperbole (o rette incidenti)
    """
    delta = B * B - 4 * A * C
    # Determinante della matrice 3x3
    M = A * (C * F - E * E / 4) - (B / 2) * ((B / 2) * F - E * D / 4) + \
        (D / 2) * ((B / 2) * (E / 2) - C * D / 4)
    
    # Calcolo classico
    det = (A * (C * F - (E ** 2) / 4)
           - (B / 2) * ((B / 2) * F - (E * D) / 4)
           + (D / 2) * ((B / 2) * (E / 2) - C * D / 4))
    
    # Uso una formula più stabile: determinante matrice 3x3 simmetrica
    M3 = np.array([
        [A,     B / 2, D / 2],
        [B / 2, C,     E / 2],
        [D / 2, E / 2, F    ]
    ], dtype=float)
    det3 = np.linalg.det(M3)
    
    # Sotto-determinante 2x2
    det2 = A * C - (B / 2) ** 2
    
    if abs(delta) < 1e-9:
        # Parabola o degeneri
        if abs(det3) < 1e-9:
            return {'type': 'degenerate', 'subtype': 'parallele o coincidenti'}
        return {'type': 'parabola', 'subtype': ''}
    elif delta < 0:
        # Ellisse o circonferenza o punto o vuota
        if abs(A - C) < 1e-9 and abs(B) < 1e-9:
            if det3 < 0:
                return {'type': 'circonferenza', 'subtype': ''}
            elif abs(det3) < 1e-9:
                return {'type': 'punto', 'subtype': ''}
            else:
                return {'type': 'ellisse_immaginaria', 'subtype': ''}
        else:
            if det3 < 0:
                return {'type': 'ellisse', 'subtype': ''}
            elif abs(det3) < 1e-9:
                return {'type': 'punto', 'subtype': ''}
            else:
                return {'type': 'ellisse_immaginaria', 'subtype': ''}
    else:
        # Iperbole o rette incidenti
        if abs(det3) < 1e-9:
            return {'type': 'rette_incidenti', 'subtype': ''}
        return {'type': 'iperbole', 'subtype': ''}


# =============================================================================
# ANALISI CIRCONFERENZA
# =============================================================================

def analyze_circle(A: float, D: float, E: float, F: float) -> Dict[str, Any]:
    """Analizza una circonferenza data in forma x² + y² + Dx + Ey + F = 0."""
    # Normalizza (A = 1)
    if abs(A) < 1e-15:
        raise ValueError("Non è una circonferenza (A=0)")
    D, E, F = D / A, E / A, F / A
    
    cx = -D / 2
    cy = -E / 2
    r_sq = cx * cx + cy * cy - F
    
    if r_sq < 0:
        return {'success': False, 'error': 'Circonferenza immaginaria (raggio² < 0)'}
    
    r = float(np.sqrt(r_sq))
    
    steps = [
        f"\\text{{Circonferenza: }} x^2 + y^2 + {_format_latex_number(D)}x + {_format_latex_number(E)}y + {_format_latex_number(F)} = 0",
        f"\\text{{Centro: }} C = \\left({_format_latex_number(cx)}, {_format_latex_number(cy)}\\right)",
        f"\\text{{Raggio: }} r = {_format_latex_number(r)}",
        f"\\text{{Equazione canonica: }} (x - {_format_latex_number(cx)})^2 + (y - {_format_latex_number(cy)})^2 = {_format_latex_number(r_sq)}"
    ]
    
    return {
        'success': True,
        'type': 'circonferenza',
        'center': (cx, cy),
        'radius': r,
        'canonical': f"(x - {_format_latex_number(cx)})^2 + (y - {_format_latex_number(cy)})^2 = {_format_latex_number(r_sq)}",
        'steps': steps
    }


# =============================================================================
# ANALISI ELLISSE / IPERBOLE (assi paralleli)
# =============================================================================

def analyze_ellipse_hyperbola(
    A: float, C: float, D: float, E: float, F: float,
    conic_type: str
) -> Dict[str, Any]:
    """Analizza ellisse o iperbole con assi paralleli agli assi coordinati."""
    # Completa i quadrati
    # A x² + D x = A(x + D/(2A))² - D²/(4A)
    cx = -D / (2 * A)
    cy = -E / (2 * C)
    
    # Costante dopo completamento
    # F' = F - D²/(4A) - E²/(4C)
    F_prime = F - (D * D) / (4 * A) - (E * E) / (4 * C)
    
    # Ora: A(x - cx)² + C(y - cy)² + F' = 0
    # A(x - cx)² + C(y - cy)² = -F'
    
    K = -F_prime
    
    if conic_type == 'ellisse' or conic_type == 'circonferenza':
        # K > 0
        if K < 0:
            return {'success': False, 'error': 'Ellisse immaginaria'}
        
        a_sq = K / A if A > 0 else -K / A
        b_sq = K / C if C > 0 else -K / C
        
        # Assicura a >= b (semiasse maggiore)
        if a_sq < b_sq:
            a_sq, b_sq = b_sq, a_sq
            orientamento = 'verticale'
        else:
            orientamento = 'orizzontale'
        
        a = float(np.sqrt(abs(a_sq)))
        b = float(np.sqrt(abs(b_sq)))
        
        if a_sq <= b_sq:
            return {'success': False, 'error': 'Parametri non validi'}
        
        # Eccentricità
        if a_sq >= b_sq:
            c_sq = a_sq - b_sq
        else:
            c_sq = b_sq - a_sq
        c = float(np.sqrt(abs(c_sq))) if c_sq > 0 else 0
        e = c / a if a > 0 else 0
        
        # Fuochi
        if orientamento == 'orizzontale':
            f1 = (cx - c, cy)
            f2 = (cx + c, cy)
            vertici = [(cx - a, cy), (cx + a, cy)]
            vertici_minori = [(cx, cy - b), (cx, cy + b)]
        else:
            f1 = (cx, cy - c)
            f2 = (cx, cy + c)
            vertici = [(cx, cy - a), (cx, cy + a)]
            vertici_minori = [(cx - b, cy), (cx + b, cy)]
        
        canonical = f"\\frac{{(x - {_format_latex_number(cx)})^2}}{{{_format_latex_number(a_sq)}}} + \\frac{{(y - {_format_latex_number(cy)})^2}}{{{_format_latex_number(b_sq)}}} = 1"
        
        steps = [
            f"\\text{{Ellisse con centro }} C = ({_format_latex_number(cx)}, {_format_latex_number(cy)})",
            f"\\text{{Semiassi: }} a = {_format_latex_number(a)}, b = {_format_latex_number(b)}",
            f"\\text{{Orientamento: }} {orientamento}",
            f"\\text{{Eccentricità: }} e = {_format_latex_number(e)}",
            f"\\text{{Fuochi: }} F_1 = ({_format_latex_number(f1[0])}, {_format_latex_number(f1[1])}), F_2 = ({_format_latex_number(f2[0])}, {_format_latex_number(f2[1])})",
            f"\\text{{Equazione canonica: }} {canonical}"
        ]
        
        return {
            'success': True,
            'type': conic_type,
            'center': (cx, cy),
            'a': a,
            'b': b,
            'c': c,
            'eccentricity': e,
            'foci': [f1, f2],
            'vertices': vertici,
            'minor_vertices': vertici_minori,
            'orientation': orientamento,
            'canonical': canonical,
            'steps': steps
        }
    
    elif conic_type == 'iperbole':
        # A(x-cx)² + C(y-cy)² = K
        # Una delle due è positiva, l'altra negativa
        if K == 0:
            return {'success': False, 'error': 'Iperbole degenere'}
        
        a_sq = K / A
        b_sq = -K / C
        
        if a_sq > 0 and b_sq > 0:
            # Iperbole orizzontale: (x-cx)²/a² - (y-cy)²/b² = 1
            orientamento = 'orizzontale'
            a = float(np.sqrt(a_sq))
            b = float(np.sqrt(b_sq))
        else:
            # Iperbole verticale: (y-cy)²/b² - (x-cx)²/a² = 1
            orientamento = 'verticale'
            a_sq, b_sq = -K / C, K / A
            a = float(np.sqrt(abs(a_sq)))
            b = float(np.sqrt(abs(b_sq)))
        
        c_sq = a_sq + b_sq
        c = float(np.sqrt(abs(c_sq)))
        e = c / a if a > 0 else 0
        
        # Fuochi
        if orientamento == 'orizzontale':
            f1 = (cx - c, cy)
            f2 = (cx + c, cy)
            vertici = [(cx - a, cy), (cx + a, cy)]
            # Asintoti: y - cy = ±(b/a)(x - cx)
            asintoti = [
                f"y = {_format_latex_number(cy)} + \\frac{{{_format_latex_number(b)}}}{{{_format_latex_number(a)}}}(x - {_format_latex_number(cx)})",
                f"y = {_format_latex_number(cy)} - \\frac{{{_format_latex_number(b)}}}{{{_format_latex_number(a)}}}(x - {_format_latex_number(cx)})"
            ]
        else:
            f1 = (cx, cy - c)
            f2 = (cx, cy + c)
            vertici = [(cx, cy - a), (cx, cy + a)]
            asintoti = [
                f"y = {_format_latex_number(cy)} + \\frac{{{_format_latex_number(b)}}}{{{_format_latex_number(a)}}}(x - {_format_latex_number(cx)})",
                f"y = {_format_latex_number(cy)} - \\frac{{{_format_latex_number(b)}}}{{{_format_latex_number(a)}}}(x - {_format_latex_number(cx)})"
            ]
        
        if orientamento == 'orizzontale':
            canonical = f"\\frac{{(x - {_format_latex_number(cx)})^2}}{{{_format_latex_number(a_sq)}}} - \\frac{{(y - {_format_latex_number(cy)})^2}}{{{_format_latex_number(b_sq)}}} = 1"
        else:
            canonical = f"\\frac{{(y - {_format_latex_number(cy)})^2}}{{{_format_latex_number(a_sq)}}} - \\frac{{(x - {_format_latex_number(cx)})^2}}{{{_format_latex_number(b_sq)}}} = 1"
        
        steps = [
            f"\\text{{Iperbole con centro }} C = ({_format_latex_number(cx)}, {_format_latex_number(cy)})",
            f"\\text{{Semiassi: }} a = {_format_latex_number(a)}, b = {_format_latex_number(b)}",
            f"\\text{{Orientamento: }} {orientamento}",
            f"\\text{{Eccentricità: }} e = {_format_latex_number(e)}",
            f"\\text{{Fuochi: }} F_1 = ({_format_latex_number(f1[0])}, {_format_latex_number(f1[1])}), F_2 = ({_format_latex_number(f2[0])}, {_format_latex_number(f2[1])})",
            f"\\text{{Asintoti: }} {asintoti[0]} \\text{{ e }} {asintoti[1]}",
            f"\\text{{Equazione canonica: }} {canonical}"
        ]
        
        return {
            'success': True,
            'type': 'iperbole',
            'center': (cx, cy),
            'a': a,
            'b': b,
            'c': c,
            'eccentricity': e,
            'foci': [f1, f2],
            'vertices': vertici,
            'orientation': orientamento,
            'asymptotes': asintoti,
            'canonical': canonical,
            'steps': steps
        }
    
    return {'success': False, 'error': f'Tipo non supportato: {conic_type}'}


# =============================================================================
# ANALISI PARABOLA
# =============================================================================

def analyze_parabola(
    A: float, B: float, C: float, D: float, E: float, F: float
) -> Dict[str, Any]:
    """
    Analizza una parabola con asse parallelo a x o y.
    
    - Asse verticale: y = ax² + bx + c
    - Asse orizzontale: x = ay² + by + c
    """
    if abs(A) < 1e-9 and abs(C) > 1e-9:
        # y² + ... → parabola orizzontale
        # C y² + D x + E y + F = 0
        if abs(D) < 1e-12:
            return {'success': False, 'error': 'Parabola degenere'}
        
        # Porta a forma: y² + (E/C) y = -(D/C) x - (F/C)
        E2 = E / C
        D2 = D / C
        F2 = F / C
        
        # y² + E2 y = -D2 x - F2
        # (y + E2/2)² - E2²/4 = -D2 x - F2
        # (y + E2/2)² = -D2 x - F2 + E2²/4
        # (y + E2/2)² = -D2(x + (F2 - E2²/4)/D2)
        
        ky = -E2 / 2  # coordinata y del vertice
        kx = -F2 / D2 + E2 * E2 / (4 * D2) if abs(D2) > 1e-12 else 0
        # Semplifico: vertice (Vx, Vy)
        Vx = -(F2 - E2 * E2 / 4) / D2
        Vy = ky
        
        p = -D2 / 4  # parametro
        if abs(p) < 1e-12:
            return {'success': False, 'error': 'Parabola degenere (p=0)'}
        
        # Fuoco: (Vx + p, Vy)
        focus = (Vx + p, Vy)
        # Direttrice: x = Vx - p
        directrix = f"x = {_format_latex_number(Vx - p)}"
        # Asse: y = Vy
        axis = f"y = {_format_latex_number(Vy)}"
        orientamento = 'orizzontale'
        apertura = 'destra' if p > 0 else 'sinistra'
        
        canonical = f"(y - {_format_latex_number(Vy)})^2 = {_format_latex_number(4*p)}(x - {_format_latex_number(Vx)})"
        
        steps = [
            f"\\text{{Parabola con vertice }} V = ({_format_latex_number(Vx)}, {_format_latex_number(Vy)})",
            f"\\text{{Asse: }} {axis}",
            f"\\text{{Apertura: }} {apertura}",
            f"\\text{{Parametro: }} p = {_format_latex_number(p)}",
            f"\\text{{Fuoco: }} F = ({_format_latex_number(focus[0])}, {_format_latex_number(focus[1])})",
            f"\\text{{Direttrice: }} {directrix}",
            f"\\text{{Equazione canonica: }} {canonical}"
        ]
        
        return {
            'success': True,
            'type': 'parabola',
            'vertex': (Vx, Vy),
            'focus': focus,
            'directrix': directrix,
            'axis': axis,
            'orientation': orientamento,
            'opening': apertura,
            'p': p,
            'canonical': canonical,
            'steps': steps
        }
    
    elif abs(C) < 1e-9 and abs(A) > 1e-9:
        # x² + ... → parabola verticale
        # A x² + D x + E y + F = 0
        # y = -(A/E)x² - (D/E)x - (F/E)
        if abs(E) < 1e-12:
            return {'success': False, 'error': 'Parabola degenere'}
        
        a_coef = -A / E
        b_coef = -D / E
        c_coef = -F / E
        
        # Vertice: x = -b/(2a), y = c - b²/(4a)
        Vx = -b_coef / (2 * a_coef)
        Vy = c_coef - b_coef * b_coef / (4 * a_coef)
        
        # p = 1/(4a)
        p = 1 / (4 * a_coef) if abs(a_coef) > 1e-12 else 0
        
        # Fuoco: (Vx, Vy + p)
        focus = (Vx, Vy + p)
        # Direttrice: y = Vy - p
        directrix = f"y = {_format_latex_number(Vy - p)}"
        axis = f"x = {_format_latex_number(Vx)}"
        orientamento = 'verticale'
        apertura = 'alto' if p > 0 else 'basso'
        
        canonical = f"(x - {_format_latex_number(Vx)})^2 = {_format_latex_number(4*p)}(y - {_format_latex_number(Vy)})"
        
        steps = [
            f"\\text{{Parabola con vertice }} V = ({_format_latex_number(Vx)}, {_format_latex_number(Vy)})",
            f"\\text{{Asse: }} {axis}",
            f"\\text{{Apertura: }} {apertura}",
            f"\\text{{Parametro: }} p = {_format_latex_number(p)}",
            f"\\text{{Fuoco: }} F = ({_format_latex_number(focus[0])}, {_format_latex_number(focus[1])})",
            f"\\text{{Direttrice: }} {directrix}",
            f"\\text{{Equazione canonica: }} {canonical}"
        ]
        
        return {
            'success': True,
            'type': 'parabola',
            'vertex': (Vx, Vy),
            'focus': focus,
            'directrix': directrix,
            'axis': axis,
            'orientation': orientamento,
            'opening': apertura,
            'p': p,
            'canonical': canonical,
            'steps': steps
        }
    return {'success': False, 'error': 'Parabola con termine xy non supportata'}


# =============================================================================
# CONICHE RUOTATE (termine xy) E LETTURA SICURA DELL'EQUAZIONE
# =============================================================================

X, Y = sp.symbols('x y')
EPS = 1e-9


def _coefficienti(testo):
    t = testo.strip().replace('²', '^2').replace('−', '-').replace('X', 'x').replace('Y', 'y')
    # parse_expr usa eval: si accettano solo caratteri e nomi previsti
    if len(t) > 200 or not re.fullmatch(r'(?:sqrt|pi|[0-9xy+\-*/^().=\s])+', t):
        raise ValueError("Caratteri non ammessi nell'equazione")
    # niente potenze a catena, esponenti tra parentesi o a due cifre (bloccherebbero il server)
    pot = t.replace('**', '^')
    if re.search(r'\^\s*(\(|\d{2,}|\d+\s*\^)', pot) or t.count('=') > 1:
        raise ValueError('Equazione non valida')
    sx, _, dx = t.partition('=')
    tr = standard_transformations + (implicit_multiplication_application, convert_xor)
    f = parse_expr(sx, transformations=tr) - parse_expr(dx or '0', transformations=tr)
    p = sp.Poly(sp.expand(f), X, Y)
    if p.total_degree() != 2:
        raise ValueError("L'equazione deve essere di secondo grado in x e y")
    return [float(p.coeff_monomial(m)) for m in (X**2, X*Y, Y**2, X, Y, 1)]


def _n(v):
    v = 0.0 if abs(v) < EPS else float(v)
    return f'{v:.4g}'


def _p(p):
    return (0.0 if abs(p[0]) < EPS else float(p[0]), 0.0 if abs(p[1]) < EPS else float(p[1]))


def _meno(var, v):
    return var if abs(v) < EPS else f"({var} {'-' if v > 0 else '+'} {_n(abs(v))})"


def _retta(punto, direzione):
    """Equazione LaTeX della retta per 'punto' con vettore direzione dato."""
    (px, py), (dx, dy) = punto, direzione
    if abs(dx) < EPS:
        return f'x = {_n(px)}'
    m = dy / dx
    q = py - m * px
    if abs(m) < EPS:
        return f'y = {_n(q)}'
    return f"y = {_n(m)}x" + ('' if abs(q) < EPS else f" {'+' if q > 0 else '-'} {_n(abs(q))}")


def _traccia(punti, nome, colore, **extra):
    d = {'x': [None if np.isnan(v) else float(v) for v in punti[0]],
         'y': [None if np.isnan(v) else float(v) for v in punti[1]],
         'type': 'scatter', 'mode': 'lines', 'name': nome, 'line': {'color': colore, 'width': 2.5}}
    d.update(extra)
    return d


def _marker(punti, nome, colore):
    return {'x': [p[0] for p in punti], 'y': [p[1] for p in punti], 'type': 'scatter',
            'mode': 'markers', 'name': nome, 'marker': {'symbol': 'x', 'size': 9, 'color': colore}}


def _analizza_ruotata(testo):
    try:
        A, B, C, D, E, F = _coefficienti(testo)
    except Exception as err:
        return {'success': False, 'error': str(err)}

    M = np.array([[A, B / 2], [B / 2, C]])
    N = np.array([[A, B / 2, D / 2], [B / 2, C, E / 2], [D / 2, E / 2, F]])
    scala = max(1.0, np.abs(N).max())
    if abs(np.linalg.det(N)) < EPS * scala**3:
        return {'success': False, 'error': 'Conica degenere (rette, punto o insieme vuoto)'}

    delta = B * B - 4 * A * C
    valori, vettori = np.linalg.eigh(M)
    passi = [rf'A={_n(A)},\ B={_n(B)},\ C={_n(C)},\ D={_n(D)},\ E={_n(E)},\ F={_n(F)}',
             rf'\Delta = B^2-4AC = {_n(delta)}']
    ris = {'success': True}
    tracce = []

    if abs(delta) > EPS * scala**2:
        centro = np.linalg.solve(2 * M, [-D, -E])
        k = F + (D * centro[0] + E * centro[1]) / 2  # valore nel centro
        passi.append(rf'C = ({_n(centro[0])},\ {_n(centro[1])})')
        q = -k / valori  # forma u^2/q0 + v^2/q1 = 1
        ris['center'] = _p(centro)

        if delta < 0:
            if q.min() <= 0:
                return {'success': False, 'error': 'Nessun punto reale'}
            i = int(np.argmax(q))
            a, b = np.sqrt(q[i]), np.sqrt(q[1 - i])
            u, v = vettori[:, i], vettori[:, 1 - i]
            t = np.linspace(0, 2 * np.pi, 400)
            curva = centro[:, None] + np.outer(u, a * np.cos(t)) + np.outer(v, b * np.sin(t))
            tracce.append(_traccia(curva, 'Conica', '#f59e0b'))
            if abs(a - b) < 1e-7 * a:
                ris.update(type='circonferenza', radius=float(a),
                           canonical=rf"{_meno('x', centro[0])}^2 + {_meno('y', centro[1])}^2 = {_n(a*a)}")
                tracce.append(_marker([_p(centro)], 'Centro', '#111827'))
            else:
                c = np.sqrt(a * a - b * b)
                fuochi = [_p(centro - c * u), _p(centro + c * u)]
                ris.update(type='ellisse', a=float(a), b=float(b), eccentricity=float(c / a), foci=fuochi,
                           canonical=rf'\frac{{u^2}}{{{_n(a*a)}}} + \frac{{v^2}}{{{_n(b*b)}}} = 1')
                vertici = [_p(centro - a * u), _p(centro + a * u)]
                ris.update(vertices=vertici, minor_vertices=[_p(centro - b * v), _p(centro + b * v)])
                tracce += [_marker([_p(centro)], 'Centro', '#111827'), _marker(fuochi, 'Fuochi', '#dc2626'),
                           _marker(vertici + ris['minor_vertices'], 'Vertici', '#16a34a')]
                if abs(B) < EPS:
                    den = (a * a, b * b) if abs(u[0]) > 0.5 else (b * b, a * a)
                    ris['canonical'] = (rf"\frac{{{_meno('x', centro[0])}^2}}{{{_n(den[0])}}} + "
                                        rf"\frac{{{_meno('y', centro[1])}^2}}{{{_n(den[1])}}} = 1")
        else:
            i = int(np.argmax(q))  # asse trasverso: q positivo
            a, b = np.sqrt(q[i]), np.sqrt(-q[1 - i])
            u, v = vettori[:, i], vettori[:, 1 - i]
            c = np.sqrt(a * a + b * b)
            fuochi = [_p(centro - c * u), _p(centro + c * u)]
            t = np.linspace(-3, 3, 300)
            for s in (1, -1):
                curva = centro[:, None] + np.outer(u, s * a * np.cosh(t)) + np.outer(v, b * np.sinh(t))
                tracce.append(_traccia(curva, 'Conica', '#f59e0b', showlegend=s == 1))
            direzioni = [a * u + b * v, a * u - b * v]
            for d in direzioni:
                retta = centro[:, None] + np.outer(d, [-12, 12])
                tracce.append(_traccia(retta, 'Asintoto', '#9ca3af', line={'color': '#9ca3af', 'dash': 'dash'}))
            tracce += [_marker([_p(centro)], 'Centro', '#111827'), _marker(fuochi, 'Fuochi', '#dc2626')]
            ris.update(type='iperbole', a=float(a), b=float(b), eccentricity=float(c / a), foci=fuochi,
                       asymptotes=[_retta(centro, d) for d in direzioni],
                       canonical=rf'\frac{{u^2}}{{{_n(a*a)}}} - \frac{{v^2}}{{{_n(b*b)}}} = 1')
            vertici = [_p(centro - a * u), _p(centro + a * u)]
            ris['vertices'] = vertici
            tracce.append(_marker(vertici, 'Vertici', '#16a34a'))
            if abs(B) < EPS:
                nomi = ('x', 'y') if abs(u[0]) > 0.5 else ('y', 'x')
                k0, k1 = (centro[0], centro[1]) if nomi[0] == 'x' else (centro[1], centro[0])
                ris['canonical'] = (rf"\frac{{{_meno(nomi[0], k0)}^2}}{{{_n(a*a)}}} - "
                                    rf"\frac{{{_meno(nomi[1], k1)}^2}}{{{_n(b*b)}}} = 1")
    else:
        i = int(np.argmax(np.abs(valori)))
        lam, n, u = valori[i], vettori[:, i], vettori[:, 1 - i]  # u = direzione dell'asse
        d_n, d_u = np.dot([D, E], n), np.dot([D, E], u)
        s0 = -d_n / (2 * lam)
        t0 = -(F - lam * s0**2) / d_u
        vertice = s0 * n + t0 * u
        p = -d_u / lam  # (s - s0)^2 = p (t - t0)
        verso = u * np.sign(p)
        fuoco = vertice + u * p / 4
        base = vertice - u * p / 4  # punto della direttrice
        h = 4 * abs(p) + 4
        s = np.linspace(-h, h, 500)
        curva = vertice[:, None] + np.outer(n, s) + np.outer(u, s**2 / p)
        tracce.append(_traccia(curva, 'Conica', '#f59e0b'))
        tracce.append(_traccia(base[:, None] + np.outer(n, [-h, h]), 'Direttrice', '#9ca3af',
                               line={'color': '#9ca3af', 'dash': 'dash'}))
        tracce += [_marker([_p(vertice)], 'Vertice', '#111827'), _marker([_p(fuoco)], 'Fuoco', '#dc2626')]
        ris.update(type='parabola', vertex=_p(vertice), focus=_p(fuoco),
                   directrix=_retta(base, n), axis=_retta(vertice, u),
                   opening=rf'\text{{direzione }} ({_n(verso[0])},\ {_n(verso[1])})',
                   canonical=rf'v^2 = {_n(abs(p))}\,u')

        if abs(B) < EPS:
            if abs(u[1]) > 0.5:  # asse verticale
                ris['canonical'] = rf"{_meno('x', vertice[0])}^2 = {_n(p * u[1])}{_meno('y', vertice[1])}"
                lato = 'alto' if verso[1] > 0 else 'basso'
            else:
                ris['canonical'] = rf"{_meno('y', vertice[1])}^2 = {_n(p * u[0])}{_meno('x', vertice[0])}"
                lato = 'destra' if verso[0] > 0 else 'sinistra'
            ris['opening'] = rf'\text{{{lato}}}'

    ris['coefficients'] = dict(zip('ABCDEF', (A, B, C, D, E, F)))
    ris['classification'] = {'type': ris['type'], 'subtype': ''}
    passi.append(rf"\text{{Tipo: {ris['type']}}}")
    ris['steps'] = passi
    ris['plot_data'] = {'multi_trace': True, 'traces': tracce, 'title': f"Conica: {ris['type']}", 'show_legend': True}
    return ris


# =============================================================================
# API PRINCIPALE
# =============================================================================

def analyze_conic(eq_str: str) -> Dict[str, Any]:
    """
    Analizza un'equazione di conica completa.
    
    Args:
        eq_str: equazione (es. "x^2 + y^2 = 1", "x^2/4 - y^2/9 = 1")
    
    Returns:
        dict con 'success', 'type', 'properties', 'steps', 'plot_data'
    """
    try:
        coeffs = parse_conic_equation(eq_str)
        A, B, C, D, E, F = coeffs['A'], coeffs['B'], coeffs['C'], coeffs['D'], coeffs['E'], coeffs['F']
        
        # Con il termine xy gli assi sono ruotati
        if abs(B) > 1e-9:
            return _analizza_ruotata(eq_str)
        
        # Classificazione
        classification = classify_conic(A, B, C, D, E, F)
        conic_type = classification['type']
        
        if conic_type in ('degenerate', 'punto', 'ellisse_immaginaria', 'rette_incidenti'):
            return {
                'success': False,
                'error': f"Conica degenere o non reale: {conic_type} ({classification.get('subtype', '')})",
                'classification': classification
            }
        
        # Analisi specifica
        if conic_type == 'circonferenza':
            result = analyze_circle(A, D, E, F)
        elif conic_type in ('ellisse',):
            result = analyze_ellipse_hyperbola(A, C, D, E, F, 'ellisse')
        elif conic_type == 'iperbole':
            result = analyze_ellipse_hyperbola(A, C, D, E, F, 'iperbole')
        elif conic_type == 'parabola':
            result = analyze_parabola(A, B, C, D, E, F)
        else:
            return {'success': False, 'error': f'Tipo non gestito: {conic_type}'}
        
        if not result.get('success'):
            return result
        
        # Genera plot data
        plot_data = _generate_conic_plot(A, B, C, D, E, F, result)
        
        result['coefficients'] = coeffs
        result['classification'] = classification
        result['plot_data'] = plot_data
        
        return result
    
    except Exception as e:
        traceback.print_exc()
        return {'success': False, 'error': f'Errore analisi conica: {e}'}


# =============================================================================
# GENERAZIONE PLOT
# =============================================================================

def _generate_conic_plot(A, B, C, D, E, F, result) -> Dict[str, Any]:
    """Genera i dati per il grafico della conica."""
    try:
        conic_type = result['type']
        
        # Determina range di visualizzazione
        if conic_type == 'circonferenza':
            cx, cy = result['center']
            r = result['radius']
            xmin, xmax = cx - 1.5 * r, cx + 1.5 * r
            ymin, ymax = cy - 1.5 * r, cy + 1.5 * r
        
        elif conic_type == 'ellisse':
            cx, cy = result['center']
            a = result['a']
            b = result['b']
            max_extent = max(a, b) * 1.5
            xmin, xmax = cx - max_extent, cx + max_extent
            ymin, ymax = cy - max_extent, cy + max_extent
        
        elif conic_type == 'iperbole':
            cx, cy = result['center']
            a = result['a']
            b = result['b']
            max_extent = max(a, b) * 2
            xmin, xmax = cx - max_extent, cx + max_extent
            ymin, ymax = cy - max_extent, cy + max_extent
        
        elif conic_type == 'parabola':
            vx, vy = result['vertex']
            p = abs(result['p']) if 'p' in result else 1
            extent = max(10, 5 * p)
            if result['orientation'] == 'verticale':
                xmin, xmax = vx - extent, vx + extent
                ymin, ymax = vy - extent / 2, vy + extent
            else:
                xmin, xmax = vx - extent / 2, vx + extent
                ymin, ymax = vy - extent, vy + extent
        
        else:
            xmin, xmax, ymin, ymax = -10, 10, -10, 10
        
                # Genera contorno con lambdify (VETTORIZZATO - veloce!)
        sp = _try_import_sympy()
        x_sym, y_sym = sp.symbols('x y', real=True)
        expr = A * x_sym**2 + B * x_sym * y_sym + C * y_sym**2 + D * x_sym + E * y_sym + F
        
        # Griglia per contorni (ridotta a 200x200 per velocità)
        n = 200
        x_vals = np.linspace(xmin, xmax, n)
        y_vals = np.linspace(ymin, ymax, n)
        X, Y = np.meshgrid(x_vals, y_vals)
        
        try:
            # Compila l'espressione in una funzione numpy VETTORIZZATA
            f = sp.lambdify((x_sym, y_sym), expr, modules=['numpy'])
            # Calcola TUTTI i punti in una volta sola (0.05 secondi invece di 160 secondi)
            Z = f(X, Y)
            # Gestisci NaN e infiniti
            Z = np.where(np.isfinite(Z), Z, np.nan)
        except Exception as e_lambdify:
            print(f"[conics] lambdify fallita: {e_lambdify}, fallback a 0")
            Z = np.zeros_like(X)
        
        # Usa Plotly contour
        contour_trace = {
            'type': 'contour',
            'x': x_vals.tolist(),
            'y': y_vals.tolist(),
            'z': Z.tolist(),
            'contours': {
                'type': 'constraint',
                'operation': '=',
                'value': 0
            },
            'line': {'color': '#8b5cf6', 'width': 3},
            'showscale': False,
            'name': 'Conica'
        }
        
        # Aggiungi punti notevoli
        markers = []
        marker_labels = []
        marker_colors = []
        
        if 'center' in result and result['center']:
            markers.append(result['center'])
            marker_labels.append('Centro')
            marker_colors.append('#e74c3c')
        
        if 'vertex' in result and result['vertex']:
            markers.append(result['vertex'])
            marker_labels.append('Vertice')
            marker_colors.append('#e74c3c')
        
        if 'foci' in result and result['foci']:
            for i, f in enumerate(result['foci'], 1):
                markers.append(f)
                marker_labels.append(f'Fuoco {i}')
                marker_colors.append('#f39c12')
        elif 'focus' in result and result['focus']:
            markers.append(result['focus'])
            marker_labels.append('Fuoco')
            marker_colors.append('#f39c12')
        
        if 'vertices' in result and result['vertices']:
            for i, v in enumerate(result['vertices'], 1):
                markers.append(v)
                marker_labels.append(f'Vertice {i}')
                marker_colors.append('#27ae60')
        
        # Crea tracce
        traces = [contour_trace]
        
        if markers:
            mx = [m[0] for m in markers]
            my = [m[1] for m in markers]
            traces.append({
                'type': 'scatter',
                'x': mx,
                'y': my,
                'mode': 'markers+text',
                'text': marker_labels,
                'textposition': 'top center',
                'marker': {
                    'color': marker_colors,
                    'size': 12,
                    'symbol': 'x',
                    'line': {'width': 2, 'color': 'white'}
                },
                'textfont': {'size': 10},
                'name': 'Punti notevoli',
                'showlegend': False
            })
        
        # Asintoti (iperbole)
        if 'asymptotes' in result and result.get('orientation'):
            cx, cy = result['center']
            a, b = result['a'], result['b']
            
            if result['orientation'] == 'orizzontale':
                x_asym = np.linspace(xmin, xmax, 100)
                y1 = cy + (b / a) * (x_asym - cx)
                y2 = cy - (b / a) * (x_asym - cx)
            else:
                x_asym = np.linspace(xmin, xmax, 100)
                y1 = cy + (b / a) * (x_asym - cx)
                y2 = cy - (b / a) * (x_asym - cx)
            
            traces.append({
                'type': 'scatter',
                'x': x_asym.tolist(),
                'y': y1.tolist(),
                'mode': 'lines',
                'line': {'color': '#94a3b8', 'width': 1, 'dash': 'dash'},
                'name': 'Asintoti',
                'showlegend': False
            })
            traces.append({
                'type': 'scatter',
                'x': x_asym.tolist(),
                'y': y2.tolist(),
                'mode': 'lines',
                'line': {'color': '#94a3b8', 'width': 1, 'dash': 'dash'},
                'name': 'Asintoti',
                'showlegend': False
            })
        
        # Direttrice (parabola)
        if 'directrix' in result and result['directrix']:
            # Estrai valore
            try:
                val = float(result['directrix'].split('=')[1].strip())
                if result['orientation'] == 'orizzontale':
                    traces.append({
                        'type': 'scatter',
                        'x': [val, val],
                        'y': [ymin, ymax],
                        'mode': 'lines',
                        'line': {'color': '#ec4899', 'width': 1.5, 'dash': 'dot'},
                        'name': 'Direttrice',
                        'showlegend': False
                    })
                else:
                    traces.append({
                        'type': 'scatter',
                        'x': [xmin, xmax],
                        'y': [val, val],
                        'mode': 'lines',
                        'line': {'color': '#ec4899', 'width': 1.5, 'dash': 'dot'},
                        'name': 'Direttrice',
                        'showlegend': False
                    })
            except:
                pass
        
        return {
            'is_3d': False,
            'multi_trace': True,
            'traces': traces,
            'title': f"Conica: {result.get('type', 'sconosciuta')}",
            'x_range': [xmin, xmax],
            'y_range': [ymin, ymax],
            'show_legend': False
        }
    
    except Exception as e:
        print(f"[conics] errore plot: {e}")
        traceback.print_exc()
        return {'is_3d': False}