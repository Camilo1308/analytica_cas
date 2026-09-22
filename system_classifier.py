"""
SystemClassifier — Classifica un sistema di equazioni.

Tipi supportati:
    - 'linear'              : tutte le equazioni lineari nelle incognite
    - 'polynomial'          : polinomiale (grado > 1, senza trig/exp/log)
    - 'trigonometric'       : contiene funzioni trigonometriche
    - 'transcendental'      : contiene exp, log, sqrt, abs
    - 'differential'        : contiene derivate (y', y'', ...)
    - 'mixed'               : combinazione delle categorie
    - 'empty'               : nessuna equazione valida

Restituisce un dict con:
    - type              : str, tipo principale
    - subtypes          : list, tipi secondari rilevati
    - is_linear         : bool
    - has_trig          : bool
    - has_transcendental: bool
    - has_differential  : bool
    - degree            : int, grado massimo (per polinomiali)
    - n_equations       : int
    - n_variables       : int
    - is_square         : bool  (n_eq == n_var)
    - is_overdetermined : bool  (n_eq > n_var)
    - is_underdetermined: bool  (n_eq < n_var)
    - symbols           : list di sympy.Symbol
    - equations         : list di sympy.Eq (per differenziali: placeholder)
    - errors            : list di str
"""

import re
from typing import List, Dict, Any, Tuple

from input_normalizer import InputNormalizer, split_equation


# Funzioni che indicano un sistema trigonometrico
TRIG_FUNCTIONS = {
    'sin', 'cos', 'tan', 'sec', 'csc', 'cot',
    'asin', 'acos', 'atan', 'asec', 'acsc', 'acot',
}

# Funzioni che indicano un sistema trascendente
TRANSCENDENTAL_FUNCTIONS = {
    'exp', 'log', 'ln', 'sqrt', 'cbrt', 'abs',
    'sinh', 'cosh', 'tanh', 'sech', 'csch', 'coth',
    'asinh', 'acosh', 'atanh',
}


class SystemClassifier:
    """Classifica un sistema di equazioni."""

    @staticmethod
    def classify(equations_str: List[str],
                 variables: List[str],
                 sp=None) -> Dict[str, Any]:
        """
        Analizza il sistema e restituisce un dict di classificazione.
        """
        if sp is None:
            import sympy as sp

        result: Dict[str, Any] = {
            'type': 'empty',
            'subtypes': [],
            'is_linear': False,
            'has_trig': False,
            'has_transcendental': False,
            'has_differential': False,
            'degree': 0,
            'n_equations': 0,
            'n_variables': len(variables),
            'is_square': False,
            'is_overdetermined': False,
            'is_underdetermined': False,
            'symbols': [],
            'equations': [],
            'errors': [],
        }

        # ---------------------------------------------------------------------
        # 1) Simboli SymPy
        # ---------------------------------------------------------------------
        try:
            symbols = [sp.Symbol(v, real=True) for v in variables]
            sym_dict = {v: sym for v, sym in zip(variables, symbols)}
            result['symbols'] = symbols
        except Exception as e:
            result['errors'].append(f"Errore creazione simboli: {e}")
            return result

        # ---------------------------------------------------------------------
        # 2) Rilevamento preliminare di derivate (PRIMA del parsing)
        # ---------------------------------------------------------------------
        has_differential_prelim = False
        for eq_str in equations_str:
            if re.search(r"[a-zA-Z]\s*''", eq_str) or \
               re.search(r"[a-zA-Z]\s*'", eq_str) or \
               re.search(r"\bd[a-zA-Z]\s*/\s*d[a-zA-Z]\b", eq_str):
                has_differential_prelim = True
                break

        result['has_differential'] = has_differential_prelim

        # ---------------------------------------------------------------------
        # 3) Parsing delle equazioni
        #    Se differenziale, NON usare sp.sympify (y' non è sintassi valida).
        # ---------------------------------------------------------------------
        equations = []
        for eq_str in equations_str:
            eq_str = eq_str.strip()
            if not eq_str:
                continue

            if has_differential_prelim:
                # Placeholder: serve solo a far passare i check di "equazioni vuote"
                equations.append(sp.Eq(sp.Symbol('_diff_placeholder_'), 0))
                continue

            try:
                left_str, right_str = split_equation(eq_str)
                left_str = InputNormalizer.to_sympy(left_str)
                right_str = InputNormalizer.to_sympy(right_str)

                left = sp.sympify(left_str, locals=sym_dict)
                right = sp.sympify(right_str, locals=sym_dict)

                equations.append(sp.Eq(left, right))
            except Exception as e:
                result['errors'].append(
                    f"Errore parsing '{eq_str}': {e}"
                )

        result['equations'] = equations
        result['n_equations'] = len(equations)

        if not equations:
            return result

        # ---------------------------------------------------------------------
        # 4) Dimensioni
        # ---------------------------------------------------------------------
        n_eq = len(equations)
        n_var = len(symbols)
        result['is_square'] = (n_eq == n_var)
        result['is_overdetermined'] = (n_eq > n_var)
        result['is_underdetermined'] = (n_eq < n_var)

        # ---------------------------------------------------------------------
        # 5) Rilevamento funzioni speciali (dalla stringa originale)
        # ---------------------------------------------------------------------
        has_trig = False
        has_transcendental = False

        for eq_str in equations_str:
            tokens = set(re.findall(r'\b([a-zA-Z_]+)\s*\(', eq_str))

            if tokens & TRIG_FUNCTIONS:
                has_trig = True
            if tokens & TRANSCENDENTAL_FUNCTIONS:
                has_transcendental = True

        result['has_trig'] = has_trig
        result['has_transcendental'] = has_transcendental

        # ---------------------------------------------------------------------
        # 6) Se differenziale, salta l'analisi di linearità/grado
        # ---------------------------------------------------------------------
        if has_differential_prelim:
            result['type'] = 'differential'
            result['subtypes'] = ['differential']
            return result

        # ---------------------------------------------------------------------
        # 7) Analisi di linearità e grado (solo per equazioni non-differenziali)
        # ---------------------------------------------------------------------
        is_linear = SystemClassifier._check_linear(equations, symbols, sp)
        result['is_linear'] = is_linear

        if not is_linear and not has_trig and not has_transcendental:
            degree = SystemClassifier._max_degree(equations, symbols, sp)
            result['degree'] = degree

        # ---------------------------------------------------------------------
        # 8) Determina il tipo principale
        # ---------------------------------------------------------------------
        subtypes = []
        if has_trig:
            subtypes.append('trigonometric')
        if has_transcendental:
            subtypes.append('transcendental')
        if result['is_linear']:
            subtypes.append('linear')
        elif result['degree'] > 1:
            subtypes.append('polynomial')
        elif not has_trig and not has_transcendental:
            subtypes.append('polynomial')

        result['subtypes'] = subtypes

        if has_trig and (has_transcendental or not result['is_linear']):
            result['type'] = 'mixed'
        elif has_trig:
            result['type'] = 'trigonometric'
        elif has_transcendental:
            result['type'] = 'transcendental'
        elif result['is_linear']:
            result['type'] = 'linear'
        elif result['degree'] > 1:
            result['type'] = 'polynomial'
        else:
            result['type'] = 'generic'

        return result

    # -------------------------------------------------------------------------
    # HELPERS
    # -------------------------------------------------------------------------

    @staticmethod
    def _check_linear(equations, symbols, sp) -> bool:
        """Verifica se tutte le equazioni sono lineari nelle incognite."""
        try:
            for eq in equations:
                expr = eq.lhs - eq.rhs
                try:
                    poly = sp.Poly(expr, *symbols)
                    if not poly.is_linear:
                        return False
                except sp.PolynomialError:
                    return False
        except Exception:
            return False
        return True

    @staticmethod
    def _max_degree(equations, symbols, sp) -> int:
        """Calcola il grado massimo tra le equazioni (polinomiali)."""
        max_deg = 0
        for eq in equations:
            expr = eq.lhs - eq.rhs
            try:
                poly = sp.Poly(expr, *symbols)
                max_deg = max(max_deg, poly.total_degree())
            except Exception:
                continue
        return max_deg