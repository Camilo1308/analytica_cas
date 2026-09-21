"""
Risolutore di disequazioni (lineari, quadratiche, razionali, con valore assoluto,
esponenziali, logaritmiche, trigonometriche, periodiche).

Strategie:
1. Parsing con sympy
2. Risoluzione simbolica con solveset (gestisce periodiche e ImageSet)
3. Fallback a solve_univariate_inequality per casi non coperti da solveset
4. Determinazione dell'insieme soluzione (intervalli o periodico)
5. Output in LaTeX + notazione intervalli + notazione k ∈ ℤ per periodiche
"""

import traceback
from typing import Dict, Any, List, Optional, Tuple


def _try_import_sympy():
    try:
        import sympy as sp
        return sp
    except ImportError:
        return None


# =============================================================================
# FORMATTAZIONE
# =============================================================================

def _format_interval_latex(a, b, include_a: bool, include_b: bool, sp) -> str:
    """Formatta un intervallo in LaTeX."""
    left = "[" if include_a else "("
    right = "]" if include_b else ")"

    a_str = "-\\infty" if a == -sp.oo else sp.latex(a)
    b_str = "+\\infty" if b == sp.oo else sp.latex(b)

    # Intervallo degenere (punto singolo)
    if a == b:
        if include_a and include_b:
            return f"\\left\\{{{sp.latex(a)}\\right\\}}"
        return "\\emptyset"

    return f"{left}{a_str},\\, {b_str}{right}"


def _format_imageset(iset, sp) -> Optional[str]:
    """
    Formatta un singolo ImageSet come 'a + kT' (se lineare in k).
    Restituisce None se non riesce.
    """
    try:
        lam = iset.lamda
        # Prova a valutare lam(0), lam(1), lam(2) per riconoscere il pattern lineare
        p0 = sp.simplify(lam(0))
        p1 = sp.simplify(lam(1))
        p2 = sp.simplify(lam(2))
        diff = sp.simplify(p1 - p0)

        # Verifica linearità: lam(2) == p0 + 2*diff ?
        if sp.simplify(p2 - (p0 + 2 * diff)) == 0:
            if diff == 0:
                return sp.latex(p0)
            if p0 == 0:
                return f"{sp.latex(diff)}k"
            return f"{sp.latex(p0)} + {sp.latex(diff)}k"
    except Exception:
        pass
    return None


def _format_periodic_latex(sol_set, var, sp) -> Tuple[Optional[str], Optional[str]]:
    """
    Formatta una soluzione periodica (ImageSet o Union di ImageSet/FiniteSet)
    in LaTeX con notazione k ∈ ℤ.

    Restituisce (latex, testo) oppure (None, None) se non riesce.
    """
    from sympy import ImageSet, Union, FiniteSet

    def _collect_parts(s):
        """Raccoglie le parti (ImageSet o FiniteSet) in una lista di stringhe."""
        parts_latex = []
        parts_txt = []

        if isinstance(s, ImageSet):
            body = _format_imageset(s, sp)
            if body is None:
                return None
            parts_latex.append(f"{var} = {body}")
            parts_txt.append(f"{var} = {body}")

        elif isinstance(s, FiniteSet):
            for pt in s.args:
                parts_latex.append(f"{var} = {sp.latex(pt)}")
                parts_txt.append(f"{var} = {pt}")

        elif isinstance(s, Union):
            for arg in s.args:
                sub = _collect_parts(arg)
                if sub is None:
                    return None
                parts_latex.extend(sub[0])
                parts_txt.extend(sub[1])

        else:
            return None

        return (parts_latex, parts_txt)

    collected = _collect_parts(sol_set)
    if collected is None or not collected[0]:
        return (None, None)

    parts_latex, parts_txt = collected

    latex = (
        f"\\left\\{{ {var} \\in \\mathbb{{R}} \\;\\middle|\\; "
        + " \\;\\vee\\; ".join(parts_latex)
        + ",\\; k \\in \\mathbb{{Z}} \\right\\}"
    )
    txt = " ∨ ".join(parts_txt) + ", k ∈ ℤ"
    return (latex, txt)


def _set_to_intervals_latex(solution_set, var, sp) -> Tuple[str, str]:
    """
    Converte un oggetto Set di sympy in una stringa LaTeX + notazione intervalli.
    Gestisce: Interval, Union, FiniteSet, EmptySet, Reals, ImageSet, Complement.
    """
    try:
        from sympy import (
            Interval, Union, FiniteSet, EmptySet, oo, ImageSet, Complement
        )

        # --- Caso periodico (ImageSet o Union con ImageSet) ---
        if isinstance(solution_set, ImageSet):
            latex, txt = _format_periodic_latex(solution_set, var, sp)
            if latex:
                return (latex, txt)

        if isinstance(solution_set, Union):
            has_imageset = any(
                isinstance(arg, ImageSet) for arg in solution_set.args
            )
            if has_imageset:
                latex, txt = _format_periodic_latex(solution_set, var, sp)
                if latex:
                    return (latex, txt)

        # --- Insieme vuoto ---
        if solution_set == sp.S.EmptySet:
            return ("\\emptyset", "∅")

        # --- Tutti i reali ---
        if solution_set == sp.S.Reals:
            return ("\\mathbb{R}", "(-∞, +∞)")

        # --- Intervallo singolo ---
        if isinstance(solution_set, Interval):
            a, b = solution_set.start, solution_set.end
            la = solution_set.left_open is False
            lb = solution_set.right_open is False
            latex = _format_interval_latex(a, b, la, lb, sp)
            left = "[" if la else "("
            right = "]" if lb else ")"
            a_txt = "-∞" if a == -oo else str(a)
            b_txt = "+∞" if b == oo else str(b)
            return (latex, f"{left}{a_txt}, {b_txt}{right}")

        # --- Unione di intervalli/FiniteSet ---
        if isinstance(solution_set, Union):
            intervals_latex = []
            intervals_txt = []
            for arg in solution_set.args:
                if isinstance(arg, Interval):
                    a, b = arg.start, arg.end
                    la = arg.left_open is False
                    lb = arg.right_open is False
                    intervals_latex.append(
                        _format_interval_latex(a, b, la, lb, sp)
                    )
                    left = "[" if la else "("
                    right = "]" if lb else ")"
                    a_txt = "-∞" if a == -oo else str(a)
                    b_txt = "+∞" if b == oo else str(b)
                    intervals_txt.append(f"{left}{a_txt}, {b_txt}{right}")
                elif isinstance(arg, FiniteSet):
                    for pt in arg.args:
                        intervals_latex.append(
                            f"\\left\\{{{sp.latex(pt)}\\right\\}}"
                        )
                        intervals_txt.append(f"{{{pt}}}")
            return ("\\cup ".join(intervals_latex),
                    " ∪ ".join(intervals_txt))

        # --- Complement (es. ℝ \ {punti}) per != ---
        if isinstance(solution_set, Complement):
            base = solution_set.args[0]
            removed = solution_set.args[1]
            if base == sp.S.Reals:
                if isinstance(removed, FiniteSet):
                    pts = list(removed.args)
                    pts_latex = ", ".join(sp.latex(p) for p in pts)
                    pts_txt = ", ".join(str(p) for p in pts)
                    return (
                        f"\\mathbb{{R}} \\setminus "
                        f"\\left\\{{{pts_latex}\\right\\}}",
                        f"ℝ \\ {{{pts_txt}}}"
                    )
                if isinstance(removed, Interval):
                    # Raro: ℝ \ [a, b]
                    a, b = removed.start, removed.end
                    return (
                        f"(-\\infty, {sp.latex(a)}) \\cup "
                        f"({sp.latex(b)}, +\\infty)",
                        f"(-∞, {a}) ∪ ({b}, +∞)"
                    )

        # --- FiniteSet puro (punti isolati non periodici) ---
        if isinstance(solution_set, FiniteSet):
            pts_latex = ", ".join(sp.latex(p) for p in solution_set.args)
            pts_txt = ", ".join(str(p) for p in solution_set.args)
            return (
                f"\\left\\{{{pts_latex}\\right\\}}",
                f"{{{pts_txt}}}"
            )

        # --- Fallback ---
        return (sp.latex(solution_set), str(solution_set))

    except Exception as e:
        print(f"[ineq] errore conversione set: {e}")
        try:
            return (sp.latex(solution_set), str(solution_set))
        except Exception:
            return ("\\text{?}", "?")


def _is_periodic_solution(solution_set, sp) -> bool:
    """Verifica se la soluzione contiene ImageSet (periodica)."""
    from sympy import ImageSet, Union
    if isinstance(solution_set, ImageSet):
        return True
    if isinstance(solution_set, Union):
        return any(isinstance(arg, ImageSet) for arg in solution_set.args)
    return False


# =============================================================================
# RISOLUZIONE
# =============================================================================

def solve_inequality(expr_str: str, var: str = 'x',
                     kind: str = 'lt') -> Dict[str, Any]:
    """
    Risolve una disequazione.

    Args:
        expr_str: espressione (es. "x^2 - 4", "sin(x)", "1/(x-1)")
        var: variabile (default 'x')
        kind: tipo di disequazione
            'lt'  → <  0
            'le'  → <= 0
            'gt'  → >  0
            'ge'  → >= 0
            'ne'  → != 0
            'eq'  → == 0

    Returns:
        dict con:
            - success: bool
            - result: stringa LaTeX completa
            - solution_set: rappresentazione testuale dell'insieme
            - intervals_latex: LaTeX dell'insieme soluzione
            - intervals_text: notazione intervalli leggibile
            - steps: lista di passaggi didattici
            - kind: tipo di disequazione
            - expression: LaTeX dell'espressione
            - periodic: True se la soluzione è periodica
            - method: 'solveset' o 'solve_univariate_inequality'
    """
    sp = _try_import_sympy()
    if sp is None:
        return {
            'success': False,
            'error': 'sympy non è installato. Esegui: pip install sympy'
        }

    try:
        x = sp.Symbol(var, real=True)

        # --- Parsing ---
        expr = sp.sympify(expr_str, locals={var: x})

        # --- Costruzione relazione ---
        rel_map = {
            'lt': (sp.Lt(expr, 0), "<"),
            'le': (sp.Le(expr, 0), "\\leq"),
            'gt': (sp.Gt(expr, 0), ">"),
            'ge': (sp.Ge(expr, 0), "\\geq"),
            'ne': (sp.Ne(expr, 0), "\\neq"),
            'eq': (sp.Eq(expr, 0), "="),
        }
        if kind not in rel_map:
            raise ValueError(f"Tipo disequazione non valido: {kind}")
        ineq, op_latex = rel_map[kind]

        # --- Passi didattici ---
        steps = [
            f"\\text{{Disequazione: }} {sp.latex(expr)} {op_latex} 0",
            f"\\text{{Variabile: }} {var}"
        ]

        # --- Tentativo 1: solveset (gestisce periodiche) ---
        solution = None
        method = None
        try:
            solution = sp.solveset(ineq, x, domain=sp.S.Reals)
            method = "solveset"
        except Exception as e:
            steps.append(
                f"\\text{{solveset fallito: {type(e).__name__}}}"
            )

        # --- Tentativo 2: fallback a solve_univariate_inequality ---
        if solution is None or solution == sp.S.EmptySet:
            try:
                solution_alt = sp.solve_univariate_inequality(
                    ineq, x, relational=False
                )
                # Usa il fallback solo se migliora (non-EmptySet)
                if solution is None or solution_alt != sp.S.EmptySet:
                    solution = solution_alt
                    method = "solve_univariate_inequality"
            except Exception:
                pass

        if solution is None:
            return {
                'success': False,
                'error': 'Impossibile risolvere la disequazione',
                'steps': steps
            }

        steps.append(f"\\text{{Metodo: }} \\texttt{{{method}}}")

        # --- Conversione in LaTeX + testo ---
        intervals_latex, intervals_text = _set_to_intervals_latex(
            solution, x, sp
        )

        # --- Rileva periodicità ---
        is_periodic = _is_periodic_solution(solution, sp)

        # --- Costruzione risultato ---
        if kind == 'ne':
            result_latex = (
                f"{var} \\neq \\text{{radici di }} {sp.latex(expr)}"
            )
        elif kind == 'eq':
            result_latex = (
                f"{sp.latex(expr)} = 0 "
                f"\\;\\Longrightarrow\\; {var} \\in {intervals_latex}"
            )
        else:
            result_latex = (
                f"{sp.latex(expr)} {op_latex} 0 "
                f"\\;\\Longrightarrow\\; {var} \\in {intervals_latex}"
            )

        steps.append(f"\\text{{Insieme soluzione: }} {intervals_latex}")
        steps.append(
            f"\\text{{Notazione intervalli: }} \\texttt{{{intervals_text}}}"
        )

        if is_periodic:
            steps.append("\\text{Soluzione periodica (k ∈ ℤ)}")

        # --- Punti critici (zeri di expr) ---
        try:
            critical_points = sp.solve(expr, x)
            if critical_points:
                cp_latex = ", ".join(
                    [sp.latex(c) for c in critical_points[:10]]
                )
                steps.append(
                    f"\\text{{Punti critici (zeri di }} f\\text{{): }} "
                    f"{cp_latex}"
                )
        except Exception:
            pass

        return {
            'success': True,
            'result': result_latex,
            'solution_set': str(solution),
            'intervals_latex': intervals_latex,
            'intervals_text': intervals_text,
            'steps': steps,
            'kind': kind,
            'expression': sp.latex(expr),
            'periodic': is_periodic,
            'method': method
        }

    except Exception as e:
        traceback.print_exc()
        return {
            'success': False,
            'error': f'Errore nella risoluzione: {e}',
            'traceback': traceback.format_exc()
        }


def solve_inequality_from_string(ineq_str: str,
                                 var: str = 'x') -> Dict[str, Any]:
    """
    Risolve una disequazione passata come stringa completa.

    Esempi:
        "x^2 - 4 < 0"
        "x^2 - 4 <= 0"
        "1/(x-1) > 0"
        "abs(x-2) < 3"
        "exp(x) > 2"
        "log(x) < 1"
        "sin(x) > 0"
        "cos(x) <= 1/2"
        "tan(x) > 1"
        "x != 3"
    """
    sp = _try_import_sympy()
    if sp is None:
        return {'success': False, 'error': 'sympy non installato'}

    try:
        s = ineq_str.strip()

        # --- Rilevamento operatore (ordine importante!) ---
        # Prima i composti (<=, >=, !=, ==), poi i semplici (<, >)
        if '<=' in s:
            kind, parts = 'le', s.split('<=', 1)
        elif '>=' in s:
            kind, parts = 'ge', s.split('>=', 1)
        elif '!=' in s:
            kind, parts = 'ne', s.split('!=', 1)
        elif '==' in s:
            kind, parts = 'eq', s.split('==', 1)
        elif '<' in s:
            kind, parts = 'lt', s.split('<', 1)
        elif '>' in s:
            kind, parts = 'gt', s.split('>', 1)
        else:
            return {
                'success': False,
                'error': 'Nessun operatore di disequazione trovato'
            }

        if len(parts) != 2:
            return {
                'success': False,
                'error': 'Formato disequazione non valido'
            }

        left_str = parts[0].strip()
        right_str = parts[1].strip()

        # --- Sposta tutto a sinistra: f(x) <op> 0 ---
        x = sp.Symbol(var, real=True)
        left_expr = sp.sympify(left_str, locals={var: x})
        right_expr = sp.sympify(right_str, locals={var: x})
        expr = sp.simplify(left_expr - right_expr)

        # --- Risolvi ---
        return solve_inequality(str(expr), var, kind)

    except Exception as e:
        traceback.print_exc()
        return {'success': False, 'error': str(e)}


def analyze_inequality(expr_str: str, var: str = 'x') -> Dict[str, Any]:
    """
    Analisi completa: risolve la disequazione in tutte le forme
    (< 0, <= 0, > 0, >= 0) e restituisce i risultati.
    """
    sp = _try_import_sympy()
    if sp is None:
        return {'success': False, 'error': 'sympy non installato'}

    results = {}
    for kind in ['lt', 'le', 'gt', 'ge']:
        r = solve_inequality(expr_str, var, kind)
        results[kind] = r

    return {
        'success': True,
        'results': results,
        'expression': expr_str,
        'variable': var
    }


# =============================================================================
# TEST (esegui direttamente per verificare)
# =============================================================================

if __name__ == '__main__':
    test_cases = [
        ("x^2 - 4 < 0", 'x'),
        ("x^2 - 4 <= 0", 'x'),
        ("x^2 - 4 > 0", 'x'),
        ("1/(x-1) > 0", 'x'),
        ("1/(x-1) < 0", 'x'),
        ("abs(x-2) < 3", 'x'),
        ("exp(x) > 2", 'x'),
        ("log(x) < 1", 'x'),
        ("sin(x) > 0", 'x'),
        ("cos(x) <= 1/2", 'x'),
        ("tan(x) > 1", 'x'),
        ("sin(2*x) < 0", 'x'),
        ("cos(x) != 0", 'x'),
        ("x != 3", 'x'),
        ("x^2 + 1 > 0", 'x'),
        ("x^2 + 1 < 0", 'x'),
    ]

    for s, v in test_cases:
        print(f"\n{'='*60}")
        print(f"Test: {s}")
        print('='*60)
        r = solve_inequality_from_string(s, v)
        if r['success']:
            print(f"  Soluzione LaTeX: {r['intervals_latex']}")
            print(f"  Notazione:       {r['intervals_text']}")
            print(f"  Periodica:       {r.get('periodic', False)}")
            print(f"  Metodo:          {r.get('method', '?')}")
        else:
            print(f"  ERRORE: {r.get('error')}")