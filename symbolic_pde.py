"""
Risolutore simbolico di equazioni alle derivate parziali (PDE).

Supporta:
- PDE separabili (metodo di separazione delle variabili)
- PDE del primo ordine lineari omogenee
- PDE del secondo ordine classiche (onde, calore, Laplace)
- Classificazione automatica del tipo di PDE
- Verifica delle soluzioni per sostituzione

Strategia:
1. Parse della PDE
2. Classificazione (ordine, lineare/non lineare, omogenea)
3. Tentativo con pdsolve (SymPy)
4. Fallback: separazione variabili manuale
5. Fallback finale: soluzione numerica (differenze finite) se richiesto
"""

import numpy as np
import re
import traceback
from typing import Dict, Any, List, Optional, Tuple


def _try_import_sympy():
    try:
        import sympy as sp
        return sp
    except ImportError:
        return None


# =============================================================================
# API PRINCIPALE
# =============================================================================

def solve_symbolic_pde(pde_str: str, u_name: str = 'u',
                       x_name: str = 'x', y_name: str = 'y',
                       extra_vars: Optional[List[str]] = None,
                       hint: Optional[str] = None) -> Dict[str, Any]:
    """
    Risolve simbolicamente una PDE.

    Parametri
    ---------
    pde_str : str
        PDE come stringa. Formati accettati:
        - "diff(u(x,y), x) = diff(u(x,y), y)"
        - "u_xx + u_yy = 0"  (notazione compatta per derivate parziali)
        - "u_x + u_y = 0"
        - "diff(u(x,y), x, 2) = c^2 * diff(u(x,y), y, 2)"
    u_name : str
        Nome della funzione incognita (default 'u')
    x_name : str
        Prima variabile indipendente (default 'x')
    y_name : str
        Seconda variabile indipendente (default 'y')
    extra_vars : list, opzionale
        Altre variabili indipendenti
    hint : str, opzionale
        Hint per pdsolve (es. 'linear', 'default', 'all')

    Ritorna
    -------
    dict con:
        - success: bool
        - solution: soluzione simbolica
        - solution_latex: LaTeX della soluzione
        - order: ordine della PDE
        - linear: bool (lineare)
        - homogeneous: bool (omogenea)
        - classification: dict con dettagli
        - steps: passaggi didattici
        - verification: esito verifica
        - separable: bool (se è separabile)
    """
    sp = _try_import_sympy()
    if sp is None:
        return {'success': False, 'error': 'sympy non installato'}

    try:
        # ---------------------------------------------------------------------
        # Setup variabili e funzione
        # ---------------------------------------------------------------------
        x = sp.Symbol(x_name, real=True)
        y = sp.Symbol(y_name, real=True)
        u = sp.Function(u_name)

        extra_syms = []
        if extra_vars:
            for v in extra_vars:
                extra_syms.append(sp.Symbol(v, real=True))

        all_vars = [x, y] + extra_syms
        u_expr = u(*all_vars)

        # ---------------------------------------------------------------------
        # Parse della PDE
        # ---------------------------------------------------------------------
        pde_str_clean = pde_str.strip()
        if '=' not in pde_str_clean:
            return {
                'success': False,
                'error': "Formato non valido: l'equazione deve contenere '='"
            }

        left_str, right_str = pde_str_clean.split('=', 1)

        left_expr = _parse_pde_expr(left_str, u, all_vars, u_name, sp)
        right_expr = _parse_pde_expr(right_str, u, all_vars, u_name, sp)

        pde_eq = sp.Eq(left_expr - right_expr, 0)

        steps = [
            f"\\text{{PDE: }} {sp.latex(pde_eq)}",
            f"\\text{{Funzione incognita: }} {u_name}({', '.join(str(v) for v in all_vars)})",
        ]

        # ---------------------------------------------------------------------
        # Classificazione
        # ---------------------------------------------------------------------
        classification = _classify_pde(pde_eq, u_expr, all_vars, sp)
        order = classification['order']
        steps.append(f"\\text{{Ordine: }} {order}")
        steps.append(f"\\text{{Tipo: {classification['type']}}}")
        if classification.get('linear'):
            steps.append("\\text{Lineare}")
        if classification.get('homogeneous'):
            steps.append("\\text{Omogenea}")

        # ---------------------------------------------------------------------
        # Tentativo 1: pdsolve di SymPy
        # ---------------------------------------------------------------------
        sol = None
        method_used = None

        try:
            if hint:
                sol = sp.pdsolve(pde_eq, u_expr, hint=hint)
            else:
                sol = sp.pdsolve(pde_eq, u_expr)
            method_used = "pdsolve"
            steps.append("\\text{Metodo: pdsolve}")
        except Exception as e_pdsolve:
            steps.append(f"\\text{{pdsolve fallito: {type(e_pdsolve).__name__}}}")

        # ---------------------------------------------------------------------
        # Tentativo 2: separazione delle variabili
        # ---------------------------------------------------------------------
        if sol is None or (hasattr(sol, 'lhs') and hasattr(sol, 'rhs') and sol.rhs == pde_eq):
            try:
                sep_result = _try_separation_of_variables(pde_eq, u_expr, all_vars, sp)
                if sep_result:
                    sol, sep_steps = sep_result
                    method_used = "Separazione variabili"
                    steps.append("\\text{Metodo: separazione delle variabili}")
                    steps.extend(sep_steps)
            except Exception as e_sep:
                steps.append(f"\\text{{Separazione fallita: {e_sep}}}")

        # ---------------------------------------------------------------------
        # Risultato
        # ---------------------------------------------------------------------
        if sol is None:
            return {
                'success': False,
                'error': 'PDE non risolvibile simbolicamente con i metodi disponibili',
                'steps': steps,
                'order': order,
                'classification': classification
            }

        # Verifica
        verification = _verify_pde_solution(pde_eq, sol, u_expr, all_vars, sp)

        if hasattr(sol, 'lhs') and hasattr(sol, 'rhs'):
            sol_latex = sp.latex(sol)
            sol_str = str(sol)
            sol_expr = sol.rhs
        else:
            sol_latex = sp.latex(sol)
            sol_str = str(sol)
            sol_expr = sol

        steps.append(f"\\text{{Soluzione: }} {sol_latex}")

        return {
            'success': True,
            'solution': sol_str,
            'solution_latex': sol_latex,
            'solution_expr': sol_expr,
            'order': order,
            'linear': classification.get('linear', False),
            'homogeneous': classification.get('homogeneous', False),
            'classification': classification,
            'method': method_used,
            'steps': steps,
            'verification': verification,
            'separable': classification.get('separable', False),
        }

    except Exception as e:
        traceback.print_exc()
        return {
            'success': False,
            'error': f'Errore nella risoluzione della PDE: {e}',
            'traceback': traceback.format_exc()
        }


# =============================================================================
# PARSING
# =============================================================================

def _parse_pde_expr(expr_str: str, u, all_vars, u_name: str, sp):
    """
    Converte una stringa PDE in espressione SymPy.
    Supporta notazioni:
    - diff(u(x,y), x) — notazione SymPy esplicita
    - u_x, u_y, u_xx, u_xy, ... — notazione compatta
    - u(x,y), u — chiamata o simbolo
    """
    s = expr_str.strip()
    x, y = all_vars[0], all_vars[1]

    # --- Notazione compatta: u_x, u_xx, u_xy, ecc. ---
    # Pattern: u seguita da _ e lettere (x, y, z...) ripetute
    def replace_compact_derivative(match):
        subscript = match.group(1)
        # Conta le occorrenze di ciascuna variabile
        counts = {}
        for ch in subscript:
            counts[ch] = counts.get(ch, 0) + 1

        # Costruisci Derivative
        deriv_args = []
        var_map = {}
        for i, v in enumerate(all_vars):
            var_map[str(v)] = v

        for var_char, n in counts.items():
            if var_char in var_map:
                deriv_args.append((var_map[var_char], n))

        if not deriv_args:
            return match.group(0)

        # Ordina per variabile
        deriv_str = ", ".join(f"({v}, {n})" for v, n in deriv_args)
        # Se una sola variabile, semplifica
        if len(deriv_args) == 1:
            v, n = deriv_args[0]
            if n == 1:
                return f"Derivative({u_name}({','.join(str(vv) for vv in all_vars)}), {v})"
            else:
                return f"Derivative({u_name}({','.join(str(vv) for vv in all_vars)}), ({v}, {n}))"
        else:
            return f"Derivative({u_name}({','.join(str(vv) for vv in all_vars)}), {deriv_str})"

    s = re.sub(rf"\b{u_name}_([a-zA-Z]+)\b", replace_compact_derivative, s)

    # --- Sostituisci u da sola con u(x, y, ...) ---
    var_list = ",".join(str(v) for v in all_vars)
    s = re.sub(rf"\b{u_name}\b(?!\s*[\(\_])", f"{u_name}({var_list})", s)

    # --- Pre-processamento: ^ → ** ---
    s = s.replace('^', '**')

    # --- Parse con sympy ---
    local_dict = {
        u_name: u,
        **{str(v): v for v in all_vars},
        'Derivative': sp.Derivative,
        'diff': sp.diff,
        'sin': sp.sin, 'cos': sp.cos, 'tan': sp.tan,
        'exp': sp.exp, 'log': sp.log, 'ln': sp.log,
        'sqrt': sp.sqrt, 'pi': sp.pi, 'e': sp.E,
        'sinh': sp.sinh, 'cosh': sp.cosh, 'tanh': sp.tanh,
    }

    try:
        return sp.sympify(s, locals=local_dict)
    except Exception as e:
        raise ValueError(f"Impossibile parsare '{expr_str}': {e}")


# =============================================================================
# CLASSIFICAZIONE
# =============================================================================

def _classify_pde(pde_eq, u_expr, all_vars, sp) -> Dict[str, Any]:
    """Classifica il tipo di PDE."""
    expr = pde_eq.lhs - pde_eq.rhs

    classification = {
        'order': 1,
        'type': 'PDE generica',
        'linear': False,
        'homogeneous': False,
        'separable': False,
    }

    # Ordine massimo
    max_order = 0
    derivatives_present = set()

    for node in sp.preorder_traversal(expr):
        if isinstance(node, sp.Derivative):
            if node.args[0] == u_expr:
                for arg in node.args[1:]:
                    if isinstance(arg, tuple) and len(arg) >= 2:
                        order = arg[1]
                        if isinstance(order, int):
                            max_order = max(max_order, order)
                            derivatives_present.add(str(arg[0]))
                    else:
                        max_order = max(max_order, 1)
                        derivatives_present.add(str(arg))

    classification['order'] = max(1, max_order)
    classification['derivatives_present'] = list(derivatives_present)

    # Lineare?
    is_linear = _is_linear_pde(expr, u_expr, sp)
    classification['linear'] = is_linear

    # Omogenea?
    is_homog = _is_homogeneous_pde(expr, u_expr, sp)
    classification['homogeneous'] = is_homog

    # Separabile? (euristica)
    is_sep = _is_separable_pde(expr, u_expr, all_vars, sp)
    classification['separable'] = is_sep

    # Tipo
    order = classification['order']
    if order == 1:
        if is_linear and is_homog:
            classification['type'] = '1° ordine lineare omogenea'
        elif is_linear:
            classification['type'] = '1° ordine lineare non omogenea'
        else:
            classification['type'] = '1° ordine non lineare'
    elif order == 2:
        # Verifica se è una delle PDE classiche
        classical = _detect_classical_pde(expr, u_expr, all_vars, sp)
        if classical:
            classification['type'] = classical
        elif is_linear and is_homog:
            classification['type'] = '2° ordine lineare omogenea'
        elif is_linear:
            classification['type'] = '2° ordine lineare non omogenea'
        else:
            classification['type'] = '2° ordine non lineare'
    else:
        classification['type'] = f'{order}° ordine'

    return classification


def _is_linear_pde(expr, u_expr, sp) -> bool:
    """Verifica se la PDE è lineare in u e sue derivate."""
    try:
        # Prendi tutte le derivate di u
        derivatives = set()
        for node in sp.preorder_traversal(expr):
            if isinstance(node, sp.Derivative) and node.args[0] == u_expr:
                derivatives.add(node)

        # Verifica che expr sia lineare rispetto a ogni derivata
        for d in derivatives:
            try:
                second_deriv = sp.diff(expr, d, 2)
                if sp.simplify(second_deriv) != 0:
                    return False
            except Exception:
                pass

        # Verifica lineare rispetto a u
        try:
            second_deriv = sp.diff(expr, u_expr, 2)
            if sp.simplify(second_deriv) != 0:
                return False
        except Exception:
            pass

        return True
    except Exception:
        return False


def _is_homogeneous_pde(expr, u_expr, sp) -> bool:
    """Verifica se la PDE è omogenea (nessun termine indipendente da u)."""
    try:
        # Sostituisci u e tutte le sue derivate con 0
        expr_at_zero = expr
        for node in list(sp.preorder_traversal(expr)):
            if isinstance(node, sp.Derivative) and node.args[0] == u_expr:
                expr_at_zero = expr_at_zero.subs(node, 0)
        expr_at_zero = expr_at_zero.subs(u_expr, 0)
        return sp.simplify(expr_at_zero) == 0
    except Exception:
        return False


def _is_separable_pde(expr, u_expr, all_vars, sp) -> bool:
    """
    Verifica se la PDE è separabile con u = X(x)·Y(y)·...
    Euristica: se le derivate miste sono assenti e i coefficienti
    non dipendono dalle variabili in modo incrociato.
    """
    try:
        # Verifica se ci sono derivate miste
        for node in sp.preorder_traversal(expr):
            if isinstance(node, sp.Derivative) and node.args[0] == u_expr:
                args = node.args[1:]
                vars_used = []
                for arg in args:
                    if isinstance(arg, tuple):
                        vars_used.append(str(arg[0]))
                    else:
                        vars_used.append(str(arg))
                # Se più di una variabile nella stessa derivata → non separabile
                if len(set(vars_used)) > 1:
                    return False

        # Se ci sono derivate pure in variabili diverse → probabilmente separabile
        vars_with_derivatives = set()
        for node in sp.preorder_traversal(expr):
            if isinstance(node, sp.Derivative) and node.args[0] == u_expr:
                for arg in node.args[1:]:
                    if isinstance(arg, tuple):
                        vars_with_derivatives.add(str(arg[0]))
                    else:
                        vars_with_derivatives.add(str(arg))

        return len(vars_with_derivatives) >= 2
    except Exception:
        return False


def _detect_classical_pde(expr, u_expr, all_vars, sp) -> Optional[str]:
    """Riconosce PDE classiche (onde, calore, Laplace)."""
    try:
        if len(all_vars) < 2:
            return None

        x, y = all_vars[0], all_vars[1]
        u_xx = sp.Derivative(u_expr, x, 2)
        u_yy = sp.Derivative(u_expr, y, 2)
        u_x = sp.Derivative(u_expr, x)
        u_y = sp.Derivative(u_expr, y)

        # Laplace: u_xx + u_yy = 0
        laplace_form = u_xx + u_yy
        if sp.simplify(expr - laplace_form) == 0 or sp.simplify(expr + laplace_form) == 0:
            return 'Equazione di Laplace'

        # Onde (con t, x): u_tt - c²·u_xx = 0
        if sp.simplify(expr - (u_xx - u_yy)) == 0:
            return 'Equazione delle onde (unidimensionale)'

        # Calore: u_t - k·u_xx = 0
        heat_form = u_x - u_yy
        if sp.simplify(expr - heat_form) == 0 or sp.simplify(expr + heat_form) == 0:
            return 'Equazione del calore (unidimensionale)'

    except Exception:
        pass
    return None


# =============================================================================
# SEPARAZIONE DELLE VARIABILI (fallback)
# =============================================================================

def _try_separation_of_variables(pde_eq, u_expr, all_vars, sp
                                  ) -> Optional[Tuple[Any, List[str]]]:
    """
    Tenta la separazione delle variabili: u = X(x)·Y(y)·...
    Restituisce (soluzione, passi) oppure None.
    """
    try:
        if len(all_vars) < 2:
            return None

        x, y = all_vars[0], all_vars[1]

        # Prova pde_separate di SymPy
        try:
            sep = sp.pde_separate(pde_eq, u_expr, [x, y])
            if sep:
                steps = [
                    f"\\text{{Separazione: }} u = X({x}) \\cdot Y({y})",
                    f"\\text{{Risultato: }} {sp.latex(sep)}"
                ]
                # Ritorna la forma separata (non la soluzione completa)
                return (sp.Eq(sp.Symbol('u'), sep), steps)
        except Exception:
            pass

        return None
    except Exception:
        return None


# =============================================================================
# VERIFICA
# =============================================================================

def _verify_pde_solution(pde_eq, sol, u_expr, all_vars, sp) -> Dict[str, Any]:
    """Verifica la soluzione per sostituzione (best effort)."""
    try:
        if hasattr(sol, 'rhs'):
            sol_rhs = sol.rhs
        else:
            sol_rhs = sol

        # Sostituisci u nella PDE
        pde_substituted = pde_eq.subs(u_expr, sol_rhs)

        # Prova a semplificare
        try:
            result = sp.simplify(pde_substituted.lhs - pde_substituted.rhs)
            if result == 0:
                return {'success': True, 'message': 'Verificata per sostituzione'}
            else:
                return {
                    'success': False,
                    'message': 'Verifica parziale',
                    'residual': result
                }
        except Exception:
            return {'success': None, 'message': 'Verifica non effettuabile simbolicamente'}

    except Exception as e:
        return {'success': None, 'message': f'Verifica impossibile: {e}'}


# =============================================================================
# API SEMPLIFICATA
# =============================================================================

def solve_pde_str(pde_str: str, u_name: str = 'u',
                  x_name: str = 'x', y_name: str = 'y',
                  hint: Optional[str] = None) -> Dict[str, Any]:
    """Wrapper di comodo."""
    return solve_symbolic_pde(pde_str, u_name, x_name, y_name, hint=hint)


# =============================================================================
# TEST
# =============================================================================

if __name__ == '__main__':
    test_cases = [
        # PDE primo ordine
        ("diff(u(x,y), x) = diff(u(x,y), y)", 'u', 'x', 'y'),
        ("u_x + u_y = 0", 'u', 'x', 'y'),
        ("u_x = 0", 'u', 'x', 'y'),
        # Laplace
        ("u_xx + u_yy = 0", 'u', 'x', 'y'),
        # Onde
        ("diff(u(x,y), x, 2) = diff(u(x,y), y, 2)", 'u', 'x', 'y'),
        # Separabile
        ("u_x = u", 'u', 'x', 'y'),
        # Con notazione mista
        ("diff(u(x,y), x) + diff(u(x,y), y) = u(x,y)", 'u', 'x', 'y'),
    ]

    for pde, uname, xname, yname in test_cases:
        print(f"\n{'='*70}")
        print(f"PDE: {pde}")
        print('='*70)

        result = solve_symbolic_pde(pde, uname, xname, yname)

        if result.get('success'):
            print(f"Ordine: {result['order']}")
            print(f"Tipo:   {result['classification']['type']}")
            print(f"Lineare: {result['linear']}")
            print(f"Omogenea: {result['homogeneous']}")
            print(f"Metodo: {result.get('method', '?')}")
            print(f"Soluzione: {result['solution']}")
            print(f"Verifica: {result['verification']}")
        else:
            print(f"ERRORE: {result.get('error')}")
            if result.get('steps'):
                print("Steps:")
                for s in result['steps']:
                    print(f"  {s}")