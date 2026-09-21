"""
Risolutore simbolico di equazioni differenziali ordinarie (ODE).

Supporta:
- ODE del 1° ordine (lineari, separabili, omogenee, esatte, Bernoulli)
- ODE del 2° ordine (omogenee, non omogenee, Cauchy-Eulero)
- ODE di ordine superiore (con dsolve)
- Sistemi di ODE lineari
- Problemi di Cauchy (con condizioni iniziali)

Usa sympy.dsolve come motore principale, con:
- Classificazione automatica del tipo
- Verifica delle soluzioni per sostituzione
- Generazione di passaggi didattici
- Plot della soluzione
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

def solve_symbolic_ode(ode_str: str, y_name: str = 'y', x_name: str = 'x',
                       ics: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Risolve simbolicamente un'ODE.

    Parametri
    ---------
    ode_str : str
        Equazione differenziale come stringa. Formati accettati:
        - "y' = x*y"  (primo ordine)
        - "y'' + 3*y' + 2*y = 0"  (secondo ordine)
        - "y' + y = exp(x)"
        - "x^2*y'' + x*y' - y = 0"
        - "y' = y" con ics={'y(0)': 1}  (Cauchy)
    y_name : str
        Nome della funzione incognita (default 'y')
    x_name : str
        Nome della variabile indipendente (default 'x')
    ics : dict, opzionale
        Condizioni iniziali, es. {'y(0)': 1, "y'(0)": 0} per Cauchy

    Ritorna
    -------
    dict con:
        - success: bool
        - solution: soluzione simbolica (stringa)
        - solution_latex: LaTeX della soluzione
        - solution_expr: espressione SymPy della soluzione (sol.rhs)
        - order: ordine dell'ODE
        - classification: dict con 'type' e 'homogeneous'
        - homogeneous: bool
        - steps: passaggi didattici (lista di stringhe LaTeX)
        - verification: dict con esito verifica
        - plot_data: dati per il grafico (opzionale)
    """
    sp = _try_import_sympy()
    if sp is None:
        return {'success': False, 'error': 'sympy non installato'}

    try:
        x = sp.Symbol(x_name, real=True)
        y = sp.Function(y_name)

        # ---------------------------------------------------------------------
        # Parse dell'ODE
        # ---------------------------------------------------------------------
        ode_str_clean = ode_str.strip()
        if '=' not in ode_str_clean:
            return {
                'success': False,
                'error': "Formato non valido: l'equazione deve contenere '='"
            }

        # Dividi su '=' (solo il primo)
        left_str, right_str = ode_str_clean.split('=', 1)

        # Parse dei due lati
        left_expr = _parse_ode_expr(left_str, y, x, y_name, x_name, sp)
        right_expr = _parse_ode_expr(right_str, y, x, y_name, x_name, sp)

        # Porta tutto a sinistra: LHS - RHS = 0
        ode_eq = sp.Eq(left_expr - right_expr, 0)

        steps = [
            f"\\text{{ODE: }} {sp.latex(ode_eq)}",
            f"\\text{{Funzione incognita: }} {y_name}({x_name})",
        ]

        # ---------------------------------------------------------------------
        # Classificazione
        # ---------------------------------------------------------------------
        order = _detect_order(ode_eq, y, x, sp)
        steps.append(f"\\text{{Ordine: }} {order}")

        classification = _classify_ode(ode_eq, y, x, order, sp)
        steps.append(f"\\text{{Tipo: {classification['type']}}}")

        is_homogeneous = classification.get('homogeneous', False)
        if is_homogeneous:
            steps.append("\\text{Equazione omogenea}")

        # ---------------------------------------------------------------------
        # Risoluzione con dsolve
        # ---------------------------------------------------------------------
        try:
            if ics:
                ics_dict = _parse_ics(ics, y, x, sp)
                if ics_dict:
                    steps.append(
                        "\\text{Condizioni iniziali: } "
                        + ", ".join(
                            f"{sp.latex(k)} = {sp.latex(v)}"
                            for k, v in ics_dict.items()
                        )
                    )
                    sol = sp.dsolve(ode_eq, y(x), ics=ics_dict)
                else:
                    sol = sp.dsolve(ode_eq, y(x))
            else:
                sol = sp.dsolve(ode_eq, y(x))
        except Exception as e_dsolve:
            return {
                'success': False,
                'error': f'dsolve fallito: {e_dsolve}',
                'steps': steps,
                'order': order,
                'classification': classification
            }

        steps.append(f"\\text{{Soluzione: }} {sp.latex(sol)}")

        # ---------------------------------------------------------------------
        # Verifica della soluzione (sostituzione)
        # ---------------------------------------------------------------------
        verification = _verify_solution(ode_eq, sol, y, x, sp)
        if verification.get('success') is True:
            steps.append("\\text{Verifica: OK (soluzione soddisfa l'ODE)}")
        elif verification.get('success') is False:
            steps.append(
                f"\\text{{Verifica: residuo = }} "
                f"{sp.latex(verification.get('residual', 0))}"
            )

        # ---------------------------------------------------------------------
        # Plot
        # ---------------------------------------------------------------------
        plot_data = _build_ode_plot(sol, y, x, ics, sp)

        # ---------------------------------------------------------------------
        # Risultato
        # ---------------------------------------------------------------------
        sol_str = str(sol)
        sol_latex = sp.latex(sol)

        return {
            'success': True,
            'solution': sol_str,
            'solution_latex': sol_latex,
            'solution_expr': sol.rhs,
            'order': order,
            'classification': classification,
            'homogeneous': is_homogeneous,
            'steps': steps,
            'verification': verification,
            'plot_data': plot_data,
        }

    except Exception as e:
        traceback.print_exc()
        return {
            'success': False,
            'error': f'Errore nella risoluzione simbolica: {e}',
            'traceback': traceback.format_exc()
        }


# =============================================================================
# PARSING DELL'ODE
# =============================================================================

def _parse_ode_expr(expr_str: str, y, x, y_name: str, x_name: str, sp):
    """
    Converte una stringa ODE in espressione SymPy.
    Gestisce y', y'', y''', ecc. e y da solo.
    """
    s = expr_str.strip()

    # -------------------------------------------------------------------------
    # 1) Sostituisci le derivate PRIMA di toccare y da sola
    #    y''' → Derivative(y(x), (x, 3))
    #    y''  → Derivative(y(x), (x, 2))
    #    y'   → Derivative(y(x), x)  [primo ordine]
    #
    #    Nota: gestiamo anche y'(x) esplicito, che diventerebbe y(x)'(x) — 
    #    ma siccome cerchiamo y seguita da apici e basta, funziona.
    # -------------------------------------------------------------------------

    # Pattern: y seguita da 1+ apici
    # Usiamo un pattern senza \b perché ' non è word char
    def replace_derivative(match):
        n_apostrophes = match.group(1).count("'")
        if n_apostrophes == 1:
            return f"Derivative({y_name}({x_name}), {x_name})"
        else:
            return f"Derivative({y_name}({x_name}), ({x_name}, {n_apostrophes}))"

    # Prima le derivate multiple (y'', y'''), poi singole
    # Uso un unico pattern che cattura 1+ apici consecutivi
    s = re.sub(rf"\b{y_name}('+)", replace_derivative, s)

    # -------------------------------------------------------------------------
    # 2) Ora sostituisci y da sola (non seguita da parentesi) con y(x)
    #    Attenzione: NON deve matchare y dentro "y(x)" già presente
    # -------------------------------------------------------------------------
    s = re.sub(rf"\b{y_name}\b(?!\s*\()", f"{y_name}({x_name})", s)

    # -------------------------------------------------------------------------
    # 3) Pre-processamento: ^ → ** per sympy
    # -------------------------------------------------------------------------
    s = s.replace('^', '**')

    # -------------------------------------------------------------------------
    # 4) Parse con sympy
    # -------------------------------------------------------------------------
    local_dict = {
        y_name: y,
        x_name: x,
        'Derivative': sp.Derivative,
        'sin': sp.sin, 'cos': sp.cos, 'tan': sp.tan,
        'sec': sp.sec, 'csc': sp.csc, 'cot': sp.cot,
        'asin': sp.asin, 'acos': sp.acos, 'atan': sp.atan,
        'sinh': sp.sinh, 'cosh': sp.cosh, 'tanh': sp.tanh,
        'exp': sp.exp, 'log': sp.log, 'ln': sp.log,
        'sqrt': sp.sqrt, 'cbrt': sp.cbrt,
        'abs': sp.Abs,
        'pi': sp.pi, 'e': sp.E, 'E': sp.E,
    }

    try:
        return sp.sympify(s, locals=local_dict)
    except Exception as e:
        raise ValueError(f"Impossibile parsare '{expr_str}': {e}")


def _detect_order(ode_eq, y, x, sp) -> int:
    """Rileva l'ordine dell'ODE (max ordine di derivata presente)."""
    max_order = 0
    yf = y(x)

    for node in sp.preorder_traversal(ode_eq):
        if isinstance(node, sp.Derivative):
            # node.args[0] è la funzione derivata
            # node.args[1:] sono le tuple (var, order)
            for arg in node.args[1:]:
                if isinstance(arg, tuple) and len(arg) >= 2:
                    order = arg[1]
                    if isinstance(order, int):
                        max_order = max(max_order, order)
                else:
                    # Derivata del primo ordine: Derivative(y(x), x)
                    max_order = max(max_order, 1)
    return max_order


def _classify_ode(ode_eq, y, x, order: int, sp) -> Dict[str, Any]:
    """Classifica il tipo di ODE."""
    yf = y(x)
    expr = ode_eq.lhs - ode_eq.rhs

    classification = {
        'order': order,
        'type': 'ODE generica',
        'homogeneous': False,
    }

    if order == 1:
        # Estrai y'
        dy = sp.Derivative(yf, x)
        try:
            sol = sp.solve(ode_eq, dy)
            if sol:
                f = sol[0]
                classification['type'] = '1° ordine'

                # Lineare: y' + p(x)*y = q(x)
                if _is_linear_first_order(f, yf, x, sp):
                    p, q = _extract_linear_coeffs(f, yf, x, sp)
                    if q == 0:
                        classification['type'] = '1° ordine lineare omogenea'
                        classification['homogeneous'] = True
                    else:
                        classification['type'] = '1° ordine lineare non omogenea'

                # Separabile
                elif _is_separable(f, yf, x, sp):
                    classification['type'] = '1° ordine a variabili separabili'

                # Omogenea (f(tx,ty) = f(x,y))
                elif _is_homogeneous_first_order(f, yf, x, sp):
                    classification['type'] = '1° ordine omogenea'
                    classification['homogeneous'] = True

                # Bernoulli: y' + p(x)*y = q(x)*y^n
                elif _is_bernoulli(f, yf, x, sp):
                    classification['type'] = '1° ordine di Bernoulli'

        except Exception:
            pass

    elif order == 2:
        classification['type'] = '2° ordine'

        # Omogenea?
        if not _contains_free_term(expr, yf, x, sp):
            classification['homogeneous'] = True
            classification['type'] = '2° ordine omogenea a coefficienti costanti'

            # Coefficienti costanti?
            if not _is_constant_coeff(expr, yf, x, sp):
                classification['type'] = '2° ordine omogenea a coefficienti variabili'

        else:
            classification['type'] = '2° ordine non omogenea'

        # Cauchy-Eulero?
        if _is_cauchy_euler(expr, yf, x, sp):
            classification['type'] = 'Cauchy-Eulero (2° ordine)'

    else:
        classification['type'] = f'{order}° ordine'

    return classification


def _is_linear_first_order(f, yf, x, sp) -> bool:
    """Verifica se f(x,y) è lineare in y (cioè y' = a(x)*y + b(x))."""
    try:
        d2f = sp.diff(f, yf, 2)
        return sp.simplify(d2f) == 0
    except Exception:
        return False


def _extract_linear_coeffs(f, yf, x, sp) -> Tuple:
    """Estrae p(x) e q(x) da y' = -p*y + q."""
    try:
        p = -sp.diff(f, yf)
        q = sp.simplify(f.subs(yf, 0))
        return sp.simplify(p), sp.simplify(q)
    except Exception:
        return None, None


def _is_separable(f, yf, x, sp) -> bool:
    """Verifica se f(x,y) = g(x)*h(y)."""
    try:
        dfdy = sp.diff(f, yf)
        if dfdy == 0:
            return True  # f dipende solo da x
        ratio = dfdy / f
        return sp.simplify(sp.diff(ratio, x)) == 0
    except Exception:
        return False


def _is_homogeneous_first_order(f, yf, x, sp) -> bool:
    """Verifica se f(tx, ty) = f(x, y) (omogenea di grado 0)."""
    try:
        t = sp.Symbol('t', positive=True)
        f_t = f.subs({x: t*x, yf: t*yf})
        return sp.simplify(f_t - f) == 0
    except Exception:
        return False


def _is_bernoulli(f, yf, x, sp) -> bool:
    """Verifica se f = -p(x)*y + q(x)*y^n (Bernoulli)."""
    try:
        # f / y dovrebbe essere lineare in y^(n-1)
        if f == 0:
            return False
        ratio = sp.simplify(f / yf)
        # ratio = -p(x) + q(x)*y^(n-1)
        # La dipendenza da y deve essere y^(n-1)
        if not ratio.has(yf):
            return False
        # Verifica che sia potenza singola di y
        d2 = sp.diff(ratio, yf, 2)
        return sp.simplify(d2) != 0  # non lineare
    except Exception:
        return False


def _contains_free_term(expr, yf, x, sp) -> bool:
    """Verifica se expr contiene termini indipendenti da y e sue derivate."""
    try:
        expr_at_y0 = expr
        # Sostituisci tutte le derivate di y con 0
        for node in list(sp.preorder_traversal(expr)):
            if isinstance(node, sp.Derivative):
                if node.args[0] == yf:
                    expr_at_y0 = expr_at_y0.subs(node, 0)
        # Poi sostituisci y con 0
        expr_at_y0 = expr_at_y0.subs(yf, 0)
        return sp.simplify(expr_at_y0) != 0
    except Exception:
        return True


def _is_constant_coeff(expr, yf, x, sp) -> bool:
    """Verifica se i coefficienti sono costanti (non dipendono da x)."""
    try:
        y2 = sp.Derivative(yf, x, 2)
        y1 = sp.Derivative(yf, x)
        y0 = yf

        for term_sym in [y2, y1, y0]:
            try:
                coeff = expr.coeff(term_sym)
                if coeff.has(x):
                    return False
            except Exception:
                continue
        return True
    except Exception:
        return False


def _is_cauchy_euler(expr, yf, x, sp) -> bool:
    """Verifica se è un'equazione di Cauchy-Eulero."""
    try:
        y2 = sp.Derivative(yf, x, 2)
        y1 = sp.Derivative(yf, x)

        try:
            a = expr.coeff(y2)
            if a == 0 or a.has(x):
                # a dovrebbe essere proporzionale a x²
                if a.has(x):
                    ratio_a = sp.simplify(a / x**2)
                    if ratio_a.has(x):
                        return False
                else:
                    return False
        except Exception:
            return False

        try:
            b = expr.coeff(y1)
            if b.has(x):
                ratio_b = sp.simplify(b / x)
                if ratio_b.has(x):
                    return False
        except Exception:
            pass

        return True
    except Exception:
        return False


def _parse_ics(ics: Dict[str, Any], y, x, sp) -> Dict:
    """
    Converte un dict di condizioni iniziali in formato SymPy.
    Es. {'y(0)': 1, "y'(0)": 0} → {y(0): 1, Subs(Derivative(y(x), x), x, 0): 0}
    """
    ics_dict = {}
    yf = y(x)
    y_name = y.name

    for key, val in ics.items():
        try:
            key_clean = str(key).strip()

            # Pattern: y(x0)
            if key_clean.startswith(f"{y_name}(") and "'" not in key_clean:
                x0_str = key_clean[len(y_name)+1:-1]
                x0 = sp.sympify(x0_str)
                ics_dict[yf.subs(x, x0)] = sp.sympify(val)

            # Pattern: y'(x0), y''(x0), ...
            elif "'" in key_clean:
                # Conta apici
                n_apostrophes = key_clean.count("'")
                # Estrai x0
                if '(' in key_clean and ')' in key_clean:
                    x0_str = key_clean.split('(')[1].rstrip(')')
                    x0 = sp.sympify(x0_str)
                    deriv = sp.Derivative(yf, (x, n_apostrophes))
                    ics_dict[deriv.subs(x, x0)] = sp.sympify(val)

        except Exception as e_ic:
            print(f"[parse_ics] impossibile parsare {key}: {e_ic}")
            continue

    return ics_dict


# =============================================================================
# VERIFICA DELLA SOLUZIONE
# =============================================================================

def _verify_solution(ode_eq, sol, y, x, sp) -> Dict[str, Any]:
    """
    Verifica la soluzione per sostituzione nell'ODE originale.
    """
    try:
        yf = y(x)
        sol_rhs = sol.rhs

        # Sostituisci y(x) con sol_rhs nella ODE
        ode_substituted = ode_eq.subs(yf, sol_rhs)

        # Ricalcola le derivate (SymPy non le calcola automaticamente)
        ode_evaluated = sp.simplify(ode_substituted.lhs - ode_substituted.rhs)

        if ode_evaluated == 0:
            return {'success': True, 'message': 'Verificata per sostituzione'}
        else:
            # Prova a semplificare ulteriormente
            try:
                ode_evaluated_2 = sp.trigsimp(ode_evaluated)
                if ode_evaluated_2 == 0:
                    return {'success': True, 'message': 'Verificata (dopo trigsimp)'}
            except Exception:
                pass

            try:
                ode_evaluated_3 = sp.expand(ode_evaluated)
                if ode_evaluated_3 == 0:
                    return {'success': True, 'message': 'Verificata (dopo expand)'}
            except Exception:
                pass

            return {
                'success': False,
                'message': f'Residuo non nullo',
                'residual': ode_evaluated
            }

    except Exception as e:
        return {
            'success': None,
            'message': f'Verifica impossibile: {e}'
        }


# =============================================================================
# PLOT DELLA SOLUZIONE
# =============================================================================

def _build_ode_plot(sol, y, x, ics, sp,
                    x_min=-5, x_max=5, n_points=400) -> Optional[Dict[str, Any]]:
    """
    Costruisce il plot della soluzione.
    Se ci sono costanti arbitrarie (C1, C2), ne fissa alcune per il grafico.
    """
    try:
        yf = y(x)
        sol_rhs = sol.rhs

        # Sostituisci eventuali costanti arbitrarie C1, C2, ...
        free_symbols = sol_rhs.free_symbols
        constants = sorted(
            [s for s in free_symbols if s.name.startswith('C')],
            key=lambda s: s.name
        )

        subs_dict = {}
        for i, c in enumerate(constants):
            # Prima costante = 1, le altre = 0
            subs_dict[c] = 1 if i == 0 else 0

        sol_plot = sol_rhs.subs(subs_dict)

        # Lambdify
        try:
            f = sp.lambdify(x, sol_plot, modules=['numpy'])
        except Exception:
            return None

        x_vals = np.linspace(x_min, x_max, n_points)

        try:
            y_vals = f(x_vals)
            y_vals = np.asarray(y_vals, dtype=complex)
            # Prendi parte reale se complesso
            if np.iscomplexobj(y_vals):
                y_real = y_vals.real
                y_imag = np.abs(y_vals.imag)
                y_vals = np.where(y_imag < 1e-8, y_real, np.nan)
            y_vals = np.where(np.isfinite(y_vals), y_vals, np.nan)
        except Exception:
            # Fallback: valutazione punto per punto
            y_vals_list = []
            for xv in x_vals:
                try:
                    val = complex(sol_plot.subs(x, xv))
                    if abs(val.imag) < 1e-8 and np.isfinite(val.real):
                        y_vals_list.append(val.real)
                    else:
                        y_vals_list.append(np.nan)
                except Exception:
                    y_vals_list.append(np.nan)
            y_vals = np.array(y_vals_list)

        y_list = [float(v) if np.isfinite(v) else None for v in y_vals]

        # Traccia della soluzione
        traces = [{
            'x': x_vals.tolist(),
            'y': y_list,
            'type': 'scatter',
            'mode': 'lines',
            'name': f'{y.name}({x.name})',
            'line': {'color': '#8b5cf6', 'width': 3}
        }]

        title = f"Soluzione di ${sp.latex(sol)}$"
        if constants:
            const_strs = [f"{c.name}={subs_dict[c]}" for c in constants]
            title += f" (con {', '.join(const_strs)})"

        return {
            'is_3d': False,
            'x': x_vals.tolist(),
            'y_orig': y_list,
            'title': title,
            'traces': traces,
            'multi_trace': True,
            'show_legend': False
        }
    except Exception as e:
        print(f"[ode_plot] errore: {e}")
        traceback.print_exc()
        return None


# =============================================================================
# API SEMPLIFICATA
# =============================================================================

def solve_ode_str(ode_str: str, y_name: str = 'y', x_name: str = 'x',
                  ics: Optional[Dict] = None) -> Dict[str, Any]:
    """Wrapper di comodo per solve_symbolic_ode."""
    return solve_symbolic_ode(ode_str, y_name, x_name, ics)


# =============================================================================
# TEST (esegui direttamente per verificare)
# =============================================================================

if __name__ == '__main__':
    test_cases = [
        ("y' = x*y", 'y', 'x', None),
        ("y' + 2*y = exp(x)", 'y', 'x', None),
        ("y' = (x + y)/x", 'y', 'x', None),
        ("y'' + 3*y' + 2*y = 0", 'y', 'x', None),
        ("y'' + y = sin(x)", 'y', 'x', None),
        ("x^2*y'' + x*y' - y = 0", 'y', 'x', None),
        ("y' = y", 'y', 'x', {'y(0)': 1}),
        ("y'' + y = 0", 'y', 'x', {'y(0)': 1, "y'(0)": 0}),
    ]

    for eq, yname, xname, ics in test_cases:
        print(f"\n{'='*70}")
        print(f"ODE: {eq}")
        if ics:
            print(f"IC:  {ics}")
        print('='*70)

        result = solve_symbolic_ode(eq, yname, xname, ics)

        if result.get('success'):
            print(f"Ordine: {result['order']}")
            print(f"Tipo:   {result['classification']['type']}")
            print(f"Omogenea: {result['homogeneous']}")
            print(f"Soluzione: {result['solution']}")
            print(f"Verifica: {result['verification']}")
            print(f"Plot: {'OK' if result.get('plot_data') else 'NON disponibile'}")
        else:
            print(f"ERRORE: {result.get('error')}")