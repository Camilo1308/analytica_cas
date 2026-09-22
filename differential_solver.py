"""
DifferentialSolver — Risoluzione di sistemi di equazioni differenziali.

Strategia a cascata:
    1. Analisi preliminare (ordine, linearità, condizioni iniziali)
    2. dsolve_system (SymPy) per soluzioni simboliche
    3. Fallback numerico (scipy.solve_ivp) se ci sono condizioni iniziali
    4. Report strutturato con metodo usato
"""

import re
import time
from typing import Dict, Any, List, Optional, Tuple

from result_cache import cache


# =============================================================================
# PARSING E DETECTION
# =============================================================================

# Pattern per riconoscere derivate: y', y'', y''', y^(n)
DERIVATIVE_PATTERN = re.compile(r"([a-zA-Z_][a-zA-Z0-9_]*)\s*('+|\^\((\d+)\))")

# Pattern per condizioni iniziali: x(0) = 1, y'(0) = 2
IC_PATTERN = re.compile(
    r"([a-zA-Z_][a-zA-Z0-9_]*)\s*('+)?\s*\(\s*([^)]+)\s*\)\s*=\s*(.+)"
)


def parse_differential_equation(eq_str: str, sp) -> Optional[Dict[str, Any]]:
    """Analizza una singola equazione differenziale."""
    s = eq_str.strip()
    if not s or '=' not in s:
        return None

    left_str, right_str = s.split('=', 1)
    left_str = left_str.strip()
    right_str = right_str.strip()

    matches = DERIVATIVE_PATTERN.findall(left_str)
    if not matches:
        return None

    func_name = matches[0][0]
    orders = []
    for m in matches:
        if m[1] == "'" or m[1].startswith("'"):
            orders.append(len(m[1]))
        elif m[2]:
            orders.append(int(m[2]))

    max_order = max(orders) if orders else 1

    return {
        'lhs': left_str,
        'rhs': right_str,
        'func_name': func_name,
        'order': max_order,
        'raw': s,
    }


def parse_initial_condition(ic_str: str, sp):
    """Parsa una condizione iniziale tipo 'x(0) = 1' o 'y'(0) = 2'."""
    m = IC_PATTERN.match(ic_str.strip())
    if not m:
        return None

    func_name = m.group(1)
    prime = m.group(2) or ""
    point_str = m.group(3).strip()
    value_str = m.group(4).strip()
    order = len(prime) if prime else 0

    return (func_name, order, point_str, value_str)


# =============================================================================
# SOLVER PRINCIPALE
# =============================================================================

class DifferentialSolver:
    """Risolve sistemi di ODE con strategie simboliche e numeriche."""

    @staticmethod
    def solve(equations_str: List[str], symbols: List,
              sp, independent_var: str = 't',
              initial_conditions: Optional[Dict[str, str]] = None,
              use_wolfram: bool = False,
              timeout_seconds: int = 30) -> Dict[str, Any]:
        """Risolve un sistema di ODE."""
        start_time = time.time()
        warnings: List[str] = []
        steps: List[str] = []

        # ---------------------------------------------------------------------
        # 0. Cache lookup
        # ---------------------------------------------------------------------
        cache_key = None
        try:
            ic_str = ",".join(
                f"{k}={v}" for k, v in (initial_conditions or {}).items()
            )
            cache_options = {
                'indep_var': independent_var,
                'ics': ic_str,
                'use_wolfram': use_wolfram,
            }
            cache_key = cache.make_key(
                equations_str,
                [str(s) for s in symbols],
                cache_options,
            )
            cached = cache.get(cache_key)
            if cached is not None:
                cached['from_cache'] = True
                return cached
        except Exception as e:
            print(f"[cache] Lookup error: {e}")
            cache_key = None

        # ---------------------------------------------------------------------
        # 1. Analisi preliminare
        # ---------------------------------------------------------------------
        n_eq = len(equations_str)
        n_var = len(symbols)

        steps.append(
            f"\\text{{Sistema di {n_eq} equazioni differenziali "
            f"in {n_var} funzioni incognite}}"
        )

        # Parsing delle equazioni
        parsed = []
        for eq_str in equations_str:
            p = parse_differential_equation(eq_str, sp)
            if p is None:
                warnings.append(f"Equazione non riconosciuta: {eq_str}")
                continue
            parsed.append(p)

        if len(parsed) != n_eq:
            return {
                'success': False,
                'error': 'Alcune equazioni non sono differenziali valide',
                'warnings': warnings,
                'steps': steps,
                'from_cache': False,
            }

        max_order = max(p['order'] for p in parsed)
        steps.append(f"\\text{{Ordine massimo: {max_order}}}")

        is_system = len(set(p['func_name'] for p in parsed)) > 1
        steps.append(
            "\\text{Sistema di ODE accoppiate}"
            if is_system
            else "\\text{Equazione differenziale singola}"
        )

        # ---------------------------------------------------------------------
        # 2. Costruzione oggetti SymPy
        # ---------------------------------------------------------------------
        t = sp.Symbol(independent_var, real=True)

        # Crea le funzioni incognite: x(t), y(t)
        func_dict = {}
        for sym in symbols:
            name = str(sym)
            func_dict[name] = sp.Function(name)(t)

        # Ricostruisci le equazioni come Eq
        equations_sympy = []
        try:
            for p in parsed:
                lhs = p['lhs']
                rhs = p['rhs']

                lhs_sym = DifferentialSolver._expr_to_sympy(
                    lhs, func_dict, t, sp
                )
                rhs_sym = DifferentialSolver._expr_to_sympy(
                    rhs, func_dict, t, sp
                )
                equations_sympy.append(sp.Eq(lhs_sym, rhs_sym))
        except Exception as e:
            return {
                'success': False,
                'error': f'Errore parsing equazioni: {e}',
                'warnings': warnings,
                'steps': steps,
                'from_cache': False,
            }

        # ---------------------------------------------------------------------
        # 3. Tentativo simbolico con dsolve_system
        # ---------------------------------------------------------------------
        symbolic_result = None
        try:
            symbolic_result = DifferentialSolver._try_symbolic(
                equations_sympy, func_dict, t, sp, steps,
                initial_conditions=initial_conditions,
                timeout_seconds=timeout_seconds,
            )
        except Exception as e:
            warnings.append(f"dsolve_system errore: {e}")

        if symbolic_result is not None and symbolic_result.get('success'):
            symbolic_result['warnings'] = warnings
            symbolic_result['elapsed'] = time.time() - start_time
            symbolic_result['from_cache'] = False
            DifferentialSolver._save_to_cache(cache_key, symbolic_result)
            return symbolic_result

        # ---------------------------------------------------------------------
        # 4. Fallback numerico
        # ---------------------------------------------------------------------
        if initial_conditions:
            numeric_result = DifferentialSolver._try_numeric(
                parsed, func_dict, symbols, t, sp, steps,
                initial_conditions=initial_conditions,
            )
            if numeric_result is not None and numeric_result.get('success'):
                numeric_result['warnings'] = warnings
                numeric_result['elapsed'] = time.time() - start_time
                numeric_result['from_cache'] = False
                DifferentialSolver._save_to_cache(cache_key, numeric_result)
                return numeric_result

        # ---------------------------------------------------------------------
        # 5. Nessuna strategia ha funzionato
        # ---------------------------------------------------------------------
        error_msg = "Impossibile risolvere il sistema di ODE. "
        if not initial_conditions:
            error_msg += (
                "Prova ad aggiungere condizioni iniziali "
                "(es. x(0) = 1, y(0) = 0) per il metodo numerico."
            )
        else:
            error_msg += (
                "Né il metodo simbolico né quello numerico hanno "
                "prodotto risultati. Verifica le equazioni."
            )

        return {
            'success': False,
            'error': error_msg,
            'method': 'Fallito',
            'steps': steps,
            'warnings': warnings,
            'n_solutions': 0,
            'is_determined': False,
            'has_none': False,
            'has_infinite': False,
            'conditions': [],
            'verification': None,
            'from_cache': False,
            'elapsed': time.time() - start_time,
        }

    # -------------------------------------------------------------------------
    # STRATEGIA 1: dsolve_system simbolico
    # -------------------------------------------------------------------------

    @staticmethod
    def _try_symbolic(equations, func_dict, t, sp, steps,
                      initial_conditions=None,
                      timeout_seconds=30) -> Optional[Dict[str, Any]]:
        """Tenta dsolve/dsolve_system di SymPy."""
        funcs = list(func_dict.values())

        # ---------------------------------------------------------------------
        # Tentativo 1: se c'è UNA sola equazione → sp.dsolve (più potente)
        # ---------------------------------------------------------------------
        if len(equations) == 1 and len(funcs) == 1:
            try:
                eq = equations[0]
                func = funcs[0]

                # Prepara le condizioni iniziali per dsolve
                ics = None
                if initial_conditions:
                    # initial_conditions: {'y': '1'} → ics={func.subs(t, 0): 1}
                    name = str(func.func)  # 'y'
                    if name in initial_conditions:
                        try:
                            val = sp.sympify(initial_conditions[name])
                            ics = {func.subs(t, 0): val}
                        except Exception:
                            pass

                sol = sp.dsolve(eq, func, ics=ics)

                if sol is None:
                    steps.append("\\text{dsolve: nessuna soluzione}")
                    return None

                # Normalizza in lista
                sol_list = sol if isinstance(sol, list) else [sol]

                solutions_latex = []
                solutions_raw = []
                for s in sol_list:
                    if hasattr(s, 'lhs') and hasattr(s, 'rhs'):
                        latex_str = f"{sp.latex(s.lhs)} = {sp.latex(s.rhs)}"
                        solutions_latex.append(latex_str)
                        solutions_raw.append({
                            'lhs': str(s.lhs),
                            'rhs': str(s.rhs),
                        })
                    else:
                        solutions_latex.append(sp.latex(s))
                        solutions_raw.append({'expr': str(s)})

                steps.append(
                    f"\\text{{dsolve: {len(solutions_latex)} soluzioni}}"
                )

                return {
                    'success': True,
                    'solutions': solutions_raw,
                    'solutions_latex': solutions_latex,
                    'method': 'SymPy dsolve',
                    'steps': steps,
                    'n_solutions': len(solutions_latex),
                    'is_determined': True,
                    'has_none': False,
                    'has_infinite': False,
                    'conditions': [],
                    'verification': None,
                }
            except NotImplementedError:
                steps.append("\\text{dsolve: non implementato per questo caso}")
                # continua con dsolve_system
            except Exception as e:
                steps.append(f"\\text{{dsolve errore: {e}}}")
                # continua con dsolve_system

        # ---------------------------------------------------------------------
        # Tentativo 2: dsolve_system (per sistemi di ODE)
        # ---------------------------------------------------------------------
        try:
            from sympy.solvers.ode.systems import dsolve_system
        except ImportError:
            steps.append("\\text{dsolve_system non disponibile}")
            return None

        try:
            sol = dsolve_system(equations, funcs, t)

            if not sol or sol == []:
                steps.append("\\text{dsolve_system non ha trovato soluzioni}")
                return None

            solutions_latex = []
            solutions_raw = []

            for sol_set in sol:
                parts = []
                for eq in sol_set:
                    lhs = eq.lhs
                    rhs = eq.rhs
                    parts.append(f"{sp.latex(lhs)} = {sp.latex(rhs)}")
                    solutions_raw.append({'lhs': str(lhs), 'rhs': str(rhs)})
                solutions_latex.append(" \\quad ".join(parts))

            steps.append(
                f"\\text{{dsolve\\_system: {len(solutions_latex)} "
                f"famiglie di soluzioni}}"
            )

            return {
                'success': True,
                'solutions': solutions_raw,
                'solutions_latex': solutions_latex,
                'method': 'SymPy dsolve_system',
                'steps': steps,
                'n_solutions': len(solutions_latex),
                'is_determined': True,
                'has_none': False,
                'has_infinite': False,
                'conditions': [],
                'verification': None,
            }

        except NotImplementedError:
            steps.append(
                "\\text{dsolve\\_system non implementato per questo caso}"
            )
            return None
        except Exception as e:
            steps.append(f"\\text{{dsolve errore: {e}}}")
            return None

    # -------------------------------------------------------------------------
    # STRATEGIA 2: fallback numerico con solve_ivp
    # -------------------------------------------------------------------------

    @staticmethod
    def _try_numeric(parsed, func_dict, symbols, t, sp, steps,
                     initial_conditions: Dict[str, str]) -> Optional[Dict[str, Any]]:
        """Fallback numerico: risolve il sistema con scipy.solve_ivp."""
        try:
            import numpy as np
            from scipy.integrate import solve_ivp
        except ImportError:
            steps.append("\\text{scipy non disponibile}")
            return None

        max_order = max(p['order'] for p in parsed)
        if max_order > 1:
            steps.append(
                "\\text{{Fallback numerico disponibile solo per ODE "
                "del primo ordine}}"
            )
            return None

        func_names = [str(s) for s in symbols]
        state_syms = {name: sp.Symbol(name) for name in func_names}

        rhs_funcs = []
        for p in parsed:
            rhs_str = p['rhs']
            for name in func_names:
                rhs_str = rhs_str.replace(f"{name}({t})", name)
                rhs_str = rhs_str.replace(f"{name}", name)

            rhs_expr = sp.sympify(rhs_str, locals={**state_syms, 't': t})

            args = [t] + list(state_syms.values())
            f = sp.lambdify(args, rhs_expr, modules=['numpy'])
            rhs_funcs.append(f)

        y0 = []
        for name in func_names:
            if name not in initial_conditions:
                steps.append(
                    f"\\text{{Condizione iniziale mancante per {name}}}"
                )
                return None
            y0.append(float(initial_conditions[name]))

        t0 = 0.0
        t_end = 10.0

        def system(t_val, y_vec):
            return [f(t_val, *y_vec) for f in rhs_funcs]

        try:
            solution = solve_ivp(
                system,
                [t0, t_end],
                y0,
                method='RK45',
                dense_output=True,
                max_step=0.1,
            )
        except Exception as e:
            steps.append(f"\\text{{solve\\_ivp errore: {e}}}")
            return None

            if not solution.success:
                steps.append(
                    f"\\text{{Integrazione parziale: {solution.message} "
                    f"(raggiunto t = {solution.t[-1]:.4f})}}"
                )
                # Continua comunque, usa i punti ottenuti

        t_plot = np.linspace(t0, t_end, 300)
        y_plot = solution.sol(t_plot)

        traces = []
        colors = ['#3498db', '#e74c3c', '#27ae60', '#f39c12', '#8e44ad', '#16a085']
        for i, name in enumerate(func_names):
            traces.append({
                'x': t_plot.tolist(),
                'y': y_plot[i].tolist(),
                'type': 'scatter',
                'mode': 'lines',
                'name': f'{name}({t})',
                'line': {
                    'color': colors[i % len(colors)],
                    'width': 2.5,
                },
            })

        plot_data = {
            'is_3d': False,
            'traces': traces,
            'multi_trace': True,
            'show_legend': True,
            'title': 'Soluzione numerica (RK45)',
        }

        steps.append(
            f"\\text{{Soluzione numerica calcolata su [{t0}, {t_end}] "
            f"con {len(t_plot)} punti}}"
        )

        return {
            'success': True,
            'solutions': [],
            'solutions_latex': [
                "\\text{Soluzione numerica (RK45) — vedi grafico}"
            ],
            'plot_data': plot_data,
            'method': 'SciPy solve_ivp (RK45)',
            'steps': steps,
            'n_solutions': 1,
            'is_determined': True,
            'has_none': False,
            'has_infinite': False,
            'conditions': [],
            'verification': None,
        }

    # -------------------------------------------------------------------------
    # HELPERS
    # -------------------------------------------------------------------------

    @staticmethod
    def _expr_to_sympy(expr_str: str, func_dict, t, sp):
        """
        Converte una stringa con derivate in espressione SymPy.

        Gestisce:
            y'    → Derivative(y(t), t)
            y''   → Derivative(y(t), (t, 2))
            y^2   → y(t)**2
            2*y   → 2*y(t)
        """
        s = expr_str.strip()

        # Estrai i nomi delle funzioni (chiavi di func_dict)
        func_names = [str(sym) for sym in func_dict]

        # 1. Espandi le derivate: y' → Derivative(y, t) (senza (t))
        def replace_deriv(match):
            name = match.group(1)
            primes = match.group(2) or ""
            order = len(primes)
            if name not in func_names:
                return match.group(0)
            if order == 1:
                return f"Derivative({name}, {t})"
            else:
                return f"Derivative({name}, ({t}, {order}))"

        s = re.sub(r"([a-zA-Z_][a-zA-Z0-9_]*)(\'+)", replace_deriv, s)

        # 2. Sostituisci i nomi di funzione con nome(t) (se non già seguiti da '(')
        for name in func_names:
            pattern = rf"\b{re.escape(name)}\b(?!\s*\()"
            s = re.sub(pattern, f"{name}({t})", s)

        # 3. local_dict: mappa i nomi a Function PURA
        local_dict = {
            'Derivative': sp.Derivative,
            str(t): t,
        }
        for name in func_names:
            local_dict[name] = sp.Function(name)

        # 4. Sympify
        try:
            expr = sp.sympify(s, locals=local_dict)
        except Exception as e:
            raise ValueError(
                f"Errore sympify '{expr_str}' (dopo preprocessing: '{s}'): {e}"
            )

        # 5. Applica le funzioni a t: Function('y') → Function('y')(t)
        replacements = {
            sp.Function(name): sp.Function(name)(t)
            for name in func_names
        }
        expr = expr.subs(replacements, simultaneous=True)

        return expr

    @staticmethod
    def _save_to_cache(cache_key, result):
        """Salva il risultato in cache."""
        if not cache_key:
            return
        try:
            result_copy = dict(result)
            result_copy.pop('steps', None)
            result_copy.pop('plot_data', None)
            cache.set(cache_key, result_copy)
        except Exception as e:
            print(f"[cache] Save error: {e}")


# =============================================================================
# FUNZIONE DI COMODO
# =============================================================================

def solve_differential_system(equations_str: List[str], symbols: List,
                                independent_var: str = 't',
                                initial_conditions: Optional[Dict[str, str]] = None,
                                use_wolfram: bool = False) -> Dict[str, Any]:
    """Funzione di comodo: importa sympy e chiama DifferentialSolver.solve()."""
    import sympy as sp
    return DifferentialSolver.solve(
        equations_str, symbols, sp,
        independent_var=independent_var,
        initial_conditions=initial_conditions,
        use_wolfram=use_wolfram,
    )