"""
Risolutore di sistemi di equazioni (lineari, non lineari, simbolici, differenziali).

Strategie:
- Classificazione automatica (Fase 1)
- Sistemi differenziali → DifferentialSolver (SymPy dsolve + fallback numerico)
- Sistemi polinomiali → PolynomialSolver (Gröbner basis)
- Sistemi lineari → linsolve
- Sistemi non lineari → solve / nonlinsolve
- Fallback: Wolfram Engine (se disponibile)
- Cache dei risultati (Fase 4)
- Verifica delle soluzioni (Fase 3)
"""

import traceback
from typing import Dict, Any, List, Optional, Tuple

from input_normalizer import InputNormalizer, split_equation, parse_variables
from system_classifier import SystemClassifier
from polynomial_solver import PolynomialSolver, solve_polynomial_system
from result_cache import cache
from differential_solver import DifferentialSolver, solve_differential_system


def _try_import_sympy():
    try:
        import sympy as sp
        return sp
    except ImportError:
        return None


# =============================================================================
# WOLFRAM FALLBACK
# =============================================================================

def _try_wolfram_solve(equations_str: List[str], variables: List[str]) -> Optional[Dict[str, Any]]:
    """
    Tenta di risolvere il sistema con Wolfram Engine.
    Prova Solve, poi NSolve, poi FindRoot come fallback.
    Ritorna None se Wolfram non è disponibile.
    """
    try:
        from wolfram_bridge import _wolfram_session, WOLFRAM_AVAILABLE
        from wolframclient.language import wl, wlexpr

        if not WOLFRAM_AVAILABLE or _wolfram_session is None:
            return None

        # ---------------------------------------------------------------------
        # Converti ogni equazione in sintassi Wolfram
        # ---------------------------------------------------------------------
        wl_equations = []
        for eq in equations_str:
            wl_eq = InputNormalizer.to_wolfram(eq)
            wl_equations.append(wl_eq)

        eqs_wl = ", ".join(wl_equations)
        vars_wl = ", ".join(variables)

        print(f"\n{'='*60}")
        print(f"[system_solver] WOLFRAM DEBUG")
        print(f"{'='*60}")
        print(f"Equazioni originali: {equations_str}")
        print(f"Variabili: {variables}")
        print(f"Equazioni convertite: {wl_equations}")
        print(f"{'='*60}\n")

        # ---------------------------------------------------------------------
        # Tentativo 1: Solve (simbolico)
        # ---------------------------------------------------------------------
        cmd_solve = f"Solve[{{{eqs_wl}}}, {{{vars_wl}}}]"
        print(f"[system_solver] Tentativo 1: {cmd_solve}")

        try:
            result = _wolfram_session.evaluate(wlexpr(cmd_solve))
            result_str = str(result)
            print(f"[system_solver] Risultato Solve: {result_str[:200]}")

            is_failed = (
                '$Failed' in result_str
                or result_str.startswith('Solve[')
                or result_str.strip() in ('{}', '{ }')
                or 'Solve::' in result_str
                or 'General::' in result_str
            )

            if not is_failed:
                try:
                    latex = _wolfram_session.evaluate(wl.ToString(wl.TeXForm(result)))
                    if isinstance(latex, bytes):
                        latex = latex.decode('utf-8')
                    return {
                        'success': True,
                        'solutions_latex': [latex],
                        'raw_wolfram': result_str,
                        'command_sent': cmd_solve,
                        'engine': 'wolfram',
                        'method': 'Wolfram Engine (Solve)',
                    }
                except Exception as e_latex:
                    print(f"[system_solver] Errore LaTeX Solve: {e_latex}")
            else:
                print(f"[system_solver] Solve fallito/non valutato")
        except Exception as e:
            print(f"[system_solver] Solve eccezione: {e}")

        # ---------------------------------------------------------------------
        # Tentativo 2: NSolve (numerico)
        # ---------------------------------------------------------------------
        cmd_nsolve = f"NSolve[{{{eqs_wl}}}, {{{vars_wl}}}]"
        print(f"[system_solver] Tentativo 2: {cmd_nsolve}")

        try:
            result = _wolfram_session.evaluate(wlexpr(cmd_nsolve))
            result_str = str(result)
            print(f"[system_solver] Risultato NSolve: {result_str[:200]}")

            is_failed = (
                '$Failed' in result_str
                or result_str.startswith('NSolve[')
                or result_str.strip() in ('{}', '{ }')
                or 'NSolve::' in result_str
                or 'General::' in result_str
            )

            if not is_failed:
                try:
                    latex = _wolfram_session.evaluate(wl.ToString(wl.TeXForm(result)))
                    if isinstance(latex, bytes):
                        latex = latex.decode('utf-8')
                    return {
                        'success': True,
                        'solutions_latex': [latex],
                        'raw_wolfram': result_str,
                        'command_sent': cmd_nsolve,
                        'engine': 'wolfram',
                        'method': 'Wolfram Engine (NSolve)',
                    }
                except Exception as e_latex:
                    print(f"[system_solver] Errore LaTeX NSolve: {e_latex}")
            else:
                print(f"[system_solver] NSolve fallito/non valutato")
        except Exception as e:
            print(f"[system_solver] NSolve eccezione: {e}")

        # ---------------------------------------------------------------------
        # Tentativo 3: FindRoot con guess dinamici
        # ---------------------------------------------------------------------
        guess_values = [0.5, 1, -1, 2, -2, 0]
        initial_guesses = []
        for val in guess_values:
            guess = "{" + ", ".join(f"{{{v}, {val}}}" for v in variables) + "}"
            initial_guesses.append(guess)

        for guess in initial_guesses:
            cmd_fr = f"FindRoot[{{{eqs_wl}}}, {guess}]"
            print(f"[system_solver] Tentativo 3: {cmd_fr}")

            try:
                result = _wolfram_session.evaluate(wlexpr(cmd_fr))
                result_str = str(result)

                is_failed = (
                    '$Failed' in result_str
                    or result_str.startswith('FindRoot[')
                    or 'FindRoot::' in result_str
                    or 'General::' in result_str
                )

                if not is_failed:
                    try:
                        latex = _wolfram_session.evaluate(wl.ToString(wl.TeXForm(result)))
                        if isinstance(latex, bytes):
                            latex = latex.decode('utf-8')
                        return {
                            'success': True,
                            'solutions_latex': [latex],
                            'raw_wolfram': result_str,
                            'command_sent': cmd_fr,
                            'engine': 'wolfram',
                            'method': 'Wolfram Engine (FindRoot)',
                        }
                    except Exception as e_latex:
                        print(f"[system_solver] Errore LaTeX FindRoot: {e_latex}")
            except Exception as e:
                print(f"[system_solver] FindRoot eccezione con {guess}: {e}")
                continue

        # ---------------------------------------------------------------------
        # Nessun tentativo è riuscito
        # ---------------------------------------------------------------------
        return {
            'success': False,
            'error': 'Wolfram Engine non ha trovato soluzioni (Solve, NSolve, FindRoot tutti falliti)',
            'engine': 'wolfram',
        }

    except Exception as e:
        print(f"[system_solver] Wolfram fallito globalmente: {e}")
        import traceback
        traceback.print_exc()
        return None


# =============================================================================
# FUNZIONE PRINCIPALE
# =============================================================================

def solve_equation_system(equations_str: List[str], variables: List[str],
                          use_wolfram: bool = False,
                          allow_complex: bool = True,
                          initial_conditions: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """
    Risolve un sistema di equazioni (algebriche o differenziali).
    """
    sp = _try_import_sympy()
    if sp is None:
        return {'success': False, 'error': 'sympy non installato'}

    try:
        # ---------------------------------------------------------------------
        # 0) Cache lookup
        # ---------------------------------------------------------------------
        cache_options = {
            'allow_complex': allow_complex,
            'use_wolfram': use_wolfram,
            'has_ic': bool(initial_conditions),
        }
        cache_key = cache.make_key(equations_str, variables, cache_options)
        cached_result = cache.get(cache_key)
        if cached_result is not None:
            cached_result['from_cache'] = True
            return cached_result

        # ---------------------------------------------------------------------
        # 1) Normalizzazione variabili e classificazione
        # ---------------------------------------------------------------------
        variables = parse_variables(variables)

        classification = SystemClassifier.classify(equations_str, variables, sp)

        if classification['errors']:
            for err in classification['errors']:
                print(f"[system_solver] {err}")

        symbols = classification['symbols']
        equations = classification['equations']
        sym_dict = {str(sym): sym for sym in symbols}

        # ---------------------------------------------------------------------
        # 2) ROUTING DIFFERENZIALE PRIORITARIO
        # Va fatto PRIMA del check "equations vuoto", perché per i sistemi
        # differenziali le equazioni non vengono parsate con SymPy.
        # ---------------------------------------------------------------------
        if classification.get('has_differential', False):
            try:
                diff_result = DifferentialSolver.solve(
                    equations_str, symbols, sp,
                    independent_var='t',
                    initial_conditions=initial_conditions,
                    use_wolfram=use_wolfram,
                )
            except Exception as e_diff:
                traceback.print_exc()
                diff_result = {
                    'success': False,
                    'error': f'DifferentialSolver eccezione: {e_diff}',
                }

            # Arricchisci con metadati
            diff_result.update({
                'is_linear': classification.get('is_linear', False),
                'is_square': classification.get('is_square', False),
                'n_equations': classification.get('n_equations', 0),
                'n_variables': classification.get('n_variables', len(symbols)),
                'equations_latex': equations_str,
                'variables': variables,
                'system_type': 'differential',
                'from_cache': False,
            })

            if diff_result.get('success'):
                try:
                    cache.set(cache_key, dict(diff_result))
                except Exception as e_cache:
                    print(f"[cache] Save error: {e_cache}")

            return diff_result

        # ---------------------------------------------------------------------
        # 3) Check per sistemi algebrici
        # ---------------------------------------------------------------------
        if not equations:
            return {
                'success': False,
                'error': 'Nessuna equazione valida',
                'errors': classification['errors'],
            }

        steps = [
            f"\\text{{Sistema di {len(equations)} equazioni "
            f"in {len(symbols)} incognite}}"
        ]

        is_linear = classification['is_linear']
        n_eq = classification['n_equations']
        n_var = classification['n_variables']
        is_square = classification['is_square']

        # Info classificazione
        type_labels = {
            'linear': 'lineare',
            'polynomial': f"polinomiale (grado {classification['degree']})",
            'trigonometric': 'trigonometrico',
            'transcendental': 'trascendente',
            'differential': 'differenziale',
            'mixed': 'misto',
            'generic': 'generico',
        }
        type_label = type_labels.get(classification['type'], classification['type'])
        steps.append(f"\\text{{Sistema {type_label}}}")

        if classification['has_trig']:
            steps.append("\\text{Contiene funzioni trigonometriche}")
        if classification['has_transcendental']:
            steps.append("\\text{Contiene funzioni trascendenti}")

        if n_eq < n_var:
            steps.append(f"\\text{{Sistema sottodeterminato ({n_eq} eq, {n_var} incognite)}}")
        elif n_eq > n_var:
            steps.append(f"\\text{{Sistema sovradeterminato ({n_eq} eq, {n_var} incognite)}}")

        # ---------------------------------------------------------------------
        # 4) Routing per sistemi polinomiali
        # ---------------------------------------------------------------------
        system_type = classification['type']
        subtypes = classification['subtypes']

        if system_type == 'polynomial' or 'polynomial' in subtypes:
            try:
                poly_result = PolynomialSolver.solve(
                    equations, symbols, sp,
                    timeout_seconds=30,
                    use_wolfram=use_wolfram,
                    allow_complex=allow_complex,
                    verify=True,
                )
            except Exception as e_poly:
                traceback.print_exc()
                poly_result = {
                    'success': False,
                    'error': f'PolynomialSolver eccezione: {e_poly}',
                }

            if poly_result.get('success'):
                poly_result.update({
                    'is_linear': is_linear,
                    'is_square': is_square,
                    'n_equations': n_eq,
                    'n_variables': n_var,
                    'equations_latex': [sp.latex(eq) for eq in equations],
                    'variables': variables,
                    'system_type': system_type,
                    'from_cache': False,
                })
                try:
                    poly_result['solutions_latex'] = PolynomialSolver.format_solutions_latex(
                        poly_result.get('solutions', []), symbols, sp
                    )
                except Exception as e_latex:
                    print(f"[system_solver] Errore formattazione LaTeX: {e_latex}")
                try:
                    cache.set(cache_key, dict(poly_result))
                except Exception as e_cache:
                    print(f"[cache] Save error: {e_cache}")
                return poly_result
            else:
                steps.append(
                    f"\\text{{PolynomialSolver: {poly_result.get('error', 'fallito')}}}"
                )

        # ---------------------------------------------------------------------
        # 5) Tentativo Wolfram (opzionale)
        # ---------------------------------------------------------------------
        if use_wolfram:
            wolfram_result = _try_wolfram_solve(equations_str, variables)
            if wolfram_result and wolfram_result.get('success'):
                wolfram_result.update({
                    'is_linear': is_linear,
                    'is_square': is_square,
                    'n_equations': n_eq,
                    'n_variables': n_var,
                    'equations_latex': [sp.latex(eq) for eq in equations],
                    'variables': variables,
                    'from_cache': False,
                })
                return wolfram_result
            elif wolfram_result:
                steps.append(
                    f"\\text{{Wolfram: {wolfram_result.get('error', 'fallito')}}}"
                )

        # ---------------------------------------------------------------------
        # 6) Risoluzione con SymPy (fallback generale)
        # ---------------------------------------------------------------------
        try:
            if is_linear:
                solution_set = sp.linsolve(equations, symbols)
            else:
                sol_raw = sp.solve(equations, symbols, dict=True)
                if not sol_raw:
                    solution_set = sp.nonlinsolve(equations, symbols)
                else:
                    solution_set = [
                        tuple(sol.get(sym, sym) for sym in symbols)
                        for sol in sol_raw
                    ]

            solutions_list = _normalize_solution_set(solution_set, symbols, sp)

        except Exception as e_solve:
            return {
                'success': False,
                'error': f'Errore nella risoluzione: {e_solve}',
                'steps': steps,
                'from_cache': False,
            }

        # ---------------------------------------------------------------------
        # 7) Analisi del risultato
        # ---------------------------------------------------------------------
        if not solutions_list:
            result = {
                'success': True,
                'solutions': [],
                'solutions_latex': ["\\text{Nessuna soluzione}"],
                'is_linear': is_linear,
                'is_square': is_square,
                'n_equations': n_eq,
                'n_variables': n_var,
                'has_none': True,
                'has_infinite': False,
                'method': 'SymPy (nessuna soluzione)',
                'steps': steps + ["\\text{Il sistema non ha soluzioni}"],
                'equations_latex': [sp.latex(eq) for eq in equations],
                'variables': variables,
                'conditions': [],
                'from_cache': False,
            }
            try:
                cache.set(cache_key, dict(result))
            except Exception:
                pass
            return result

        has_free_params = any(
            any(sol.free_symbols - set(symbols) for sol in tup)
            for tup in solutions_list
        ) if solutions_list else False

        # ---------------------------------------------------------------------
        # 8) Formattazione LaTeX
        # ---------------------------------------------------------------------
        solutions_dict_list = []
        solutions_latex_list = []

        for tup in solutions_list:
            sol_dict = {}
            parts = []
            for sym, val in zip(symbols, tup):
                sol_dict[str(sym)] = str(val)
                parts.append(f"{sp.latex(sym)} = {sp.latex(val)}")
            solutions_dict_list.append(sol_dict)
            solutions_latex_list.append(" \\quad ".join(parts))

        steps.append(f"\\text{{Trovate {len(solutions_list)} soluzioni}}")

        final_result = {
            'success': True,
            'solutions': solutions_dict_list,
            'solutions_latex': solutions_latex_list,
            'is_linear': is_linear,
            'is_square': is_square,
            'n_equations': n_eq,
            'n_variables': n_var,
            'has_infinite': has_free_params,
            'has_none': False,
            'method': 'SymPy ' + ('linsolve' if is_linear else 'solve'),
            'steps': steps,
            'equations_latex': [sp.latex(eq) for eq in equations],
            'variables': variables,
            'conditions': [],
            'from_cache': False,
        }

        try:
            cache_safe = dict(final_result)
            cache_safe.pop('equations', None)
            cache_safe.pop('symbols', None)
            cache.set(cache_key, cache_safe)
        except Exception as e:
            print(f"[cache] Errore salvataggio: {e}")

        return final_result

    except Exception as e:
        traceback.print_exc()
        return {
            'success': False,
            'error': f'Errore: {e}',
            'traceback': traceback.format_exc(),
        }


# =============================================================================
# UTILITÀ
# =============================================================================

def _is_linear_system(equations, symbols, sp) -> bool:
    """Verifica se tutte le equazioni sono lineari nelle incognite."""
    try:
        for eq in equations:
            expr = eq.lhs - eq.rhs
            for sym in symbols:
                try:
                    second_deriv = sp.diff(expr, sym, 2)
                    if sp.simplify(second_deriv) != 0:
                        return False
                except Exception:
                    return False

            for term in sp.Add.make_args(expr):
                syms_in_term = term.free_symbols & set(symbols)
                if len(syms_in_term) > 1:
                    return False
        return True
    except Exception:
        return False


def _normalize_solution_set(solution_set, symbols, sp) -> List:
    """Normalizza il risultato di linsolve/solve in una lista di tuple."""
    result = []

    if solution_set is None:
        return []

    if hasattr(solution_set, '__iter__'):
        for item in solution_set:
            if isinstance(item, tuple):
                result.append(item)
            elif isinstance(item, dict):
                result.append(tuple(item.get(sym, sym) for sym in symbols))
            else:
                result.append((item,))

    return result