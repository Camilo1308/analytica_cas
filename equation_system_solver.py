"""
Risolutore di sistemi di equazioni (lineari, non lineari, simbolici).

Strategie:
- Lineari: linsolve (SymPy) — veloce, restituisce forma parametrica
- Non lineari: solve / nonlinsolve (SymPy) — gestisce prodotti, potenze, trig
- Misti: solve generico
- Fallback: Wolfram Engine (se disponibile) via Solve
- Con parametri simbolici: solve con variabili e parametri separati

Ritorna sempre:
- success: bool
- solutions: lista di dict {variabile: valore}
- solutions_latex: lista di stringhe LaTeX
- is_linear: bool
- is_determined: bool (numero equazioni = numero incognite)
- has_infinite: bool (sistema sottodeterminato)
- has_none: bool (sistema impossibile)
- steps: passaggi didattici
"""

import traceback
from typing import Dict, Any, List, Optional, Tuple


def _try_import_sympy():
    try:
        import sympy as sp
        return sp
    except ImportError:
        return None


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
        # 1) Converti ogni equazione in sintassi Wolfram
        # ---------------------------------------------------------------------
        wl_equations = []
        for eq in equations_str:
            wl_eq = _convert_to_wolfram_syntax(eq)
            wl_equations.append(wl_eq)

        eqs_wl = ", ".join(wl_equations)
        vars_wl = ", ".join(variables)

        # Log per debug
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
        # Tentativo 3: FindRoot con vari punti iniziali
        # ---------------------------------------------------------------------
        initial_guesses = [
            "{{x, 0.5}, {y, 0.2}}",
            "{{x, 1}, {y, 1}}",
            "{{x, -1}, {y, 1}}",
            "{{x, 2}, {y, 2}}",
            "{{x, -2}, {y, 2}}",
            "{{x, 0}, {y, 0}}",
        ]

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


def _convert_to_wolfram_syntax(expr_str: str) -> str:
    """
    Converte una stringa dall'utente in sintassi Wolfram Language.

    Conversioni:
        sin(x)  → Sin[x]
        cos(x)  → Cos[x]
        tan(x)  → Tan[x]
        exp(x)  → Exp[x]
        log(x)  → Log[x]
        ln(x)   → Log[x]
        sqrt(x) → Sqrt[x]
        abs(x)  → Abs[x]
        pi      → Pi
        e       → E
        =       → == (uguaglianza)
    """
    import re

    s = expr_str.strip()

    # -------------------------------------------------------------------------
    # 1) Converti '=' in '==' (ma non '==', '<=', '>=', '!=')
    # -------------------------------------------------------------------------
    s = re.sub(r'(?<![<>=!])=(?!=)', '==', s)

    # -------------------------------------------------------------------------
    # 2) Mappa funzioni comuni → sintassi Wolfram
    #    Prima sostituisci l'apertura, poi la chiusura corrispondente.
    #
    #    Strategia: trova il pattern `nomefunzione( ... )` con parentesi
    #    bilanciate e sostituisci con `NomeFunzione[ ... ]`.
    # -------------------------------------------------------------------------

    functions_map = {
        'sin': 'Sin',
        'cos': 'Cos',
        'tan': 'Tan',
        'sec': 'Sec',
        'csc': 'Csc',
        'cot': 'Cot',
        'asin': 'ArcSin',
        'acos': 'ArcCos',
        'atan': 'ArcTan',
        'asec': 'ArcSec',
        'acsc': 'ArcCsc',
        'acot': 'ArcCot',
        'sinh': 'Sinh',
        'cosh': 'Cosh',
        'tanh': 'Tanh',
        'sech': 'Sech',
        'csch': 'Csch',
        'coth': 'Coth',
        'asinh': 'ArcSinh',
        'acosh': 'ArcCosh',
        'atanh': 'ArcTanh',
        'asech': 'ArcSech',
        'acsch': 'ArcCsch',
        'acoth': 'ArcCoth',
        'exp': 'Exp',
        'log': 'Log',
        'ln': 'Log',
        'sqrt': 'Sqrt',
        'cbrt': 'CubeRoot',
        'abs': 'Abs',
    }

    # Sostituisci `funzione(...)` con `NomeFunzione[...]`
    # Nota: gestiamo parentesi annidate con un approccio iterativo semplice.
    for fn_name, wl_name in functions_map.items():
        # Pattern: nomefunzione( ... ) — cattura argomenti non annidati
        # Ripetiamo la sostituzione finché ci sono match (per gestire annidamenti)
        pattern = rf'\b{fn_name}\s*\(([^()]*)\)'
        while True:
            new_s = re.sub(pattern, rf'{wl_name}[\1]', s)
            if new_s == s:
                break
            s = new_s

    # -------------------------------------------------------------------------
    # 3) Sostituisci pi greco con Pi (standalone)
    # -------------------------------------------------------------------------
    s = re.sub(r'\bpi\b', 'Pi', s)

    # -------------------------------------------------------------------------
    # 4) Sostituisci 'e' standalone (numero di Eulero) con E
    #    Attenzione: non toccare 'e' dentro parole come 'exp', 'sinh', ecc.
    # -------------------------------------------------------------------------
    s = re.sub(r'(?<![a-zA-Z])e(?![a-zA-Z])', 'E', s)

    return s


def solve_equation_system(equations_str: List[str], variables: List[str],
                          use_wolfram: bool = False) -> Dict[str, Any]:
    """
    Risolve un sistema di equazioni.

    Parametri
    ---------
    equations_str : list of str
        Lista di equazioni come stringhe, es. ["x + y = 5", "x - y = 1"]
    variables : list of str
        Lista di variabili incognite, es. ["x", "y"]
    use_wolfram : bool
        Se True, prova prima Wolfram Engine

    Ritorna
    -------
    dict con success, solutions, solutions_latex, method, steps, ecc.
    """
    sp = _try_import_sympy()
    if sp is None:
        return {'success': False, 'error': 'sympy non installato'}

    try:
        # ---------------------------------------------------------------------
        # 1) Parse delle variabili
        # ---------------------------------------------------------------------
        symbols = [sp.Symbol(v.strip(), real=True) for v in variables]
        sym_dict = {v.strip(): sym for v, sym in zip(variables, symbols)}

        # ---------------------------------------------------------------------
        # 2) Parse delle equazioni
        # ---------------------------------------------------------------------
        equations = []
        steps = [f"\\text{{Sistema di {len(equations_str)} equazioni in {len(symbols)} incognite}}"]

        for eq_str in equations_str:
            eq_str_clean = eq_str.strip()
            if not eq_str_clean:
                continue

            if '=' in eq_str_clean:
                left_str, right_str = eq_str_clean.split('=', 1)
                left = sp.sympify(left_str.strip(), locals=sym_dict)
                right = sp.sympify(right_str.strip(), locals=sym_dict)
                equations.append(sp.Eq(left, right))
            else:
                # Assume = 0
                expr = sp.sympify(eq_str_clean, locals=sym_dict)
                equations.append(sp.Eq(expr, 0))

        if not equations:
            return {'success': False, 'error': 'Nessuna equazione valida'}

        steps.append(
            "\\text{Equazioni: } " + ", \\; ".join(sp.latex(eq) for eq in equations)
        )

        # ---------------------------------------------------------------------
        # 3) Classificazione: lineare o non lineare
        # ---------------------------------------------------------------------
        is_linear = _is_linear_system(equations, symbols, sp)

        # Verifica determinato/sovradeterminato/sottodeterminato
        n_eq = len(equations)
        n_var = len(symbols)
        is_square = (n_eq == n_var)

        if is_linear:
            steps.append("\\text{Sistema lineare}")
        else:
            steps.append("\\text{Sistema non lineare}")

        if n_eq < n_var:
            steps.append(f"\\text{{Sistema sottodeterminato ({n_eq} eq, {n_var} incognite)}}")
        elif n_eq > n_var:
            steps.append(f"\\text{{Sistema sovradeterminato ({n_eq} eq, {n_var} incognite)}}")

        # ---------------------------------------------------------------------
        # 4) Tentativo Wolfram (opzionale)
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
                })
                return wolfram_result
            elif wolfram_result:
                steps.append(
                    f"\\text{{Wolfram: {wolfram_result.get('error', 'fallito')}}}"
                )

        # ---------------------------------------------------------------------
        # 5) Risoluzione con SymPy
        # ---------------------------------------------------------------------
        try:
            if is_linear:
                # Prova linsolve per sistemi lineari
                solution_set = sp.linsolve(equations, symbols)
            else:
                # solve per non lineari
                sol_raw = sp.solve(equations, symbols, dict=True)
                if not sol_raw:
                    # Prova nonlinsolve
                    solution_set = sp.nonlinsolve(equations, symbols)
                else:
                    # Converti lista di dict in formato uniforme
                    solution_set = [tuple(sol.get(sym, sym) for sym in symbols) for sol in sol_raw]

            # Normalizza solution_set in una lista di tuple
            solutions_list = _normalize_solution_set(solution_set, symbols, sp)

        except Exception as e_solve:
            return {
                'success': False,
                'error': f'Errore nella risoluzione: {e_solve}',
                'steps': steps,
            }

        # ---------------------------------------------------------------------
        # 6) Analisi del risultato
        # ---------------------------------------------------------------------
        if not solutions_list:
            return {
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
            }

        # Verifica se è sottodeterminato (contiene parametri liberi)
        has_free_params = any(
            any(sol.free_symbols - set(symbols) for sol in tup)
            for tup in solutions_list
        ) if solutions_list else False

        # ---------------------------------------------------------------------
        # 7) Formattazione LaTeX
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

        steps.append(
            f"\\text{{Trovate {len(solutions_list)} soluzioni}}"
        )

        return {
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
        }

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

            # Verifica prodotti tra simboli
            for term in sp.Add.make_args(expr):
                syms_in_term = term.free_symbols & set(symbols)
                if len(syms_in_term) > 1:
                    # Prodotto di più variabili → non lineare
                    # A meno che non sia coefficiente numerico × variabile
                    return False
        return True
    except Exception:
        return False


def _normalize_solution_set(solution_set, symbols, sp) -> List:
    """
    Normalizza il risultato di linsolve/solve in una lista di tuple.
    """
    result = []

    if solution_set is None:
        return []

    # Caso linsolve: FiniteSet di tuple
    if hasattr(solution_set, '__iter__'):
        for item in solution_set:
            if isinstance(item, tuple):
                result.append(item)
            elif isinstance(item, dict):
                result.append(tuple(item.get(sym, sym) for sym in symbols))
            else:
                result.append((item,))

    return result