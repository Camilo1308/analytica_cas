"""
PolynomialSolver — Risoluzione di sistemi polinomiali tramite basi di Gröbner.

Strategia a cascata:
    1. Verifica preliminare (grado, numero di variabili)
    2. Cache lookup (Fase 4)
    3. Gröbner basis con ordine lex
    4. Fallback: solve() diretto
    5. Fallback: nonlinsolve()
    6. Fallback: Wolfram (se disponibile)

Con timeout di sicurezza per evitare esplosioni di complessità.

Riferimenti:
    - Buchberger, B. (1965). "Ein Algorithmus zum Auffinden der Basiselemente
      des Restklassenringes nach einem nulldimensionalen Polynomideal"
    - Cox, Little, O'Shea. "Ideals, Varieties, and Algorithms"
"""

import time
import signal
from contextlib import contextmanager
from typing import Dict, Any, List, Optional, Tuple

from result_cache import cache


# =============================================================================
# TIMEOUT CROSS-PLATFORM
# =============================================================================

class TimeoutError(Exception):
    """Errore sollevato quando un'operazione supera il timeout."""
    pass


@contextmanager
def timeout(seconds: int):
    """
    Context manager per timeout su Unix.
    Su Windows, il segnale SIGALRM non è disponibile: misura soltanto.
    """
    import platform

    if platform.system() == 'Windows':
        start = time.time()
        yield
        elapsed = time.time() - start
        if elapsed > seconds:
            raise TimeoutError(
                f"Operazione completata in {elapsed:.1f}s "
                f"(timeout consigliato: {seconds}s)"
            )
    else:
        def handler(signum, frame):
            raise TimeoutError(f"Timeout dopo {seconds}s")
        old_handler = signal.signal(signal.SIGALRM, handler)
        signal.alarm(seconds)
        try:
            yield
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)


# =============================================================================
# SOLVER PRINCIPALE
# =============================================================================

class PolynomialSolver:
    """Risolve sistemi polinomiali con strategie multiple a cascata."""

    MAX_DEGREE_WARN = 6
    MAX_VARIABLES = 6
    TIMEOUT_GROEBNER = 30
    TIMEOUT_SOLVE = 30

    @staticmethod
    def solve(equations: List, symbols: List, sp,
              timeout_seconds: int = 30,
              use_wolfram: bool = False,
              allow_complex: bool = True,
              verify: bool = True) -> Dict[str, Any]:
        """
        Risolve un sistema polinomiale.

        Ritorna un dict con:
            success, solutions, method, steps, n_solutions,
            is_determined, has_none, has_infinite, warnings,
            conditions, verification
        """
        start_time = time.time()
        warnings: List[str] = []
        steps: List[str] = []

        # ---------------------------------------------------------------------
        # 0. Cache lookup
        # ---------------------------------------------------------------------
        cache_key = None
        try:
            eq_strs = [
                f"{sp.sstr(eq.lhs)}={sp.sstr(eq.rhs)}"
                if hasattr(eq, 'lhs') else str(eq)
                for eq in equations
            ]
            var_strs = [str(s) for s in symbols]
            cache_options = {
                'allow_complex': allow_complex,
                'use_wolfram': use_wolfram,
                'verify': verify,
            }
            cache_key = cache.make_key(eq_strs, var_strs, cache_options)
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
        n_eq = len(equations)
        n_var = len(symbols)

        # Estrai i polinomi (lhs - rhs)
        polys = []
        for eq in equations:
            if hasattr(eq, 'lhs') and hasattr(eq, 'rhs'):
                polys.append(eq.lhs - eq.rhs)
            else:
                polys.append(eq)

        # Grado massimo
        max_degree = 0
        for poly in polys:
            try:
                p = sp.Poly(poly, *symbols)
                max_degree = max(max_degree, p.total_degree())
            except Exception:
                pass

        steps.append(
            f"\\text{{Sistema polinomiale di grado massimo {max_degree} "
            f"in {n_var} incognite}}"
        )

        if n_var > PolynomialSolver.MAX_VARIABLES:
            warnings.append(
                f"Sistema con {n_var} variabili: la risoluzione potrebbe "
                f"essere molto lenta (limite consigliato: "
                f"{PolynomialSolver.MAX_VARIABLES})"
            )

        if max_degree > PolynomialSolver.MAX_DEGREE_WARN:
            warnings.append(
                f"Grado massimo {max_degree}: la risoluzione potrebbe "
                f"essere molto lenta (limite consigliato: "
                f"{PolynomialSolver.MAX_DEGREE_WARN})"
            )

        # ---------------------------------------------------------------------
        # 2. Caso banale: nessuna equazione
        # ---------------------------------------------------------------------
        if n_eq == 0:
            return {
                'success': True,
                'solutions': [],
                'method': 'Nessuna equazione',
                'steps': steps + ["\\text{Nessuna equazione da risolvere}"],
                'n_solutions': 0,
                'is_determined': False,
                'has_none': False,
                'has_infinite': True,
                'warnings': warnings,
                'conditions': [],
                'verification': None,
                'from_cache': False,
            }

        # ---------------------------------------------------------------------
        # 3. Gröbner basis
        # ---------------------------------------------------------------------
        try:
            with timeout(timeout_seconds):
                groebner_result = PolynomialSolver._try_groebner(
                    polys, symbols, sp, steps,
                    equations=equations,
                    allow_complex=allow_complex,
                    verify=verify,
                    cache_key=cache_key,
                )
                if groebner_result is not None:
                    groebner_result['warnings'] = warnings
                    groebner_result['elapsed'] = time.time() - start_time
                    groebner_result['from_cache'] = False
                    return groebner_result
        except TimeoutError as e:
            warnings.append(f"Gröbner timeout: {e}")
        except Exception as e:
            warnings.append(f"Gröbner errore: {e}")

        # ---------------------------------------------------------------------
        # 4. Fallback: solve() diretto
        # ---------------------------------------------------------------------
        try:
            with timeout(timeout_seconds):
                solve_result = PolynomialSolver._try_solve(
                    equations, symbols, sp, steps,
                    allow_complex=allow_complex,
                    verify=verify,
                    cache_key=cache_key,
                )
                if solve_result is not None:
                    solve_result['warnings'] = warnings
                    solve_result['elapsed'] = time.time() - start_time
                    solve_result['from_cache'] = False
                    return solve_result
        except TimeoutError as e:
            warnings.append(f"solve timeout: {e}")
        except Exception as e:
            warnings.append(f"solve errore: {e}")

        # ---------------------------------------------------------------------
        # 5. Fallback: nonlinsolve()
        # ---------------------------------------------------------------------
        try:
            with timeout(timeout_seconds):
                nonlin_result = PolynomialSolver._try_nonlinsolve(
                    equations, symbols, sp, steps,
                    allow_complex=allow_complex,
                    verify=verify,
                    cache_key=cache_key,
                )
                if nonlin_result is not None:
                    nonlin_result['warnings'] = warnings
                    nonlin_result['elapsed'] = time.time() - start_time
                    nonlin_result['from_cache'] = False
                    return nonlin_result
        except TimeoutError as e:
            warnings.append(f"nonlinsolve timeout: {e}")
        except Exception as e:
            warnings.append(f"nonlinsolve errore: {e}")

        # ---------------------------------------------------------------------
        # 6. Fallback: Wolfram
        # ---------------------------------------------------------------------
        if use_wolfram:
            try:
                from equation_system_solver import _try_wolfram_solve
                eq_strs = [f"{sp.sstr(eq.lhs)} = {sp.sstr(eq.rhs)}"
                           for eq in equations]
                var_strs = [str(s) for s in symbols]
                wr = _try_wolfram_solve(eq_strs, var_strs)
                if wr and wr.get('success'):
                    wr['warnings'] = warnings
                    wr['elapsed'] = time.time() - start_time
                    wr['steps'] = steps
                    wr['conditions'] = []
                    wr['verification'] = None
                    wr['from_cache'] = False
                    return wr
            except Exception as e:
                warnings.append(f"Wolfram errore: {e}")

        # ---------------------------------------------------------------------
        # 7. Nessuna strategia ha funzionato
        # ---------------------------------------------------------------------
        return {
            'success': False,
            'error': 'Nessuna strategia di risoluzione ha prodotto risultati',
            'method': 'Fallito',
            'steps': steps,
            'warnings': warnings,
            'n_solutions': 0,
            'is_determined': n_eq == n_var,
            'has_none': False,
            'has_infinite': False,
            'conditions': [],
            'verification': None,
            'from_cache': False,
            'elapsed': time.time() - start_time,
        }

    # -------------------------------------------------------------------------
    # STRATEGIA 1: Gröbner basis
    # -------------------------------------------------------------------------

    @staticmethod
    def _try_groebner(polys: List, symbols: List, sp,
                      steps: List[str],
                      equations: List = None,
                      allow_complex: bool = True,
                      verify: bool = True,
                      cache_key: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """
        Tenta la risoluzione con base di Gröbner in ordine lex.
        """
        from sympy import groebner

        try:
            G = groebner(polys, *symbols, order='lex')
        except Exception as e:
            steps.append(f"\\text{{Gröbner non calcolabile: {e}}}")
            return None

        try:
            G_list = list(G.exprs)
        except Exception:
            G_list = list(G)

        # ---------------------------------------------------------------------
        # Base vuota → infinite soluzioni
        # ---------------------------------------------------------------------
        if not G_list:
            result = {
                'success': True,
                'solutions': [],
                'method': 'Gröbner basis (base vuota)',
                'steps': steps + [
                    "\\text{Base di Gröbner vuota → infinite soluzioni}"
                ],
                'n_solutions': 0,
                'is_determined': False,
                'has_none': False,
                'has_infinite': True,
                'conditions': [],
                'verification': None,
            }
            PolynomialSolver._save_to_cache(cache_key, result)
            return result

        # ---------------------------------------------------------------------
        # Costante non nulla → sistema impossibile
        # ---------------------------------------------------------------------
        for poly in G_list:
            if poly.is_constant() and poly != 0:
                result = {
                    'success': True,
                    'solutions': [],
                    'method': 'Gröbner basis (sistema impossibile)',
                    'steps': steps + [
                        "\\text{La base di Gröbner contiene una costante "
                        "non nulla → sistema impossibile}"
                    ],
                    'n_solutions': 0,
                    'is_determined': True,
                    'has_none': True,
                    'has_infinite': False,
                    'conditions': [],
                    'verification': None,
                }
                PolynomialSolver._save_to_cache(cache_key, result)
                return result

        steps.append(
            f"\\text{{Base di Gröbner calcolata ({len(G_list)} elementi)}}"
        )

        # ---------------------------------------------------------------------
        # Risoluzione sulla base
        # ---------------------------------------------------------------------
        try:
            solutions = sp.solve(G_list, symbols, dict=True)
        except Exception as e:
            steps.append(f"\\text{{Solve sulla base fallito: {e}}}")
            return None

        if not solutions:
            result = {
                'success': True,
                'solutions': [],
                'method': 'Gröbner basis',
                'steps': steps + ["\\text{Nessuna soluzione trovata}"],
                'n_solutions': 0,
                'is_determined': len(symbols) == len(polys),
                'has_none': True,
                'has_infinite': False,
                'conditions': [],
                'verification': None,
            }
            PolynomialSolver._save_to_cache(cache_key, result)
            return result

        # Normalizza
        solutions_tuples = PolynomialSolver._normalize_solutions(
            solutions, symbols, sp
        )

        # ---------------------------------------------------------------------
        # Verifica
        # ---------------------------------------------------------------------
        verification_result = None
        conditions = []

        if verify and equations is not None:
            try:
                from solution_verifier import SolutionVerifier
                verification_result = SolutionVerifier.verify(
                    equations, symbols, solutions_tuples, sp,
                    allow_complex=allow_complex,
                )
                solutions_tuples = verification_result['verified']

                original_symbols = set(symbols)
                conditions = SolutionVerifier.extract_conditions(
                    solutions_tuples, symbols, original_symbols, sp
                )
            except Exception as e:
                steps.append(f"\\text{{Verifica fallita: {e}}}")

        steps.append(
            f"\\text{{Trovate {len(solutions_tuples)} soluzioni}}"
        )

        result = {
            'success': True,
            'solutions': solutions_tuples,
            'method': 'Gröbner basis (lex)',
            'steps': steps,
            'n_solutions': len(solutions_tuples),
            'is_determined': True,
            'has_none': False,
            'has_infinite': False,
            'conditions': conditions,
            'verification': verification_result,
        }
        PolynomialSolver._save_to_cache(cache_key, result)
        return result

    # -------------------------------------------------------------------------
    # STRATEGIA 2: solve() diretto
    # -------------------------------------------------------------------------

    @staticmethod
    def _try_solve(equations: List, symbols: List, sp,
                   steps: List[str],
                   allow_complex: bool = True,
                   verify: bool = True,
                   cache_key: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Tenta la risoluzione con sp.solve()."""
        try:
            solutions = sp.solve(equations, symbols, dict=True)
        except Exception as e:
            steps.append(f"\\text{{solve fallito: {e}}}")
            return None

        if not solutions:
            result = {
                'success': True,
                'solutions': [],
                'method': 'SymPy solve (nessuna soluzione)',
                'steps': steps + ["\\text{solve non ha trovato soluzioni}"],
                'n_solutions': 0,
                'is_determined': len(equations) == len(symbols),
                'has_none': True,
                'has_infinite': False,
                'conditions': [],
                'verification': None,
            }
            PolynomialSolver._save_to_cache(cache_key, result)
            return result

        solutions_tuples = PolynomialSolver._normalize_solutions(
            solutions, symbols, sp
        )

        verification_result = None
        conditions = []
        if verify:
            try:
                from solution_verifier import SolutionVerifier
                verification_result = SolutionVerifier.verify(
                    equations, symbols, solutions_tuples, sp,
                    allow_complex=allow_complex,
                )
                solutions_tuples = verification_result['verified']
                conditions = SolutionVerifier.extract_conditions(
                    solutions_tuples, symbols, set(symbols), sp
                )
            except Exception:
                pass

        steps.append(
            f"\\text{{solve ha trovato {len(solutions_tuples)} soluzioni}}"
        )

        result = {
            'success': True,
            'solutions': solutions_tuples,
            'method': 'SymPy solve',
            'steps': steps,
            'n_solutions': len(solutions_tuples),
            'is_determined': len(equations) == len(symbols),
            'has_none': False,
            'has_infinite': False,
            'conditions': conditions,
            'verification': verification_result,
        }
        PolynomialSolver._save_to_cache(cache_key, result)
        return result

    # -------------------------------------------------------------------------
    # STRATEGIA 3: nonlinsolve()
    # -------------------------------------------------------------------------

    @staticmethod
    def _try_nonlinsolve(equations: List, symbols: List, sp,
                         steps: List[str],
                         allow_complex: bool = True,
                         verify: bool = True,
                         cache_key: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Tenta la risoluzione con sp.nonlinsolve()."""
        try:
            result = sp.nonlinsolve(equations, symbols)
        except Exception as e:
            steps.append(f"\\text{{nonlinsolve fallito: {e}}}")
            return None

        if result is None:
            return None

        try:
            result_list = list(result)
        except Exception:
            return None

        if not result_list:
            result_dict = {
                'success': True,
                'solutions': [],
                'method': 'SymPy nonlinsolve (nessuna soluzione)',
                'steps': steps + ["\\text{nonlinsolve non ha trovato soluzioni}"],
                'n_solutions': 0,
                'is_determined': len(equations) == len(symbols),
                'has_none': True,
                'has_infinite': False,
                'conditions': [],
                'verification': None,
            }
            PolynomialSolver._save_to_cache(cache_key, result_dict)
            return result_dict

        solutions_tuples = [tuple(item) for item in result_list]

        verification_result = None
        conditions = []
        if verify:
            try:
                from solution_verifier import SolutionVerifier
                verification_result = SolutionVerifier.verify(
                    equations, symbols, solutions_tuples, sp,
                    allow_complex=allow_complex,
                )
                solutions_tuples = verification_result['verified']
                conditions = SolutionVerifier.extract_conditions(
                    solutions_tuples, symbols, set(symbols), sp
                )
            except Exception:
                pass

        steps.append(
            f"\\text{{nonlinsolve ha trovato {len(solutions_tuples)} soluzioni}}"
        )

        result_dict = {
            'success': True,
            'solutions': solutions_tuples,
            'method': 'SymPy nonlinsolve',
            'steps': steps,
            'n_solutions': len(solutions_tuples),
            'is_determined': len(equations) == len(symbols),
            'has_none': False,
            'has_infinite': False,
            'conditions': conditions,
            'verification': verification_result,
        }
        PolynomialSolver._save_to_cache(cache_key, result_dict)
        return result_dict

    # -------------------------------------------------------------------------
    # HELPERS
    # -------------------------------------------------------------------------

    @staticmethod
    def _normalize_solutions(solutions: List, symbols: List, sp) -> List[Tuple]:
        """Normalizza le soluzioni in tuple ordinate secondo l'ordine dei simboli."""
        result = []

        if not isinstance(solutions, list):
            solutions = [solutions]

        for sol in solutions:
            if isinstance(sol, dict):
                tup = tuple(sol.get(sym, sym) for sym in symbols)
                result.append(tup)
            elif isinstance(sol, (tuple, list)):
                result.append(tuple(sol))
            elif hasattr(sol, '__iter__') and not isinstance(sol, str):
                try:
                    for item in sol:
                        if isinstance(item, tuple):
                            result.append(item)
                        else:
                            result.append((item,))
                except Exception:
                    result.append((sol,))
            else:
                result.append((sol,))

        return result

    @staticmethod
    def _save_to_cache(cache_key: Optional[str], result: Dict[str, Any]):
        """
        Salva il risultato in cache se la chiave è valida.
        Rimuove i campi non serializzabili.
        """
        if not cache_key:
            return
        try:
            result_copy = dict(result)
            # Rimuovi i campi che non sono JSON-serializable
            result_copy.pop('steps', None)  # steps è grande e poco utile
            result_copy.pop('equations', None)
            result_copy.pop('symbols', None)
            # Marca come proveniente dalla cache
            result_copy['from_cache'] = False
            cache.set(cache_key, result_copy)
        except Exception as e:
            print(f"[cache] Save error: {e}")

    @staticmethod
    def format_solutions_latex(solutions: List[Tuple], symbols: List, sp) -> List[str]:
        """
        Converte una lista di tuple in stringhe LaTeX per il frontend.
        Esempio: [(1, 2)] → ["x = 1 \\quad y = 2"]
        """
        latex_list = []
        for tup in solutions:
            parts = []
            for sym, val in zip(symbols, tup):
                parts.append(f"{sp.latex(sym)} = {sp.latex(val)}")
            latex_list.append(" \\quad ".join(parts))
        return latex_list


# =============================================================================
# FUNZIONE DI COMODO
# =============================================================================

def solve_polynomial_system(equations: List, symbols: List,
                             timeout_seconds: int = 30,
                             use_wolfram: bool = False,
                             allow_complex: bool = True,
                             verify: bool = True) -> Dict[str, Any]:
    """
    Funzione di comodo: importa sympy e chiama PolynomialSolver.solve().
    """
    import sympy as sp
    return PolynomialSolver.solve(
        equations, symbols, sp,
        timeout_seconds=timeout_seconds,
        use_wolfram=use_wolfram,
        allow_complex=allow_complex,
        verify=verify,
    )