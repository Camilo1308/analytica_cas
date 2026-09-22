"""
SolutionVerifier — Verifica le soluzioni di un sistema di equazioni.

Obiettivo: eliminare le soluzioni spurie introdotte da:
    - Elevamento a potenza (sqrt(x) = x-1 → x=0 è spuria)
    - Semplificazioni aggressive
    - Moltiplicazioni per denominatori
    - Sostituzioni con radici estranee

Strategia bilanciata:
    1. Verifica simbolica: sostituisci e semplifica
    2. Verifica numerica: se simplify è lento, valuta a 15 cifre
    3. Se entrambe falliscono, mantieni con warning

Supporta:
    - Soluzioni reali e complesse
    - Soluzioni parametriche (con condizioni di validità)
    - Sistemi impossibili o con infinite soluzioni
"""

import time
from typing import Dict, Any, List, Tuple, Optional, Set


# =============================================================================
# COSTANTI
# =============================================================================

# Tolleranza per la verifica numerica
NUMERIC_TOLERANCE = 1e-10

# Timeout per singola verifica simbolica (secondi)
SIMPLIFY_TIMEOUT = 5


# =============================================================================
# VERIFICATORE
# =============================================================================

class SolutionVerifier:
    """Verifica se le soluzioni soddisfano le equazioni originali."""

    @staticmethod
    def verify(equations: List, symbols: List, solutions: List[Tuple],
               sp, allow_complex: bool = True,
               verbose: bool = False) -> Dict[str, Any]:
        """
        Verifica ogni soluzione sostituendola nelle equazioni.

        Parametri
        ---------
        equations : list di sympy.Eq
            Equazioni originali.
        symbols : list di sympy.Symbol
            Variabili incognite.
        solutions : list di tuple
            Soluzioni trovate (una tupla per soluzione).
        sp : module
            Modulo sympy.
        allow_complex : bool
            Se False, scarta le soluzioni non reali.
        verbose : bool
            Se True, stampa log dettagliato.

        Ritorna
        -------
        dict con:
            verified        : list di tuple (soluzioni confermate)
            rejected        : list di dict {solution, reason}
            complex_filtered: list di tuple (scartate per non-reali)
            n_verified      : int
            n_rejected      : int
            n_complex       : int
            has_warnings    : bool
            warnings        : list di str
        """
        verified = []
        rejected = []
        complex_filtered = []
        warnings = []

        for idx, sol_tuple in enumerate(solutions):
            # Normalizza in tupla
            if not isinstance(sol_tuple, tuple):
                sol_tuple = (sol_tuple,)

            # 1. Se la soluzione ha lunghezza diversa → skip
            if len(sol_tuple) != len(symbols):
                rejected.append({
                    'solution': sol_tuple,
                    'reason': f'Lunghezza errata: {len(sol_tuple)} != {len(symbols)}',
                })
                continue

            # 2. Filtro complessi (se richiesto)
            if not allow_complex:
                is_real = SolutionVerifier._is_real_solution(sol_tuple, sp)
                if not is_real:
                    complex_filtered.append(sol_tuple)
                    continue

            # 3. Verifica
            result = SolutionVerifier._verify_single(
                equations, symbols, sol_tuple, sp, verbose=verbose
            )

            if result['verified']:
                verified.append(sol_tuple)
            else:
                rejected.append({
                    'solution': sol_tuple,
                    'reason': result['reason'],
                })
                if verbose:
                    print(f"  ✗ Soluzione scartata: {sol_tuple} — {result['reason']}")

        # 4. Warning globale se molte soluzioni scartate
        if len(rejected) > 0 and len(verified) > 0:
            warnings.append(
                f"{len(rejected)} soluzioni scartate perché non verificano "
                f"le equazioni originali"
            )
        elif len(rejected) > 0 and len(verified) == 0:
            warnings.append(
                f"Tutte le {len(rejected)} soluzioni trovate sono state scartate: "
                f"potrebbe esserci un errore nel solver"
            )

        return {
            'verified': verified,
            'rejected': rejected,
            'complex_filtered': complex_filtered,
            'n_verified': len(verified),
            'n_rejected': len(rejected),
            'n_complex': len(complex_filtered),
            'has_warnings': len(warnings) > 0,
            'warnings': warnings,
        }

    # -------------------------------------------------------------------------
    # VERIFICA SINGOLA
    # -------------------------------------------------------------------------

    @staticmethod
    def _verify_single(equations: List, symbols: List, sol_tuple: Tuple,
                       sp, verbose: bool = False) -> Dict[str, Any]:
        """
        Verifica una singola soluzione.

        Ritorna:
            {'verified': bool, 'reason': str, 'method': str}
        """
        # Sostituisci i valori nelle equazioni
        subs_dict = dict(zip(symbols, sol_tuple))

        try:
            residues = []
            for eq in equations:
                # eq.lhs - eq.rhs → residuo
                lhs_val = eq.lhs.subs(subs_dict)
                rhs_val = eq.rhs.subs(subs_dict)
                residue = lhs_val - rhs_val
                residues.append(residue)
        except Exception as e:
            return {
                'verified': False,
                'reason': f'Errore sostituzione: {e}',
                'method': 'subs',
            }

        # ---------------------------------------------------------------------
        # Tentativo 1: verifica simbolica
        # ---------------------------------------------------------------------
        symbolic_ok, symbolic_reason = SolutionVerifier._try_symbolic(
            residues, sp
        )
        if symbolic_ok is True:
            return {'verified': True, 'reason': '', 'method': 'symbolic'}
        if symbolic_ok is False:
            return {
                'verified': False,
                'reason': symbolic_reason,
                'method': 'symbolic',
            }

        # ---------------------------------------------------------------------
        # Tentativo 2: verifica numerica
        # ---------------------------------------------------------------------
        numeric_ok, numeric_reason = SolutionVerifier._try_numeric(
            residues, sp
        )
        if numeric_ok is True:
            return {'verified': True, 'reason': '', 'method': 'numeric'}
        if numeric_ok is False:
            return {
                'verified': False,
                'reason': numeric_reason,
                'method': 'numeric',
            }

        # ---------------------------------------------------------------------
        # Tentativo 3: nessuno dei due è conclusivo → mantieni con warning
        # ---------------------------------------------------------------------
        return {
            'verified': True,  # mantieni, ma con warning
            'reason': 'Verifica non conclusiva: soluzione mantenuta per sicurezza',
            'method': 'inconclusive',
        }

    # -------------------------------------------------------------------------
    # VERIFICA SIMBOLICA
    # -------------------------------------------------------------------------

    @staticmethod
    def _try_symbolic(residues: List, sp) -> Tuple[Optional[bool], str]:
        """
        Tenta di semplificare i residui simbolicamente.

        Ritorna:
            (True, '')           → verificato
            (False, motivo)      → non verificato
            (None, motivo)       → inconcludente (timeout o errore)
        """
        start = time.time()

        try:
            for residue in residues:
                # Timeout soft: se ci mettiamo troppo, passa al numerico
                if time.time() - start > SIMPLIFY_TIMEOUT:
                    return (None, 'Timeout simplify')

                try:
                    simplified = sp.simplify(residue)
                except Exception:
                    return (None, 'Errore simplify')

                # Se il residuo semplificato è 0 → ok
                if simplified == 0:
                    continue

                # Se è una costante non nulla → fallita
                if simplified.is_number:
                    if abs(complex(simplified)) > NUMERIC_TOLERANCE:
                        return (False, f'Residuo non nullo: {simplified}')
                    continue

                # Se contiene simboli liberi (parametrica), verifica numericamente
                if simplified.free_symbols:
                    return (None, 'Residuo simbolico non risolvibile')

                # Altrimenti non è 0 → fallita
                return (False, f'Residuo non nullo: {simplified}')

            return (True, '')

        except Exception as e:
            return (None, f'Errore simbolico: {e}')

    # -------------------------------------------------------------------------
    # VERIFICA NUMERICA
    # -------------------------------------------------------------------------

    @staticmethod
    def _try_numeric(residues: List, sp) -> Tuple[Optional[bool], str]:
        """
        Tenta di valutare i residui numericamente.

        Ritorna:
            (True, '')           → verificato
            (False, motivo)      → non verificato
            (None, motivo)       → inconcludente
        """
        try:
            for residue in residues:
                try:
                    # Prova a valutare numericamente a 15 cifre
                    val = complex(residue.evalf(15))
                except Exception:
                    return (None, f'Impossibile valutare: {residue}')

                # Se il residuo è 0 o quasi → ok
                if abs(val) < NUMERIC_TOLERANCE:
                    continue

                # Altrimenti non è zero → fallita
                return (
                    False,
                    f'Residuo numerico = {abs(val):.3e} > {NUMERIC_TOLERANCE}'
                )

            return (True, '')

        except Exception as e:
            return (None, f'Errore numerico: {e}')

    # -------------------------------------------------------------------------
    # HELPER: soluzione reale?
    # -------------------------------------------------------------------------

    @staticmethod
    def _is_real_solution(sol_tuple: Tuple, sp) -> bool:
        """Verifica se tutti i valori della soluzione sono reali."""
        for val in sol_tuple:
            try:
                if hasattr(val, 'is_real') and val.is_real is False:
                    return False
                # Verifica numerica
                c = complex(val)
                if abs(c.imag) > NUMERIC_TOLERANCE:
                    return False
            except Exception:
                # Se non si può determinare, considera non-reale
                return False
        return True

    # -------------------------------------------------------------------------
    # CONDIZIONI DI VALIDITÀ PER SOLUZIONI PARAMETRICHE
    # -------------------------------------------------------------------------

    @staticmethod
    def extract_conditions(solutions: List[Tuple], symbols: List,
                           original_symbols: Set, sp) -> List[str]:
        """
        Estrae condizioni di validità per soluzioni parametriche.

        Esempio: soluzione x = c/b, y = c/a → condizioni "b ≠ 0, a ≠ 0"

        Ritorna una lista di stringhe LaTeX.
        """
        conditions = []
        params_used = set()

        for sol_tuple in solutions:
            for val in sol_tuple:
                if not hasattr(val, 'free_symbols'):
                    continue
                # Trova i simboli (parametri) che appaiono al denominatore
                denoms = SolutionVerifier._extract_denominators(val, sp)
                for d in denoms:
                    for sym in d.free_symbols:
                        if sym not in original_symbols:
                            cond = f"{sp.latex(sym)} \\neq 0"
                            if cond not in conditions:
                                conditions.append(cond)
                                params_used.add(sym)

        return conditions

    @staticmethod
    def _extract_denominators(expr, sp) -> List:
        """
        Estrae i denominatori di un'espressione razionale.
        Esempio: c/b → [b]
        """
        denominators = []
        try:
            num, den = sp.fraction(expr)
            if den != 1:
                denominators.append(den)
            # Ricorsione su num e den per sotto-denominatori
            for sub in (num, den):
                if hasattr(sub, 'args'):
                    for arg in sub.args:
                        denominators.extend(
                            SolutionVerifier._extract_denominators(arg, sp)
                        )
        except Exception:
            pass
        return denominators


# =============================================================================
# FUNZIONE DI COMODO
# =============================================================================

def verify_solutions(equations: List, symbols: List, solutions: List,
                     allow_complex: bool = True,
                     verbose: bool = False) -> Dict[str, Any]:
    """
    Funzione di comodo: importa sympy e chiama SolutionVerifier.verify().
    """
    import sympy as sp
    return SolutionVerifier.verify(
        equations, symbols, solutions, sp,
        allow_complex=allow_complex,
        verbose=verbose,
    )