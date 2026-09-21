"""
Bridge Python ↔ Wolfram Engine per il CAS.

Fornisce:
- Sessione persistente con gestione errori
- Conversione di PDE/espressioni dal formato utente a Wolfram Language
- Formattazione risultati in LaTeX
- Fallback sicuro se Wolfram Engine non è disponibile
"""

import re
import traceback
from typing import Optional, Dict, Any, List

# -----------------------------------------------------------------------------
# Import opzionale di wolframclient
# -----------------------------------------------------------------------------
try:
    from wolframclient.evaluation import WolframLanguageSession
    from wolframclient.language import wl, wlexpr
    WOLFRAM_AVAILABLE = True
except ImportError:
    WOLFRAM_AVAILABLE = False
    print("[wolfram_bridge] wolframclient non installato. Wolfram Engine disabilitato.")

import subprocess

def _cleanup_zombie_kernels():
    """
    Termina eventuali processi WolframKernel.exe rimasti attivi
    da sessioni precedenti. Necessario con la licenza gratuita
    che consente un solo processo alla volta.
    """
    try:
        result = subprocess.run(
            ['taskkill', '/F', '/IM', 'WolframKernel.exe'],
            capture_output=True, text=True, timeout=5
        )
        if 'SUCCESS' in result.stdout or 'successo' in result.stdout.lower():
            print("[wolfram_bridge] Cleanup: kernel zombie terminati")
    except Exception:
        pass  # Nessun kernel attivo o taskkill non disponibile
# -----------------------------------------------------------------------------
# Sessione globale (singleton)
# -----------------------------------------------------------------------------
_wolfram_session: Optional['WolframLanguageSession'] = None
_wolfram_status: str = "not_initialized"


def init_wolfram_session(kernel_path=None):
    global _wolfram_session, _wolfram_status
    
    if not WOLFRAM_AVAILABLE:
        _wolfram_status = "library_missing"
        return False
    
    if _wolfram_session is not None:
        return True
    
    # NUOVO: cleanup kernel zombie prima di avviare
    _cleanup_zombie_kernels()
    
    try:
        if kernel_path:
            _wolfram_session = WolframLanguageSession(
                kernel_path,
                init_timeout=60,
                eval_timeout=120,
            )
        else:
            _wolfram_session = WolframLanguageSession(
                init_timeout=60,
                eval_timeout=120,
            )
        _wolfram_session.evaluate(wl.Identity(1))
        _wolfram_status = "ready"
        print("[wolfram_bridge] Sessione Wolfram Engine inizializzata.")
        return True
    except Exception as e:
        _wolfram_status = f"init_failed: {e}"
        print(f"[wolfram_bridge] Impossibile avviare Wolfram Engine: {e}")
        _wolfram_session = None
        return False


def close_wolfram_session() -> None:
    """Chiude la sessione Wolfram."""
    global _wolfram_session, _wolfram_status

    if _wolfram_session is not None:
        try:
            _wolfram_session.terminate()
        except Exception:
            pass
        _wolfram_session = None
        _wolfram_status = "closed"


def get_wolfram_status() -> Dict[str, Any]:
    """Restituisce lo stato della sessione Wolfram."""
    return {
        'available': WOLFRAM_AVAILABLE,
        'status': _wolfram_status,
        'session_active': _wolfram_session is not None,
    }


# -----------------------------------------------------------------------------
# Preprocessing: notazione utente → Wolfram Language
# -----------------------------------------------------------------------------

def _preprocess_pde_notation(pde_str: str, u_name: str = 'u',
                              vars_list: List[str] = None) -> str:
    """
    Converte la notazione compatta in sintassi Wolfram Language.

    Esempi:
        "u_xx + u_yy = 0"  →  "D[u[x, y], {x, 2}] + D[u[x, y], {y, 2}] == 0"
        "u_x = u"          →  "D[u[x, y], x] == u[x, y]"
    """
    if vars_list is None:
        vars_list = ['x', 'y']

    vars_str = ", ".join(vars_list)
    u_call = f"{u_name}[{vars_str}]"

    s = pde_str.strip()

    # = → == (equazione Wolfram)
    s = re.sub(r'(?<![<>=!])=(?!=)', '==', s)

    # Notazione compatta: u_xx, u_xy, ecc.
    def replace_compact_deriv(match):
        subscript = match.group(1)
        counts = {}
        for ch in subscript:
            counts[ch] = counts.get(ch, 0) + 1

        deriv_args = []
        for var_char, n in counts.items():
            if n == 1:
                deriv_args.append(var_char)
            else:
                deriv_args.append(f"{{{var_char}, {n}}}")

        return f"D[{u_call}, {', '.join(deriv_args)}]"

    s = re.sub(rf"\b{u_name}_([a-zA-Z]+)\b", replace_compact_deriv, s)

    # u da sola → u[x, y]
    s = re.sub(rf"\b{u_name}\b(?!\s*[\[\_])", u_call, s)

    # pi → Pi
    s = re.sub(r'\bpi\b', 'Pi', s)

    return s


# -----------------------------------------------------------------------------
# Risoluzione PDE con Wolfram Engine
# -----------------------------------------------------------------------------

def solve_pde_with_wolfram(pde_str: str, u_name: str = 'u',
                            x_name: str = 'x', y_name: str = 'y',
                            ics: Optional[List[str]] = None) -> Dict[str, Any]:
    """
    Risolve una PDE usando Wolfram Engine (DSolve).

    Ritorna dict con success, solution, solution_latex, method, steps.
    """
    if not WOLFRAM_AVAILABLE or _wolfram_session is None:
        return {
            'success': False,
            'error': 'Wolfram Engine non disponibile',
            'hint': 'Installa Wolfram Engine e wolframclient, poi riavvia il server'
        }

    try:
        wl_pde = _preprocess_pde_notation(pde_str, u_name, [x_name, y_name])

        if ics:
            ics_str = ", ".join(ics)
            wl_command = (
                f"DSolve[{{{wl_pde}, {ics_str}}}, {u_name}, "
                f"{{{x_name}, {y_name}}}]"
            )
        else:
            wl_command = (
                f"DSolve[{wl_pde}, {u_name}, {{{x_name}, {y_name}}}]"
            )

        steps = [
            f"\\text{{Comando Wolfram: }} \\texttt{{{wl_command}}}"
        ]

        wl_result = _wolfram_session.evaluate(wlexpr(wl_command))
        result_str = str(wl_result)

        # DSolve non valutato = nessuna soluzione trovata
        if result_str.startswith('DSolve['):
            return {
                'success': False,
                'error': 'DSolve non ha trovato una soluzione simbolica',
                'raw_wolfram': result_str,
                'steps': steps + [
                    "\\text{DSolve non ha prodotto una soluzione in forma chiusa.}",
                    "\\text{Aggiungi condizioni al bordo o usa il risolutore numerico.}"
                ]
            }

        # Conversione LaTeX
        try:
            latex_result = _wolfram_session.evaluate(
                wl.ToString(wl.TeXForm(wl_result))
            )
            if isinstance(latex_result, bytes):
                latex_result = latex_result.decode('utf-8')
        except Exception as e_latex:
            latex_result = result_str
            steps.append(f"\\text{{LaTeX fallito: {e_latex}}}")

        latex_clean = latex_result.replace('\\{', '{').replace('\\}', '}')

        steps.append(f"\\text{{Soluzione: }} {latex_clean}")

        return {
            'success': True,
            'solution': result_str,
            'solution_latex': latex_clean,
            'raw_wolfram': result_str,
            'method': 'Wolfram Engine (DSolve)',
            'engine': 'wolfram',
            'steps': steps,
        }

    except Exception as e:
        traceback.print_exc()
        return {
            'success': False,
            'error': f'Errore Wolfram Engine: {e}',
            'traceback': traceback.format_exc()
        }