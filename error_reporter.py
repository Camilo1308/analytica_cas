"""
ErrorReporter — Sistema unificato di report errori per il CAS.

Trasforma eccezioni Python in messaggi user-friendly con:
    - reason      : cosa è successo (in italiano)
    - hint        : suggerimento su come procedere
    - suggestion  : azione concreta consigliata
    - category    : tipo di errore (input, computation, system, timeout)
    - severity    : livello (info, warning, error, critical)
    - original    : messaggio tecnico originale (per debug)

Uso:
    from error_reporter import ErrorReporter, classify_exception

    try:
        # ... codice che può fallire ...
    except Exception as e:
        report = classify_exception(e, context={'action': 'solve_equation'})
        return jsonify(report.to_dict())
"""

import re
import traceback
from typing import Dict, Any, Optional, List


# =============================================================================
# CLASSIFICAZIONE
# =============================================================================

class ErrorCategory:
    INPUT = 'input'              # errore di sintassi/input utente
    COMPUTATION = 'computation'  # errore durante il calcolo
    SYSTEM = 'system'            # errore di sistema/backend
    TIMEOUT = 'timeout'          # operazione troppo lunga
    NOT_SUPPORTED = 'not_supported'  # funzionalità non supportata
    NETWORK = 'network'          # errore di rete


class Severity:
    INFO = 'info'
    WARNING = 'warning'
    ERROR = 'error'
    CRITICAL = 'critical'


# =============================================================================
# REGOLE DI PATTERN MATCHING
# =============================================================================

# Ogni regola: (pattern_regex, categoria, severità, reason, hint, suggestion)
_ERROR_RULES = [
    # -------------------------------------------------------------------------
    # Errori di sintassi/parsing
    # -------------------------------------------------------------------------
    (
        r"Errore sintassi|invalid syntax|unexpected EOF",
        ErrorCategory.INPUT,
        Severity.WARNING,
        "Espressione non valida: la sintassi non è corretta.",
        "Controlla parentesi, operatori e nomi di funzioni.",
        "Usa il pulsante 'Anteprima' per verificare l'espressione prima di calcolare.",
    ),
    (
        r"Errore sympify|SympifyError",
        ErrorCategory.INPUT,
        Severity.WARNING,
        "Espressione non interpretabile da SymPy.",
        "Potrebbe contenere un simbolo o una funzione non riconosciuta.",
        "Verifica di usare funzioni standard: sin, cos, exp, log, sqrt, ecc.",
    ),
    (
        r"name '(\w+)' is not defined",
        ErrorCategory.INPUT,
        Severity.WARNING,
        "Funzione o variabile non riconosciuta.",
        "Il nome usato non è tra quelli supportati dal sistema.",
        "Controlla l'elenco delle funzioni disponibili nella sezione 'Info'.",
    ),
    (
        r"not callable",
        ErrorCategory.INPUT,
        Severity.WARNING,
        "Sintassi errata: un simbolo è usato come funzione.",
        "Probabilmente hai scritto `x(...)` invece di `x`.",
        "Rimuovi le parentesi superflue o usa una funzione valida.",
    ),
    (
        r"missing \d+ required positional argument",
        ErrorCategory.INPUT,
        Severity.WARNING,
        "Numero di argomenti errato in una funzione.",
        "Alcune funzioni richiedono un numero specifico di argomenti.",
        "Esempio: beta(a,b) richiede due argomenti, floor(x) ne richiede uno.",
    ),

    # -------------------------------------------------------------------------
    # Errori di risoluzione/computazione
    # -------------------------------------------------------------------------
    (
        r"nessuna equazione|no equations|Nessuna equazione valida",
        ErrorCategory.INPUT,
        Severity.WARNING,
        "Non è stata inserita alcuna equazione valida.",
        "Il parser non ha riconosciuto nessuna equazione.",
        "Verifica la sintassi: `x + y = 5` è corretto, `x + y` da solo non lo è.",
    ),
    (
        r"nessuna variabile|no variables|Nessuna variabile",
        ErrorCategory.INPUT,
        Severity.WARNING,
        "Non è stata specificata alcuna variabile.",
        "Indica le incognite del sistema.",
        "Esempio: per `x + y = 5` scrivi `x, y` nel campo Variabili.",
    ),
    (
        r"cannot unpack|non-sequence|NoneType.*not iterable",
        ErrorCategory.COMPUTATION,
        Severity.ERROR,
        "Il solver non ha prodotto un risultato utilizzabile.",
        "Potrebbe essere un caso non gestito o un input ambiguo.",
        "Prova a semplificare il sistema o ad aggiungere condizioni iniziali.",
    ),
    (
        r"list index out of range|IndexError",
        ErrorCategory.COMPUTATION,
        Severity.ERROR,
        "Errore interno durante l'elaborazione dei risultati.",
        "Il solver ha ricevuto una risposta inaspettata.",
        "Segnala il problema: potrebbe essere un bug. Includi l'input usato.",
    ),
    (
        r"cannot solve|non risolvibile|unsolvable|NotImplementedError",
        ErrorCategory.NOT_SUPPORTED,
        Severity.INFO,
        "Il sistema non è risolvibile con i metodi disponibili.",
        "SymPy non supporta questo caso o servono metodi numerici.",
        "Prova a usare Wolfram Engine, o aggiungi condizioni iniziali per il metodo numerico.",
    ),
    (
        r"division by zero|ZeroDivisionError",
        ErrorCategory.COMPUTATION,
        Severity.WARNING,
        "Divisione per zero rilevata.",
        "L'espressione contiene un denominatore che si annulla.",
        "Escludi il punto di singolarità o modifica l'intervallo di calcolo.",
    ),
    (
        r"maximum recursion|RecursionError",
        ErrorCategory.COMPUTATION,
        Severity.ERROR,
        "Espressione troppo complessa da elaborare.",
        "Il parser ha superato il limite di ricorsione.",
        "Prova a semplificare l'espressione o suddividerla in parti più piccole.",
    ),

    # -------------------------------------------------------------------------
    # Errori di timeout
    # -------------------------------------------------------------------------
    (
        r"[Tt]imeout|timed out",
        ErrorCategory.TIMEOUT,
        Severity.WARNING,
        "Il calcolo ha impiegato troppo tempo.",
        "Il solver non ha completato l'operazione entro il limite.",
        "Prova a ridurre la complessità o ad aumentare il timeout nelle impostazioni.",
    ),
    (
        r"AbortError|aborted",
        ErrorCategory.TIMEOUT,
        Severity.INFO,
        "Operazione annullata.",
        "L'utente ha annullato il calcolo o il tempo è scaduto.",
        "Puoi riprovare quando vuoi.",
    ),

    # -------------------------------------------------------------------------
    # Errori di sistema/backend
    # -------------------------------------------------------------------------
    (
        r"Connection refused|ECONNREFUSED|Failed to fetch|NetworkError",
        ErrorCategory.NETWORK,
        Severity.ERROR,
        "Impossibile contattare il server.",
        "Il backend non risponde o non è raggiungibile.",
        "Verifica che il server Flask sia avviato e riprova.",
    ),
    (
        r"Errore interno del server|Internal Server Error|500",
        ErrorCategory.SYSTEM,
        Severity.CRITICAL,
        "Errore interno del server.",
        "Il backend ha incontrato un problema imprevisto.",
        "Riprova. Se persiste, controlla i log del server.",
    ),
    (
        r"unauthorized|401|Autenticazione richiesta",
        ErrorCategory.SYSTEM,
        Severity.WARNING,
        "Autenticazione richiesta.",
        "Devi effettuare il login per usare questa funzione.",
        "Vai alla pagina di login e accedi con le tue credenziali.",
    ),
    (
        r"wolfram.*non disponibile|Wolfram Engine non",
        ErrorCategory.NOT_SUPPORTED,
        Severity.INFO,
        "Wolfram Engine non è disponibile.",
        "La funzionalità richiesta usa Wolfram Engine che non è configurato.",
        "Usa SymPy (simb/numeric) oppure installa Wolfram Engine.",
    ),
    (
        r"job non trovato|Job not found",
        ErrorCategory.SYSTEM,
        Severity.WARNING,
        "Il job richiesto non esiste o è scaduto.",
        "Il calcolo potrebbe essere stato cancellato o il server riavviato.",
        "Riavvia il calcolo.",
    ),
    (
        r"risposta vuota|empty response|Unexpected end of JSON",
        ErrorCategory.SYSTEM,
        Severity.ERROR,
        "Il server ha restituito una risposta vuota.",
        "Possibile timeout, crash del backend o endpoint non disponibile.",
        "Controlla i log del server e riprova.",
    ),
]


# =============================================================================
# REPORTER
# =============================================================================

class ErrorReport:
    """Rappresenta un errore classificato e user-friendly."""

    def __init__(self, reason: str, hint: str = '', suggestion: str = '',
                 category: str = ErrorCategory.COMPUTATION,
                 severity: str = Severity.ERROR,
                 original: str = '',
                 context: Optional[Dict[str, Any]] = None,
                 traceback_str: str = ''):
        self.reason = reason
        self.hint = hint
        self.suggestion = suggestion
        self.category = category
        self.severity = severity
        self.original = original
        self.context = context or {}
        self.traceback_str = traceback_str

    def to_dict(self) -> Dict[str, Any]:
        """Ritorna un dizionario serializzabile in JSON."""
        return {
            'success': False,
            'error': self.reason,           # compatibilità con il frontend
            'reason': self.reason,
            'hint': self.hint,
            'suggestion': self.suggestion,
            'category': self.category,
            'severity': self.severity,
            'context': self.context,
            # Includi traceback solo se severity è critical
            'traceback': self.traceback_str if self.severity == Severity.CRITICAL else None,
        }

    def __repr__(self):
        return f"<ErrorReport [{self.severity}] {self.reason}>"


class ErrorReporter:
    """Classifica eccezioni e produce ErrorReport user-friendly."""

    @staticmethod
    def classify(exception: Exception,
                 context: Optional[Dict[str, Any]] = None,
                 include_traceback: bool = False) -> ErrorReport:
        """
        Classifica un'eccezione e produce un ErrorReport.

        Parametri
        ---------
        exception : Exception
            L'eccezione da classificare.
        context : dict, opzionale
            Info aggiuntive sull'operazione (action, expression, ecc.).
        include_traceback : bool
            Se True, include il traceback nell'ErrorReport.

        Ritorna
        -------
        ErrorReport
        """
        original_msg = str(exception)
        exc_type = type(exception).__name__

        # Combina tipo + messaggio per il matching
        full_msg = f"{exc_type}: {original_msg}"

        tb_str = ''
        if include_traceback:
            tb_str = ''.join(traceback.format_exception(
                type(exception), exception, exception.__traceback__
            ))

        # Cerca una regola che matcha
        for pattern, category, severity, reason, hint, suggestion in _ERROR_RULES:
            if re.search(pattern, full_msg, re.IGNORECASE):
                return ErrorReport(
                    reason=reason,
                    hint=hint,
                    suggestion=suggestion,
                    category=category,
                    severity=severity,
                    original=full_msg,
                    context=context,
                    traceback_str=tb_str,
                )

        # Se nessuna regola matcha, usa il messaggio originale
        return ErrorReport(
            reason=f"Errore durante l'operazione: {original_msg}",
            hint="Si è verificato un errore non classificato.",
            suggestion="Riprova. Se persiste, contatta l'assistenza con il messaggio completo.",
            category=ErrorCategory.SYSTEM,
            severity=Severity.ERROR,
            original=full_msg,
            context=context,
            traceback_str=tb_str,
        )

    @staticmethod
    def from_message(message: str,
                     context: Optional[Dict[str, Any]] = None) -> ErrorReport:
        """Classifica un messaggio di errore (non un'eccezione)."""
        # Crea un'eccezione fittizia
        fake_exc = Exception(message)
        return ErrorReporter.classify(fake_exc, context)


# =============================================================================
# FUNZIONE DI COMODO
# =============================================================================

def classify_exception(exception: Exception,
                       context: Optional[Dict[str, Any]] = None,
                       include_traceback: bool = False) -> ErrorReport:
    """Funzione di comodo per classificare un'eccezione."""
    return ErrorReporter.classify(exception, context, include_traceback)