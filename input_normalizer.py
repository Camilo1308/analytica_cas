"""
InputNormalizer — Normalizza le stringhe di input dell'utente
per SymPy e per Wolfram Engine.

Obiettivo: una sola fonte di verità per la conversione di sintassi,
evitando duplicazioni tra il solver e il bridge Wolfram.

Convenzioni di input accettate dall'utente:
    x^2 + y^2 = 25       → potenza con ^
    x**2 + y**2 = 25     → potenza con ** (Python)
    2x + 3y = 6          → moltiplicazione implicita
    xy = 12              → prodotto implicito tra variabili
    sin(x) = 1/2         → funzioni trigonometriche
    pi, e                → costanti
    2*x + 3*y = 6        → moltiplicazione esplicita
"""

import re
from typing import List


# =============================================================================
# MAPPE DI FUNZIONI
# =============================================================================

# Nomi utente → nome canonico SymPy
SYMPY_FUNCTION_MAP = {
    'asin': 'asin', 'acos': 'acos', 'atan': 'atan',
    'asec': 'asec', 'acsc': 'acsc', 'acot': 'acot',
    'sinh': 'sinh', 'cosh': 'cosh', 'tanh': 'tanh',
    'sech': 'sech', 'csch': 'csch', 'coth': 'coth',
    'asinh': 'asinh', 'acosh': 'acosh', 'atanh': 'atanh',
    'asech': 'asech', 'acsch': 'acsch', 'acoth': 'acoth',
    'ln': 'log',   # ln(x) → log(x) in SymPy
}

# Nomi utente → nome Wolfram Language
WOLFRAM_FUNCTION_MAP = {
    'sin': 'Sin', 'cos': 'Cos', 'tan': 'Tan',
    'sec': 'Sec', 'csc': 'Csc', 'cot': 'Cot',
    'asin': 'ArcSin', 'acos': 'ArcCos', 'atan': 'ArcTan',
    'asec': 'ArcSec', 'acsc': 'ArcCsc', 'acot': 'ArcCot',
    'sinh': 'Sinh', 'cosh': 'Cosh', 'tanh': 'Tanh',
    'sech': 'Sech', 'csch': 'Csch', 'coth': 'Coth',
    'asinh': 'ArcSinh', 'acosh': 'ArcCosh', 'atanh': 'ArcTanh',
    'asech': 'ArcSech', 'acsch': 'ArcCsch', 'acoth': 'ArcCoth',
    'exp': 'Exp', 'log': 'Log', 'ln': 'Log',
    'sqrt': 'Sqrt', 'cbrt': 'CubeRoot', 'abs': 'Abs',
}


# =============================================================================
# NORMALIZZATORE
# =============================================================================

class InputNormalizer:
    """Normalizza stringhe di equazioni/espressioni per SymPy e Wolfram."""

    # -------------------------------------------------------------------------
    # SYMPY
    # -------------------------------------------------------------------------

    @staticmethod
    def to_sympy(expr_str: str) -> str:
        """
        Normalizza una stringa per SymPy.

        Trasformazioni:
            - ^           → **
            - 2x          → 2*x       (implicita numero-lettera)
            - xy          → x*y       (implicita lettera-lettera)
            - 2(x+1)      → 2*(x+1)   (implicita numero-parentesi)
            - (x+1)(x-1)  → (x+1)*(x-1)
            - pi          → pi        (già ok per SymPy)
            - e           → E         (costante di Eulero)
            - ln(x)       → log(x)    (SymPy usa log, non ln)
        """
        s = expr_str.strip()

        # 1) ^ → ** (SymPy accetta entrambi, ma ** è idiomatico)
        s = re.sub(r'\^', '**', s)

        # 2) Funzioni speciali: ln → log (SymPy non conosce 'ln')
        s = re.sub(r'\bln\s*\(', 'log(', s)

        # 3) Moltiplicazione implicita: numero-lettera (2x → 2*x)
        #    Attenzione: non toccare 'e' in 'exp', 'pi' in 'pigreco', ecc.
        s = re.sub(r'(\d)([a-zA-Z])', r'\1*\2', s)

        # 4) Moltiplicazione implicita: lettera-lettera (xy → x*y)
        #    Solo tra singole lettere maiuscole/minuscole, evitando nomi funzione.
        #    Approccio: sostituisci sequenze di lettere singole che non sono funzioni.
        s = InputNormalizer._insert_implicit_multiplication(s)

        # 5) Moltiplicazione implicita: numero-parentesi 2(x+1) → 2*(x+1)
        s = re.sub(r'(\d)\s*\(', r'\1*(', s)

        # 6) Moltiplicazione implicita: lettera-parentesi x(x+1) → x*(x+1)
        s = re.sub(r'([a-zA-Z])\s*\(', r'\1*(', s)

        # 7) Chiusura parentesi seguita da apertura: (x+1)(x-1) → (x+1)*(x-1)
        s = re.sub(r'\)\s*\(', ')*(', s)

        # 8) Costante di Eulero 'e' isolata → 'E'
        #    Solo se non è preceduta/seguita da lettere (evita exp, ecc.)
        s = re.sub(r'(?<![a-zA-Z_])e(?![a-zA-Z_])', 'E', s)

        return s

    @staticmethod
    def _insert_implicit_multiplication(s: str) -> str:
        """
        Inserisce '*' tra lettere singole consecutive (xy → x*y),
        ma NON dentro nomi di funzioni (sin, cos, exp, ...).

        Strategia: cerca il pattern "lettera lettera" dove la seconda
        lettera è seguita da un carattere non-alfanumerico o dalla fine,
        e non fa parte di un nome di funzione noto.
        """
        # Lista di nomi di funzioni noti (per non toccarli)
        function_names = set(SYMPY_FUNCTION_MAP.keys()) | {
            'sin', 'cos', 'tan', 'log', 'exp', 'sqrt', 'abs',
        }

        # Trova tutte le sequenze di lettere consecutive
        def replace_match(m):
            token = m.group(0)
            # Se è un nome di funzione noto, lascialo stare
            if token in function_names:
                return token
            # Se è una sequenza di lettere singole (es. "xy", "abc"),
            # inserisci '*' tra di esse
            if len(token) > 1 and token.isalpha():
                # Solo se ogni carattere è una lettera singola (non una parola)
                # e non è un nome di funzione
                if token.lower() not in function_names:
                    return '*'.join(token)
            return token

        # Pattern: sequenze di lettere (almeno 2)
        # (?<![a-zA-Z_]) garantisce che non iniziamo a metà di una parola
        return re.sub(r'[a-zA-Z]{2,}', replace_match, s)

    # -------------------------------------------------------------------------
    # WOLFRAM
    # -------------------------------------------------------------------------

    @staticmethod
    def to_wolfram(expr_str: str) -> str:
        """
        Normalizza una stringa per Wolfram Language.

        Trasformazioni:
            - **          → ^
            - =           → ==            (uguaglianza, non assegnazione)
            - sin(x)      → Sin[x]
            - ln(x)       → Log[x]
            - pi          → Pi
            - e           → E
            - sqrt(x)     → Sqrt[x]
        """
        s = expr_str.strip()

        # 1) ** → ^
        s = re.sub(r'\*\*', '^', s)

        # 2) = → == (uguaglianza), ma non toccare ==, <=, >=, !=
        s = re.sub(r'(?<![<>=!])=(?!=)', '==', s)

        # 3) ln → log (SymPy usa log, Wolfram usa Log)
        s = re.sub(r'\bln\s*\(', 'log(', s)

        # 4) Funzioni utente → funzioni Wolfram
        #    Usa un approccio a stack per gestire parentesi annidate.
        s = InputNormalizer._convert_functions_to_wolfram(s)

        # 5) pi → Pi
        s = re.sub(r'\bpi\b', 'Pi', s)

        # 6) e isolata → E (numero di Eulero)
        s = re.sub(r'(?<![a-zA-Z_])e(?![a-zA-Z_])', 'E', s)

        return s

    @staticmethod
    def _convert_functions_to_wolfram(s: str) -> str:
        """
        Converte chiamate di funzione da sintassi Python `f(x)`
        a sintassi Wolfram `F[x]`, gestendo parentesi annidate.

        Esempio: sin(cos(x)) → Sin[Cos[x]]
        """
        # Sostituisce 'nomefunzione(' con 'NomeFunzione['
        # e la ')' corrispondente con ']'
        # Uso un parser a stack per il bilanciamento delle parentesi.

        result = []
        i = 0
        n = len(s)

        while i < n:
            # Prova a riconoscere un nome di funzione
            matched = False
            for py_name, wl_name in sorted(
                WOLFRAM_FUNCTION_MAP.items(),
                key=lambda kv: len(kv[0]),
                reverse=True
            ):
                # Cerca `py_name(` a partire da i, con word boundary
                if s[i:i+len(py_name)] == py_name:
                    after = i + len(py_name)
                    # Salta eventuali spazi
                    j = after
                    while j < n and s[j] == ' ':
                        j += 1
                    if j < n and s[j] == '(':
                        # Trova la parentesi di chiusura bilanciata
                        depth = 1
                        k = j + 1
                        while k < n and depth > 0:
                            if s[k] == '(':
                                depth += 1
                            elif s[k] == ')':
                                depth -= 1
                            k += 1
                        if depth == 0:
                            # Estrai il contenuto e convertilo ricorsivamente
                            inner = s[j+1:k-1]
                            inner_converted = InputNormalizer._convert_functions_to_wolfram(inner)
                            result.append(f"{wl_name}[{inner_converted}]")
                            i = k
                            matched = True
                            break
            if not matched:
                result.append(s[i])
                i += 1

        return ''.join(result)


# =============================================================================
# UTILITÀ PER LE EQUAZIONI
# =============================================================================

def split_equation(eq_str: str) -> tuple:
    """
    Divide una stringa di equazione in (lato_sinistro, lato_destro).
    Se non c'è '=', restituisce (eq_str, '0').

    Esempi:
        "x + y = 5"     → ("x + y", "5")
        "x^2 + y^2"     → ("x^2 + y^2", "0")
    """
    s = eq_str.strip()
    # Cerca '=' non preceduto/seguito da <, >, !
    match = re.search(r'(?<![<>=!])=(?!=)', s)
    if match:
        left = s[:match.start()].strip()
        right = s[match.end():].strip()
        return (left, right if right else '0')
    return (s, '0')


def parse_variables(vars_str: str) -> List[str]:
    """
    Parsa la stringa delle variabili separata da virgole e/o spazi.
    Restituisce una lista di nomi di variabile (ordinati, senza duplicati).

    Esempi:
        "x, y"         → ["x", "y"]
        "x y z"        → ["x", "y", "z"]
        "x, y, z, x"   → ["x", "y", "z"]
    """
    # Se è già una lista, ritorna così com'è
    if isinstance(vars_str, list):
        parts = vars_str
    else:
        parts = re.split(r'[,\s]+', str(vars_str).strip())

    seen = []
    for p in parts:
        p_clean = p.strip()
        if p_clean and p_clean not in seen:
            seen.append(p_clean)
    return seen