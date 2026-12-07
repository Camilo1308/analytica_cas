# limits.py
"""
Motore di calcolo dei limiti per il CAS.

Livelli (in ordine di tentativo):
  1. Sostituzione diretta (con guardia anti-asintoto)
  2. Limiti notevoli (pattern matching — modulo opzionale `limits_known`)
  3. Sviluppi asintotici (serie di Taylor — modulo opzionale `asymptotic`)
  4. De L'Hôpital (solo per forme 0/0 o ∞/∞)
  5. Fallback laterale numerico (analisi di crescita monotona)

Gestisce x0 finito e x0 = ±∞.
"""

import math
from expressions import Constant, Div, Add, Mul, Pow, Variable
from simplifier import deep_simplify


# ---------------------------------------------------------------------------
# Import opzionali delle funzioni elementari (non fallisce se mancano)
# ---------------------------------------------------------------------------



# ---------------------------------------------------------------------------
# Costanti di configurazione
# ---------------------------------------------------------------------------

MAX_LHOPITAL   = 5          # numero massimo di applicazioni consecutive
EPS_NUMERIC    = 1e-6       # epsilon iniziale per il campionamento
TOL_MATCH      = 1e-4       # tolleranza per considerare uguali due valori
BIG            = 1e6        # soglia oltre la quale un valore è "sospetto"
DIRECT_MAX     = 1e6        # valore massimo accettato dalla sostituzione diretta
INF_SAMPLES    = (1e3, 1e4, 1e5, 1e6, 1e7, 1e8)


# =============================================================================
# Valutazione sicura
# =============================================================================
def _safe_eval(expr, var, value):
    """
    Valuta `expr` con `var = value`, provando prima con il nome (stringa)
    e poi con l'oggetto. Cattura OverflowError → inf.
    Restituisce (ok, float).
    """
    candidates = []

    name = getattr(var, 'name', None)
    if name is not None:
        candidates.append({name: value})

    try:
        hash(var)
        candidates.append({var: value})
    except TypeError:
        pass

    for mapping in candidates:
        try:
            val = expr.evaluate(mapping)
        except OverflowError:
            # overflow numerico: trattalo come divergenza a +inf.
            # Se il segno è sbagliato (raro), il campione successivo più piccolo
            # darà il valore corretto e non arriveremo qui.
            return True, float('inf')
        except Exception:
            continue
        if isinstance(val, complex):
            if abs(val.imag) > 1e-9:
                continue
            val = val.real
        if not isinstance(val, (int, float)):
            continue
        if math.isnan(val):
            continue
        return True, float(val)
    return False, None

# =============================================================================
# Formattazione risultato
# =============================================================================

def _format_result(value):
    """Formatta un risultato numerico o stringa in modo leggibile."""
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if math.isinf(value):
        return "∞" if value > 0 else "-∞"
    # numeri enormi o infinitesimi: notazione scientifica grezza
    if abs(value) >= 1e10 or (value != 0 and abs(value) < 1e-6):
        return value
    rounded = round(value, 5)
    # se coincide con un intero, restituisci intero
    if rounded == int(rounded):
        return int(rounded)
    return rounded


# =============================================================================
# Verifica forme indeterminate
# =============================================================================

def _is_zero(v):
    return isinstance(v, (int, float)) and abs(v) < 1e-12


def _is_inf(v):
    return isinstance(v, (int, float)) and (math.isinf(v) or abs(v) > BIG)


def _is_indeterminate_form(expr, var, x0):
    """True se expr è una frazione in forma 0/0 oppure ∞/∞ in x0."""
    if not isinstance(expr, Div):
        return False
    ok_n, num = _safe_eval(expr.left, var, x0)
    ok_d, den = _safe_eval(expr.right, var, x0)
    if not (ok_n and ok_d):
        return False
    if _is_zero(num) and _is_zero(den):
        return True
    if _is_inf(num) and _is_inf(den):
        return True
    return False


# =============================================================================
# Fallback numerico per x0 = ±∞
# =============================================================================

def _numeric_infinity_fallback(expr, var, x0):
    """Campionamento su valori grandi crescenti per x → ±∞."""
    sign = 1 if x0 > 0 else -1
    samples = []
    for k in INF_SAMPLES:
        ok, v = _safe_eval(expr, var, sign * k)
        if not ok:
            continue
        if math.isinf(v):
            return "∞" if v > 0 else "-∞"
        samples.append(v)

    if not samples:
        return "Errore nel calcolo"
    if len(samples) == 1:
        return _format_result(samples[0])

    last = samples[-3:] if len(samples) >= 3 else samples
    absvals = [abs(v) for v in last]
    signs = [1 if v > 0 else -1 for v in last]

    # 1. divergenza monotona
    growing = all(absvals[i] < absvals[i+1] for i in range(len(absvals)-1))
    if growing and absvals[-1] > BIG:
        if all(s == signs[0] for s in signs):
            return "∞" if signs[0] > 0 else "-∞"
        return "Non esistente"

    # 2. decrescita monotona verso 0
    decreasing = all(absvals[i] > absvals[i+1] for i in range(len(absvals)-1))
    if decreasing and absvals[-1] < 1e-4:
        return 0

    # 3. convergenza (tolleranza relativa)
    v1, v2 = samples[-2], samples[-1]
    if abs(v1 - v2) < 1e-4 * max(abs(v1), abs(v2), 1e-10):
        return _format_result(v2)

    # 4. caso intermedio
    return _format_result(samples[-1])


# =============================================================================
# Fallback laterale numerico (per x0 finito)
# =============================================================================

def _numeric_lateral(expr, var, x0, epsilon, side):
    """
    Campiona la funzione avvicinandosi a x0 da sinistra e destra.
    Riconosce divergenza se |val| cresce monotonicamente con epsilon → 0.
    """
    def sample(direction):
        vals = []
        for k in range(1, 8):                       # eps = 1e-6, ..., 1e-12
            eps = epsilon * (10 ** (-(k - 1)))
            x = x0 + direction * eps
            ok, v = _safe_eval(expr, var, x)
            if ok:
                vals.append((eps, v))
        return vals

    left_vals  = sample(-1)
    right_vals = sample(+1)

    def analyze(vals):
        """
        Restituisce (tipo, valore) dove tipo ∈ {'finite','inf','osc','err'}.
        """
        if not vals:
            return 'err', None
        last = vals[-3:] if len(vals) >= 3 else vals

        if len(last) >= 2:
            signs    = [1 if v > 0 else -1 for _, v in last]
            absvals  = [abs(v) for _, v in last]
            growing  = all(absvals[i] < absvals[i + 1]
                           for i in range(len(absvals) - 1))

            # divergenza monotona
            if growing and absvals[-1] > BIG:
                if all(s == signs[0] for s in signs):
                    return 'inf', signs[0]
                return 'osc', None

            # convergenza
            v1, v2 = last[-2][1], last[-1][1]
            if abs(v1 - v2) < TOL_MATCH * max(1.0, abs(v1), abs(v2)):
                return 'finite', v2

        if len(last) == 1:
            return 'finite', last[0][1]
        return 'err', None

    ltype, lval = analyze(left_vals)
    rtype, rval = analyze(right_vals)

    # --- limite unilaterale richiesto ---
    if side == 'left':
        if ltype == 'inf':
            return "∞" if lval > 0 else "-∞"
        if ltype == 'finite':
            return _format_result(lval)
        return "Errore nel calcolo"

    if side == 'right':
        if rtype == 'inf':
            return "∞" if rval > 0 else "-∞"
        if rtype == 'finite':
            return _format_result(rval)
        return "Errore nel calcolo"

    # --- limite bilaterale ---
    if ltype == 'inf' and rtype == 'inf':
        if lval == rval:
            return "∞" if lval > 0 else "-∞"
        return "Indefinito (Asintoto verticale)"

    if ltype == 'finite' and rtype == 'finite':
        if abs(lval - rval) < TOL_MATCH * max(1.0, abs(lval), abs(rval)):
            return _format_result((lval + rval) / 2)
        return "Non esistente"

    if ltype == 'inf' or rtype == 'inf':
        return "Indefinito (Asintoto verticale)"

    if ltype == 'osc' or rtype == 'osc':
        return "Non esistente"

    return "Errore nel calcolo"


# =============================================================================
# Motore principale
# =============================================================================

def calculate_limit(expr, var, x0, epsilon=EPS_NUMERIC,
                    side='both', _lhopital_depth=0):
    """
    Calcola il limite di `expr` per var → x0.

    Parametri
    ---------
    expr : espressione del CAS
    var  : Variable rispetto a cui calcolare il limite
    x0   : punto (numero, math.inf, -math.inf, oppure stringa "inf"/"-inf")
    side : 'both' | 'left' | 'right'
    """
    # --- 0. normalizza x0 ---
    if isinstance(x0, str):
        s = x0.lower().strip()
        if s in ("inf", "+inf", "oo", "infinity", "+infinity"):
            x0 = math.inf
        elif s in ("-inf", "-oo", "-infinity"):
            x0 = -math.inf
        else:
            try:
                x0 = float(x0)
            except ValueError:
                return "Errore nel calcolo"

    # --- caso x0 = ±∞ ---
    if math.isinf(x0):
       # Per ora usiamo solo il fallback numerico robusto.
       # La sostituzione asintotica (limit_at_infinity) verrà riattivata
       # dopo aver corretto i bug in asymptotic.py.
       return _numeric_infinity_fallback(expr, var, x0)

    # --- 1. sostituzione diretta (con guardia anti-asintoto) ---
    ok, val = _safe_eval(expr, var, x0)
    if ok and math.isfinite(val) and abs(val) <= DIRECT_MAX:
        return _format_result(val)

    # --- 2. limiti notevoli ---
    try:
       from limits_known import _match_known_limit
       known = _match_known_limit(expr, var, x0)
       if known is not None:
          if not isinstance(known, str):
             return _format_result(float(known))
          elif side == 'both':
             return known
         # se side != 'both' e known è stringa: ignora, prosegui
    except Exception:
       pass

    # --- 3. serie ---
    try:
      from asymptotic import limit_via_series
      series_res = limit_via_series(expr, var, x0)
      if series_res is not None:
         if not isinstance(series_res, str):
             return _format_result(float(series_res))
         elif side == 'both':
             return series_res
         # se side != 'both' e series_res è stringa: ignora, prosegui
    except Exception:
      pass

    # --- 4. De L'Hôpital ---
    if (_lhopital_depth < MAX_LHOPITAL
            and _is_indeterminate_form(expr, var, x0)):
        try:
            num_diff = deep_simplify(expr.left.diff(var))
            den_diff = deep_simplify(expr.right.diff(var))
            new_expr = deep_simplify(Div(num_diff, den_diff))
            return calculate_limit(new_expr, var, x0, epsilon, side,
                                   _lhopital_depth + 1)
        except Exception:
            pass

    # --- 5. fallback laterale numerico ---
    return _numeric_lateral(expr, var, x0, epsilon, side)