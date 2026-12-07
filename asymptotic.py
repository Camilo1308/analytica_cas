# asymptotic.py
import math
from expressions import Constant, Variable, Add, Mul, Div, Pow
from functions import Sin, Cos, Tan, Log, Exp
from substitution import substitute



# ---------------------------------------------------------------------------
# Espansione in serie di Taylor attorno a x0
# ---------------------------------------------------------------------------

# Ordine massimo di default per gli sviluppi
DEFAULT_ORDER = 8


def taylor_expand(expr, var, x0, order=DEFAULT_ORDER):
    """
    Restituisce una lista di coefficienti [c0, c1, ..., cN] tale che
        expr(x) ≈ c0 + c1*(x-x0) + c2*(x-x0)^2 + ... + cN*(x-x0)^N
    vicino a x0.

    Usa le derivate simboliche se disponibili; in caso contrario
    ricorre alla differenziazione numerica (più lenta ma universale).
    """
    coeffs = []
    # derivata corrente (simbolica se possibile)
    current = expr
    factorial = 1.0

    for k in range(order + 1):
        # valutiamo la derivata k-esima in x0
        ck = _eval_derivative_at(current, var, x0)
        if ck is None:
            # se non riusciamo a valutare, interrompiamo
            coeffs.append(0.0)
            break
        coeffs.append(ck / factorial)

        # prepara la derivata successiva
        if k == order:
            break
        try:
            current = current.diff(var)
        except Exception:
            # non possiamo derivare simbolicamente: usa differenziazione numerica
            current = None
            break
        factorial *= (k + 1)

    # se abbiamo interrotto per mancanza di derivata simbolica,
    # completa con differenziazione numerica
    if len(coeffs) <= order and current is None:
        coeffs = _taylor_numeric(expr, var, x0, order)

    # normalizza lunghezza
    while len(coeffs) < order + 1:
        coeffs.append(0.0)
    return coeffs[:order + 1]


def _eval_derivative_at(expr, var, x0):
    """Valuta expr(x0) gestendo errori e complessi. None se fallisce."""
    try:
        val = expr.evaluate({var: x0})
    except Exception:
        return None
    if isinstance(val, complex):
        if abs(val.imag) > 1e-9:
            return None
        val = val.real
    if not isinstance(val, (int, float)) or math.isnan(val):
        return None
    return float(val)


def _taylor_numeric(expr, var, x0, order):
    """
    Taylor numerico via differenze centrali di ordine superiore.
    Meno preciso ma funziona su qualsiasi espressione valutabile.
    """
    h = 1e-3
    coeffs = []
    factorial = 1.0
    for k in range(order + 1):
        # derivata k-esima con differenze centrali (formula di ordine 2)
        dk = _central_diff(expr, var, x0, k, h)
        if dk is None:
            coeffs.append(0.0)
        else:
            coeffs.append(dk / factorial)
        factorial *= (k + 1)
    return coeffs


def _central_diff(expr, var, x0, k, h):
    """Derivata k-esima via differenze centrali con coefficienti binomiali."""
    if k == 0:
        return _eval_derivative_at(expr, var, x0)
    s = 0.0
    for j in range(k + 1):
        sign = (-1) ** (k - j)
        binom = math.comb(k, j)
        xj = x0 + (j - k / 2.0) * h
        v = _eval_derivative_at(expr, var, xj)
        if v is None:
            return None
        s += sign * binom * v
    return s / (h ** k)


# ---------------------------------------------------------------------------
# Estrazione del termine dominante
# ---------------------------------------------------------------------------

def dominant_term(coeffs, side='both'):
    """
    Data la lista [c0, c1, ..., cN] (coefficienti di (x-x0)^k),
    restituisce (k, ck) del primo coefficiente NON nullo,
    cioè il termine dominante per x -> x0.

    Gestisce il caso di cancellazione: se c0 = c1 = ... = 0, restituisce
    l'indice del primo termine non nullo.
    """
    for k, c in enumerate(coeffs):
        if abs(c) > 1e-12:
            return k, c
    return None, None


# ---------------------------------------------------------------------------
# Calcolo del limite via serie
# ---------------------------------------------------------------------------

def limit_via_series(expr, var, x0, order=DEFAULT_ORDER):
    """
    Calcola il limite di expr per var -> x0 usando sviluppi asintotici.
    Restituisce un float, "∞"/"-∞", oppure None se non applicabile.
    """
    if not math.isfinite(x0):
        # per x0 = ∞, sostituisci t = 1/(x - x0) e passa a t -> 0
        return _limit_at_infinity_via_series(expr, var, x0, order)

    # caso frazione: espandi numeratore e denominatore separatamente
    if isinstance(expr, Div):
        return _limit_ratio_via_series(expr, var, x0, order)

    # espressione generica: espandi direttamente
    coeffs = taylor_expand(expr, var, x0, order)
    k, ck = dominant_term(coeffs)
    if k is None:
        return 0.0
    if k == 0:
        return ck
    # termine dominante ck * (x - x0)^k
    if k > 0:
        # (x-x0)^k -> 0 da entrambi i lati se k > 0
        return 0.0
    return None


def _limit_ratio_via_series(expr, var, x0, order):
    """Limite di num/den via espansione separata e rapporto dei dominanti."""
    num, den = expr.left, expr.right

    coeffs_num = taylor_expand(num, var, x0, order)
    coeffs_den = taylor_expand(den, var, x0, order)

    k_num, c_num = dominant_term(coeffs_num)
    k_den, c_den = dominant_term(coeffs_den)

    if k_den is None:
        # denominatore identicamente nullo vicino a x0: non definito
        return None
    if k_num is None:
        # numeratore identicamente nullo
        return 0.0

    # rapporto dei termini dominanti:
    # (c_num * (x-x0)^k_num) / (c_den * (x-x0)^k_den)
    # = (c_num/c_den) * (x-x0)^(k_num - k_den)
    delta = k_num - k_den
    ratio = c_num / c_den

    if delta == 0:
        return ratio
    if delta > 0:
        # (x-x0)^delta -> 0  per x -> x0 (delta > 0 intero)
        return 0.0
    # delta < 0: (x-x0)^delta = 1/(x-x0)^|delta| -> ±∞
    # il segno dipende dal lato e dalla parità
    return _sign_for_pole(ratio, delta)


def _sign_for_pole(ratio, delta):
    """
    delta < 0: il termine ~ ratio / (x-x0)^|delta|.
    Per x -> x0 da destra: segno = sign(ratio).
    Per x -> x0 da sinistra: segno = sign(ratio) * (-1)^|delta|.
    Se |delta| è dispari, i due lati divergono con segno opposto.
    """
    abs_delta = -delta
    if abs_delta % 2 == 0:
        # pari: stesso segno da entrambi i lati
        return "∞" if ratio > 0 else "-∞"
    else:
        # dispari: asintoto verticale con segni opposti
        return "Indefinito (Asintoto verticale)"


def _limit_at_infinity_via_series(expr, var, x0, order):
    """Limite per x -> ±∞ via sostituzione t = 1/x (o 1/|x|)."""
    # Per semplicità, campiona su valori grandi crescenti (metodo robusto)
    # e usa la serie solo se il campione converge.
    sign = 1 if x0 > 0 else -1
    prev = None
    for k in (1e2, 1e3, 1e4, 1e5, 1e6, 1e7):
        v = _eval_derivative_at(expr, var, sign * k)
        if v is None:
            return None
        if prev is not None:
            if abs(v - prev) < 1e-4 * max(1.0, abs(v)):
                return v
        prev = v
    return None

# Soglia oltre la quale consideriamo "t -> 0+"
_T_EPS = 1e-9


def limit_at_infinity(expr, var, x0, order=DEFAULT_ORDER, depth=0):
    """
    Limite per var -> ±∞ tramite sostituzione x = sign/t, t -> 0+.
    Restituisce float | "∞" | "-∞" | "Indefinito (Asintoto verticale)" | None.
    """
    if depth > 2:
        return None  # evita loop (es. composizioni strane)

    sign = 1 if x0 > 0 else -1

    # costruisci t (nuova variabile)
    t = Variable('_t_lim')

    # x = sign / t   →  Div(Constant(sign), t)
    x_sub = Div(Constant(float(sign)), t)

    # sostituisci var -> x_sub nell'espressione
    try:
        expr_t = substitute(expr, {var: x_sub})
    except Exception:
        return None

    # semplifica (se disponibile)
    try:
        from simplifier import deep_simplify
        expr_t = deep_simplify(expr_t)
    except Exception:
        pass

    # ora calcoliamo il limite per t -> 0+
    # riusiamo i livelli esistenti MA solo per il lato destro
    # (t è positivo per definizione della sostituzione)

    # 1. sostituzione diretta (t=0)
    ok, val = _safe_eval_local(expr_t, t, 0.0)
    if ok and math.isfinite(val):
        return val

    # 2. pattern notevoli (riuso)
    try:
        from limits_known import _match_known_limit
        known = _match_known_limit(expr_t, t, 0.0)
        if known is not None:
            return known
    except Exception:
        pass

    # 3. serie asintotiche attorno a t=0
    if isinstance(expr_t, Div):
        result = _limit_ratio_via_series(expr_t, t, 0.0, order)
        if result is not None:
            # attenzione: t -> 0+ (solo lato destro)
            return _restrict_to_right(result, expr_t, t)
    else:
        coeffs = taylor_expand(expr_t, t, 0.0, order)
        k, ck = dominant_term(coeffs)
        if k is not None:
            if k == 0:
                return ck
            if k > 0:
                return 0.0
            # k < 0: polo in t=0
            return _restrict_to_right(_sign_for_pole(ck, k), expr_t, t)

    # 4. L'Hôpital su t -> 0 (solo se forma indeterminata)
    try:
        from limits import _is_indeterminate_form, calculate_limit
        if _is_indeterminate_form(expr_t, t, 0.0):
            return calculate_limit(expr_t, t, 0.0, side='right')
    except Exception:
        pass

    # 5. fallback numerico su t -> 0+
    return _numeric_t_to_zero_plus(expr_t, t)


def _restrict_to_right(result, expr_t, t):
    """
    Se il risultato è "Indefinito (Asintoto verticale)" ma siamo in t -> 0+,
    possiamo determinare il segno campionando un t piccolo positivo.
    """
    if not isinstance(result, str):
        return result
    if "Indefinito" not in result:
        return result
    # campiona t = 1e-6
    ok, v = _safe_eval_local(expr_t, t, 1e-6)
    if ok:
        return "∞" if v > 0 else "-∞"
    return result


def _safe_eval_local(expr, var, value):
    try:
        val = expr.evaluate({var: value})
    except Exception:
        return False, None
    if isinstance(val, complex):
        if abs(val.imag) > 1e-9:
            return False, None
        val = val.real
    if not isinstance(val, (int, float)) or math.isnan(val):
        return False, None
    return True, float(val)


def _numeric_t_to_zero_plus(expr_t, t):
    """Campionamento per t -> 0+."""
    prev = None
    for k in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7):
        ok, v = _safe_eval_local(expr_t, t, k)
        if not ok:
            continue
        if prev is not None:
            if abs(v - prev) < 1e-3 * max(1.0, abs(v)):
                return v
        prev = v
    return prev