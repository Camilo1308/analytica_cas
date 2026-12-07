# limits_known.py
import math
import sys

# --- import delle classi base (sempre in expressions.py) --------------------
from expressions import Constant, Variable, Add, Mul, Div, Pow
try:
    from expressions import Sub, Neg
except ImportError:
    Sub = None
    Neg = None

# --- import delle funzioni elementari (in functions.py) --------------------
try:
    import functions as _funcs
except ImportError:
    _funcs = None

# Alias opzionali per comodità (possono essere None)
def _get_func(name):
    """Restituisce la classe `name` da functions.py, o None."""
    if _funcs is None:
        return None
    return getattr(_funcs, name, None)

Sin  = _get_func('Sin')
Cos  = _get_func('Cos')
Tan  = _get_func('Tan')
Log  = _get_func('Log')
Exp  = _get_func('Exp')
Sqrt = _get_func('Sqrt')


# ---------------------------------------------------------------------------
# Helper: accesso generico alle funzioni (supporta expressions + functions)
# ---------------------------------------------------------------------------

def _get_call(expr, fname):
    """
    Se expr è una chiamata a funzione `fname`, restituisce l'argomento.
    Cerca la classe in functions.py, poi in expressions.py, poi tenta
    il riconoscimento per attributo `name`.
    """
    # 1. prova con la classe da functions.py
    cls = _get_func(fname.capitalize())
    if cls is not None and isinstance(expr, cls):
        for attr in ('arg', 'argument', 'x', 'expr'):
            if hasattr(expr, attr):
                return getattr(expr, attr)

    # 2. prova con la classe da expressions.py (retrocompatibilità)
    try:
        import expressions
        cls2 = getattr(expressions, fname.capitalize(), None)
        if cls2 is not None and isinstance(expr, cls2):
            for attr in ('arg', 'argument', 'x', 'expr'):
                if hasattr(expr, attr):
                    return getattr(expr, attr)
    except ImportError:
        pass

    # 3. fallback: nodo Call/Function generico con attributo `name`
    if hasattr(expr, 'name') and getattr(expr, 'name', None) == fname:
        for attr in ('arg', 'argument', 'args'):
            if hasattr(expr, attr):
                a = getattr(expr, attr)
                if isinstance(a, (list, tuple)) and a:
                    return a[0]
                return a

    return None


def _make_func(fname, arg):
    """Costruisce fname(arg) usando la classe da functions.py."""
    cls = _get_func(fname.capitalize())
    if cls is None:
        return None
    try:
        return cls(arg)
    except TypeError:
        # alcuni costruttori accettano (name, arg)
        try:
            return cls(fname, arg)
        except TypeError:
            return None
def _make_sin(arg):  return _make_func('sin', arg)
def _make_cos(arg):  return _make_func('cos', arg)
def _make_tan(arg):  return _make_func('tan', arg)
def _make_log(arg):  return _make_func('log', arg)
def _make_exp(arg):  return _make_func('exp', arg)
def _eq(a, b, var, x0):
    """
    Confronta due sotto-espressioni in modo strutturale.
    Se non sono identiche, prova a valutarle in un punto generico
    (lontano da x0) per vedere se coincidono numericamente.
    """
    if a is b:
        return True
    # confronto strutturale tramite repr (se le classi non hanno __eq__)
    try:
        if repr(a) == repr(b):
            return True
    except Exception:
        pass

    # confronto numerico in punti di test (evita x0 per non avere 0/0)
    test_points = []
    if math.isfinite(x0):
        for d in (1.7, -2.3, 3.1, -0.7):
            p = x0 + d
            if math.isfinite(p):
                test_points.append(p)
    test_points += [1.3, -1.9, 2.7, 0.4]

    for p in test_points:
        try:
            va = a.evaluate({var: p})
            vb = b.evaluate({var: p})
        except Exception:
            return False
        if isinstance(va, complex):
            if abs(va.imag) > 1e-9:
                return False
            va = va.real
        if isinstance(vb, complex):
            if abs(vb.imag) > 1e-9:
                return False
            vb = vb.real
        if not (isinstance(va, (int, float)) and isinstance(vb, (int, float))):
            return False
        if not (math.isfinite(va) and math.isfinite(vb)):
            continue
        if abs(va - vb) > 1e-6 * max(1, abs(va), abs(vb)):
            return False
    return True


def _is_const(expr, value, var, x0, tol=1e-12):
    """Verifica che `expr` sia la costante `value` (o equivalente)."""
    return _eq(expr, Constant(value), var, x0)


def _is_var_shift(expr, var, x0):
    """Verifica se expr è della forma (var - x0) [→ +1] o (x0 - var) [→ -1]."""
    # caso base: expr == var, con x0 == 0
    if _eq(expr, var, var, x0) and abs(x0) < 1e-12:
        return +1

    # caso Sub(var, Constant(x0)) se esiste la classe Sub
    if Sub is not None and isinstance(expr, Sub):
        if _eq(expr.left, var, var, x0) and _is_const(expr.right, x0, var, x0):
            return +1
        if _eq(expr.right, var, var, x0) and _is_const(expr.left, x0, var, x0):
            return -1

    # caso Add(var, Constant(-x0))
    if isinstance(expr, Add):
        a, b = expr.left, expr.right
        if _eq(a, var, var, x0) and _is_const(b, -x0, var, x0):
            return +1
        if _eq(b, var, var, x0) and _is_const(a, -x0, var, x0):
            return +1
        if _eq(a, Constant(x0), var, x0):
            neg_b = _neg_of(b)
            if neg_b is not None and _eq(neg_b, var, var, x0):
                return -1
        if _eq(b, Constant(x0), var, x0):
            neg_a = _neg_of(a)
            if neg_a is not None and _eq(neg_a, var, var, x0):
                return -1

    return 0

def _neg_of(expr):
    """Restituisce -expr se riconoscibile, altrimenti None."""
    # Mul(Constant(-1), expr)
    if isinstance(expr, Mul):
        if _is_const(expr.left, -1, Variable('_dummy'), 0):
            return expr.right
        if _is_const(expr.right, -1, Variable('_dummy'), 0):
            return expr.left
    # se hai una classe Neg:
    # if isinstance(expr, Neg): return expr.arg
    return None


def _is_pow_of_var(expr, var, x0, exponent):
    """Verifica se expr == (var - x0)**exponent  (o x0 - var)**exponent."""
    if isinstance(expr, Pow):
        base, exp = expr.base, expr.exponent
        if _is_const(exp, exponent, var, x0):
            s = _is_var_shift(base, var, x0)
            if s == 1:
                return True
            if s == -1 and exponent % 2 == 0:
                return True  # (x0-x)**2n == (x-x0)**2n
    return False


# ---------------------------------------------------------------------------
# Tabella dei limiti notevoli
# ---------------------------------------------------------------------------

def _match_known_limit(expr, var, x0):
    """
    Cerca un limite notevole che corrisponda a `expr` per var -> x0.
    Restituisce un valore numerico, "∞"/"-∞", oppure None se nessun match.
    """
    if not math.isfinite(x0):
        return _match_known_at_infinity(expr, var, x0)

    # --- 1. sin(u)/u -> 1   e   u/sin(u) -> 1 ---
    m = _match_sin_over_u(expr, var, x0)
    if m is not None:
        return m

    # --- 2. tan(u)/u -> 1 ---
    m = _match_tan_over_u(expr, var, x0)
    if m is not None:
        return m

    # --- 3. (1 - cos u)/u**2 -> 1/2 ---
    m = _match_one_minus_cos_over_u2(expr, var, x0)
    if m is not None:
        return m

    # --- 4. log(1+u)/u -> 1 ---
    m = _match_log1p_over_u(expr, var, x0)
    if m is not None:
        return m

    # --- 5. (e**u - 1)/u -> 1 ---
    m = _match_expm1_over_u(expr, var, x0)
    if m is not None:
        return m

    # --- 6. (a**u - 1)/u -> ln(a) ---
    m = _match_axm1_over_u(expr, var, x0)
    if m is not None:
        return m

    # --- 7. ((1+u)**(1/u)) -> e ---
    m = _match_pow_1p_u_over_u(expr, var, x0)
    if m is not None:
        return m

    # --- 8. arcsin(u)/u -> 1,  arctan(u)/u -> 1 ---
    m = _match_arc_over_u(expr, var, x0)
    if m is not None:
        return m

    return None


# --- implementazioni dei singoli matcher -----------------------------------
# NOTA: adatta i nomi delle classi (Sin, Cos, Tan, Log, Exp, ...)
# al tuo modulo `expressions`. Se non usi classi dedicate, adatta gli import.

def _get_call(expr, fname):
    """Se expr è una chiamata a funzione `fname`, restituisce l'argomento.
    Supporta sia classi dedicate (Sin, Cos...) sia un nodo Call generico."""
    # forma 1: classe dedicata
    cls = globals().get(fname.capitalize())
    if cls is not None and isinstance(expr, cls):
        for attr in ('arg', 'argument', 'x', 'expr'):
            if hasattr(expr, attr):
                return getattr(expr, attr)
    # forma 2: nodo Call generico (es. Function(name, arg))
    if hasattr(expr, 'name') and getattr(expr, 'name', None) == fname:
        for attr in ('arg', 'argument', 'args'):
            if hasattr(expr, attr):
                a = getattr(expr, attr)
                if isinstance(a, (list, tuple)) and a:
                    return a[0]
                return a
    return None



def _match_sin_over_u(expr, var, x0):
    """sin(u)/u -> 1 ; u/sin(u) -> 1 ; u = var - x0."""
    if not isinstance(expr, Div):
        return None
    num, den = expr.left, expr.right
    # sin(u)/u
    u_num = _get_call(num, 'sin')
    if u_num is not None and _is_var_shift(u_num, var, x0) == 1 \
            and _is_var_shift(den, var, x0) == 1:
        return 1
    # u/sin(u)
    u_den = _get_call(den, 'sin')
    if u_den is not None and _is_var_shift(u_den, var, x0) == 1 \
            and _is_var_shift(num, var, x0) == 1:
        return 1
    return None


def _match_tan_over_u(expr, var, x0):
    if not isinstance(expr, Div):
        return None
    num, den = expr.left, expr.right
    u = _get_call(num, 'tan')
    if u is not None and _is_var_shift(u, var, x0) == 1 \
            and _is_var_shift(den, var, x0) == 1:
        return 1
    u = _get_call(den, 'tan')
    if u is not None and _is_var_shift(u, var, x0) == 1 \
            and _is_var_shift(num, var, x0) == 1:
        return 1
    return None


def _match_one_minus_cos_over_u2(expr, var, x0):
    """(1 - cos u)/u**2 -> 1/2."""
    if not isinstance(expr, Div):
        return None
    num, den = expr.left, expr.right
    # 1 - cos(u) come Add(Constant(1), Mul(Constant(-1), Cos(u)))
    cos_u = _get_call(num, 'cos')
    if cos_u is None and isinstance(num, Add):
        # prova Add(1, -cos) o Add(-cos, 1)
        for a, b in ((num.left, num.right), (num.right, num.left)):
            if _is_const(a, 1, var, x0):
                negb = _neg_of(b)
                if negb is not None:
                    cos_u = _get_call(negb, 'cos')
                    if cos_u is not None:
                        break
        # caso Sub(1, cos(u)) se esiste
        if cos_u is None and hasattr(num, 'left') and hasattr(num, 'right'):
            if _is_const(num.left, 1, var, x0):
                cos_u = _get_call(num.right, 'cos')
    if cos_u is None:
        return None
    if _is_var_shift(cos_u, var, x0) != 1:
        return None
    if _is_pow_of_var(den, var, x0, 2):
        return 0.5
    return None


def _match_log1p_over_u(expr, var, x0):
    """log(1+u)/u -> 1."""
    if not isinstance(expr, Div):
        return None
    num, den = expr.left, expr.right
    log_arg = _get_call(num, 'log')
    if log_arg is None:
        return None
    # 1 + u  =  Add(Constant(1), u)
    if isinstance(log_arg, Add):
        for a, b in ((log_arg.left, log_arg.right), (log_arg.right, log_arg.left)):
            if _is_const(a, 1, var, x0) and _is_var_shift(b, var, x0) == 1:
                if _is_var_shift(den, var, x0) == 1:
                    return 1
    return None


def _match_expm1_over_u(expr, var, x0):
    """(e**u - 1)/u -> 1, dove e**u = Exp(u) oppure Pow(E, u)."""
    if not isinstance(expr, Div):
        return None
    num, den = expr.left, expr.right

    def _exp_arg(node):
        a = _get_call(node, 'exp')
        if a is not None:
            return a
        # Pow(E, u)
        if isinstance(node, Pow):
            base, exp = node.base, node.exponent
            # base == e ?
            if _is_const(base, math.e, var, x0, tol=1e-9) or \
               (hasattr(base, 'name') and getattr(base, 'name', '') in ('e', 'E')):
                return exp
        return None

    # forma Add(Exp(u), Constant(-1))  oppure Sub(Exp(u), 1)
    exp_arg = None
    if isinstance(num, Add):
        for a, b in ((num.left, num.right), (num.right, num.left)):
            if _is_const(b, -1, var, x0):
                exp_arg = _exp_arg(a)
                if exp_arg is not None:
                    break
    if exp_arg is None and hasattr(num, 'left') and hasattr(num, 'right'):
        if _is_const(num.right, 1, var, x0):
            exp_arg = _exp_arg(num.left)

    if exp_arg is None or _is_var_shift(exp_arg, var, x0) != 1:
        return None
    if _is_var_shift(den, var, x0) == 1:
        return 1
    return None


def _match_axm1_over_u(expr, var, x0):
    """(a**u - 1)/u -> ln(a), per a costante > 0."""
    if not isinstance(expr, Div):
        return None
    num, den = expr.left, expr.right
    if not isinstance(num, Add):
        return None
    # cerca Add(Pow(a, u), Constant(-1))
    for a_node, b_node in ((num.left, num.right), (num.right, num.left)):
        if not _is_const(b_node, -1, var, x0):
            continue
        if not isinstance(a_node, Pow):
            continue
        base, exp = a_node.base, a_node.exponent
        if _is_var_shift(exp, var, x0) != 1:
            continue
        try:
            a_val = base.evaluate({var: x0 + 1.7})
        except Exception:
            continue
        if isinstance(a_val, complex):
            a_val = a_val.real
        if not (isinstance(a_val, (int, float)) and a_val > 0
                and abs(a_val - 1) > 1e-9):
            continue
        if _is_var_shift(den, var, x0) == 1:
            return math.log(a_val)
    return None


def _match_pow_1p_u_over_u(expr, var, x0):
    """(1+u)**(1/u) -> e."""
    if not isinstance(expr, Pow):
        return None
    base, exp = expr.base, expr.exponent
    # base = 1 + u
    u = None
    if isinstance(base, Add):
        for a, b in ((base.left, base.right), (base.right, base.left)):
            if _is_const(a, 1, var, x0) and _is_var_shift(b, var, x0) == 1:
                u = b
                break
    if u is None:
        return None
    # exp = 1/u  →  Div(Constant(1), u)
    if isinstance(exp, Div) and _is_const(exp.left, 1, var, x0) \
            and _eq(exp.right, u, var, x0):
        return math.e
    return None


def _match_arc_over_u(expr, var, x0):
    """arcsin(u)/u -> 1 ; arctan(u)/u -> 1."""
    if not isinstance(expr, Div):
        return None
    num, den = expr.left, expr.right
    for fname in ('arcsin', 'asin', 'arctan', 'atan'):
        u = _get_call(num, fname)
        if u is not None and _is_var_shift(u, var, x0) == 1 \
                and _is_var_shift(den, var, x0) == 1:
            return 1
    return None


# ---------------------------------------------------------------------------
# Limiti all'infinito notevoli
# ---------------------------------------------------------------------------

def _match_known_at_infinity(expr, var, x0):
    """Limiti notevoli per x -> ±∞."""
    sign = 1 if x0 > 0 else -1

    # --- (1 + a/x)**x -> e**a ---
    if isinstance(expr, Pow):
        base, exp = expr.base, expr.exponent
        # exp == var
        if _eq(exp, var, var, x0):
            # base = 1 + a/x
            if isinstance(base, Add):
                for c, frac in ((base.left, base.right), (base.right, base.left)):
                    if _is_const(c, 1, var, x0) and isinstance(frac, Div):
                        if _is_const(frac.left, 1, var, x0) is False:
                            pass
                        # frac = a / var  oppure  a / (var * k)
                        a_val = _extract_const_over_var(frac, var)
                        if a_val is not None:
                            return math.exp(a_val)

    # --- (1 + 1/x)**x -> e  (sotto-caso del precedente) ---

    # --- x**(1/x) -> 1 ---
    if isinstance(expr, Pow):
        base, exp = expr.base, expr.exponent
        if _eq(base, var, var, x0) and isinstance(exp, Div) \
                and _is_const(exp.left, 1, var, x0) \
                and _eq(exp.right, var, var, x0):
            return 1

    # --- log(x)/x -> 0 ---
    if isinstance(expr, Div):
        num, den = expr.left, expr.right
        if _get_call(num, 'log') is not None and _eq(den, var, var, x0):
            return 0

    # --- x**n / e**x -> 0  (per ogni n) ---
    if isinstance(expr, Div):
        num, den = expr.left, expr.right
        den_arg = _get_call(den, 'exp')
        if den_arg is not None and _eq(den_arg, var, var, x0):
            return 0

    # --- e**x / x**n -> ∞ ---
    if isinstance(expr, Div):
        num, den = expr.left, expr.right
        num_arg = _get_call(num, 'exp')
        if num_arg is not None and _eq(num_arg, var, var, x0):
            return "∞"

    return None


def _extract_const_over_var(frac, var):
    """Se frac == a/var con a costante, restituisce a; altrimenti None."""
    if not isinstance(frac, Div):
        return None
    if _eq(frac.right, var, var, math.inf):
        try:
            a = frac.left.evaluate({var: 1.0})
        except Exception:
            return None
        if isinstance(a, complex):
            a = a.real
        if isinstance(a, (int, float)) and math.isfinite(a):
            return a
    return None