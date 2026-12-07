# substitution.py
from expressions import Constant, Variable, Add, Mul, Div, Pow
# adatta: Sin, Cos, Tan, Log, Exp, Sqrt, ...


def substitute(expr, mapping):
    """
    Sostituisce ricorsivamente i nodi secondo `mapping` (dict: expr -> expr).
    Restituisce una nuova espressione.

    Supporta i nodi con attributi:
      - binari:  left, right     (Add, Mul, Div, Sub)
      - potenza: base, exponent  (Pow)
      - unari:   arg / argument / x  (Sin, Cos, Log, Exp, ...)
      - Call generico: name, args
    """
    # 1. il nodo stesso è nel mapping?
    for k, v in mapping.items():
        if _same_node(expr, k):
            return v

    # 2. ricostruisci ricorsivamente
    cls = type(expr)

    # nodo foglia (Constant, Variable)
    if isinstance(expr, (Constant, Variable)):
        return expr

    # binari con left/right
    if hasattr(expr, 'left') and hasattr(expr, 'right'):
        new_left = substitute(expr.left, mapping)
        new_right = substitute(expr.right, mapping)
        # Pow ha base/exponent, non left/right — controlla prima
        if hasattr(expr, 'base') and hasattr(expr, 'exponent'):
            return cls(substitute(expr.base, mapping),
                       substitute(expr.exponent, mapping))
        return cls(new_left, new_right)

    # potenza (base/exponent senza left/right)
    if hasattr(expr, 'base') and hasattr(expr, 'exponent'):
        return cls(substitute(expr.base, mapping),
                   substitute(expr.exponent, mapping))

    # unari
    for attr in ('arg', 'argument', 'x', 'expr'):
        if hasattr(expr, attr) and not attr.startswith('_'):
            try:
                new_arg = substitute(getattr(expr, attr), mapping)
                return cls(new_arg)
            except TypeError:
                continue

    # Call generico
    if hasattr(expr, 'name') and hasattr(expr, 'args'):
        new_args = tuple(substitute(a, mapping) for a in expr.args)
        try:
            return cls(expr.name, *new_args)
        except TypeError:
            return cls(expr.name, new_args)

    # fallback: restituisci invariato
    return expr


def _same_node(a, b):
    """Uguaglianza strutturale semplice (per il mapping)."""
    if a is b:
        return True
    if type(a) is not type(b):
        return False
    if isinstance(a, Constant):
        return abs(a.value - b.value) < 1e-15
    if isinstance(a, Variable):
        return a.name == b.name
    return False