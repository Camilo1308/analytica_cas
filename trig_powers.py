"""
Modulo completo per la gestione di potenze di funzioni goniometriche.
Supporta:
- Funzioni goniometriche base (sin, cos, tan)
- Funzioni reciproche (sec, csc, cot)
- Funzioni inverse (arcsin, arccos, arctan, arccot, arcsec, arccsc)
- Funzioni iperboliche (sinh, cosh, tanh)
- Funzioni iperboliche reciproche (sech, csch, coth)
- Funzioni iperboliche inverse (asinh, acosh, atanh)
- Funzioni iperboliche reciproche inverse (asech, acsch, acoth)
"""

from expressions import Expr, Constant, Mul, Pow, Div, Add, Sub, Variable, Ln, Abs,E, Pi
from functions import (
    Sin, Cos, Tan, Cot, Sec, Csc,
    Asin, Acos, Atan, Acot, Asec, Acsc,
    Sinh, Cosh, Tanh, Coth, Sech, Csch,
    Asinh, Acosh, Atanh, Acoth, Asech, Acsch,
    Sqrt
)
import math


# =============================================================================
# 1. POTENZE DI FUNZIONI GONIOMETRICHE BASE
# =============================================================================

class SinPow(Expr):
    """Potenza di seno: sin^n(x)"""
    
    def __init__(self, arg, n):
        self.arg = arg
        self.n = n
    
    def __eq__(self, other):
        if not isinstance(other, SinPow):
            return False
        n1 = self._get_numeric_n()
        n2 = other._get_numeric_n()
        if n1 is not None and n2 is not None:
            return self.arg == other.arg and abs(n1 - n2) < 1e-10
        return self.arg == other.arg and self.n == other.n
    
    def _get_numeric_n(self):
        if isinstance(self.n, (int, float)):
            return self.n
        elif isinstance(self.n, Constant):
            return self.n.value
        return None
    
    def simplify(self):
        arg = self.arg.simplify()
        n_val = self._get_numeric_n()
        
        if n_val is None:
            return SinPow(arg, self.n)
        
        if abs(n_val) < 1e-10:
            return Constant(1)
        if abs(n_val - 1) < 1e-10:
            return Sin(arg)
        
        # sin(0) = 0
        if isinstance(arg, Constant) and abs(arg.value) < 1e-10 and n_val > 0:
            return Constant(0)
        
        return SinPow(arg, self.n)
    
    def evaluate(self, subs):
        n_val = self._get_numeric_n()
        if n_val is None:
            raise ValueError(f"Non è possibile valutare sin^{self.n}(x) con n non numerico")
        return math.sin(self.arg.evaluate(subs)) ** n_val
    
    def diff(self, var):
        n_val = self._get_numeric_n()
        
        if n_val is None:
            # Regola generale: d/dx [f(x)^g(x)]
            return Mul(self, Add(
                Mul(self.n.diff(var), Ln(Sin(self.arg))),
                Mul(self.n, Div(Cos(self.arg), Sin(self.arg)) * self.arg.diff(var))
            ))
        
        if abs(n_val) < 1e-10:
            return Constant(0)
        
        sin_pow_n_minus_1 = SinPow(self.arg, n_val - 1) if abs(n_val - 1) > 1e-10 else Constant(1)
        result = Mul(
            Mul(Constant(n_val), sin_pow_n_minus_1),
            Mul(Cos(self.arg), self.arg.diff(var))
        )
        return result
    
    def diff_with_steps(self, var):
        n_val = self._get_numeric_n()
        arg_res, arg_steps = self.arg.diff_with_steps(var)
        
        if abs(n_val) < 1e-10:
            return Constant(0), arg_steps + [f"sin^{n_val}(u) = 1, la derivata è 0"]
        
        step = f"Derivata di sin^{{{n_val}}}(u): d/dx = {n_val} sin^{{{n_val-1}}}(u) cos(u) u'"
        return self.diff(var), arg_steps + [step]
    
    def integrate(self, var):
        n_val = self._get_numeric_n()
        if n_val is None:
            raise NotImplementedError("Integrazione di sin^n(x) con n non costante")
        
        if abs(n_val) < 1e-10:
            return Variable(var) if isinstance(self.arg, Variable) else Mul(self.arg, Variable(var))
        if abs(n_val - 1) < 1e-10:
            return Mul(Constant(-1), Cos(self.arg))
        if abs(n_val - 2) < 1e-10 and isinstance(self.arg, Variable):
            return Sub(Div(Variable(var), Constant(2)), Div(Sin(Mul(Constant(2), Variable(var))), Constant(4)))
        
        raise NotImplementedError(f"Integrazione di sin^{n_val}(x) richiede formula di riduzione")
    
    def to_latex(self):
        n_val = self._get_numeric_n()
        arg_latex = self.arg.to_latex()
        
        if n_val is not None and abs(n_val - 1) < 1e-10:
            return f"\\sin({arg_latex})"
        
        if isinstance(self.n, Constant):
            n_str = self.n.to_latex()
        else:
            n_str = str(self.n) if isinstance(self.n, (int, float)) else f"{{{self.n.to_latex()}}}"
        
        return f"\\sin^{{{n_str}}}({arg_latex})"


class CosPow(Expr):
    """Potenza di coseno: cos^n(x)"""
    
    def __init__(self, arg, n):
        self.arg = arg
        self.n = n
    
    def __eq__(self, other):
        if not isinstance(other, CosPow):
            return False
        n1 = self._get_numeric_n()
        n2 = other._get_numeric_n()
        if n1 is not None and n2 is not None:
            return self.arg == other.arg and abs(n1 - n2) < 1e-10
        return self.arg == other.arg and self.n == other.n
    
    def _get_numeric_n(self):
        if isinstance(self.n, (int, float)):
            return self.n
        elif isinstance(self.n, Constant):
            return self.n.value
        return None
    
    def simplify(self):
        arg = self.arg.simplify()
        n_val = self._get_numeric_n()
        
        if n_val is None:
            return CosPow(arg, self.n)
        
        if abs(n_val) < 1e-10:
            return Constant(1)
        if abs(n_val - 1) < 1e-10:
            return Cos(arg)
        
        if isinstance(arg, Constant) and abs(arg.value) < 1e-10 and n_val > 0:
            return Constant(1 if n_val > 0 else float('inf'))
        
        return CosPow(arg, self.n)
    
    def evaluate(self, subs):
        n_val = self._get_numeric_n()
        if n_val is None:
            raise ValueError(f"Non è possibile valutare cos^{self.n}(x) con n non numerico")
        return math.cos(self.arg.evaluate(subs)) ** n_val
    
    def diff(self, var):
        n_val = self._get_numeric_n()
        
        if n_val is None:
            return Mul(self, Add(
                Mul(self.n.diff(var), Ln(Cos(self.arg))),
                Mul(self.n, Div(Mul(Constant(-1), Sin(self.arg)), Cos(self.arg)) * self.arg.diff(var))
            ))
        
        if abs(n_val) < 1e-10:
            return Constant(0)
        
        cos_pow_n_minus_1 = CosPow(self.arg, n_val - 1) if abs(n_val - 1) > 1e-10 else Constant(1)
        result = Mul(
            Mul(Constant(-n_val), cos_pow_n_minus_1),
            Mul(Sin(self.arg), self.arg.diff(var))
        )
        return result
    
    def diff_with_steps(self, var):
        n_val = self._get_numeric_n()
        arg_res, arg_steps = self.arg.diff_with_steps(var)
        
        if abs(n_val) < 1e-10:
            return Constant(0), arg_steps + [f"cos^{n_val}(u) = 1, la derivata è 0"]
        
        step = f"Derivata di cos^{{{n_val}}}(u): d/dx = -{n_val} cos^{{{n_val-1}}}(u) sin(u) u'"
        return self.diff(var), arg_steps + [step]
    
    def integrate(self, var):
        n_val = self._get_numeric_n()
        if n_val is None:
            raise NotImplementedError("Integrazione di cos^n(x) con n non costante")
        
        if abs(n_val) < 1e-10:
            return Variable(var) if isinstance(self.arg, Variable) else Mul(self.arg, Variable(var))
        if abs(n_val - 1) < 1e-10:
            return Sin(self.arg)
        if abs(n_val - 2) < 1e-10 and isinstance(self.arg, Variable):
            return Add(Div(Variable(var), Constant(2)), Div(Sin(Mul(Constant(2), Variable(var))), Constant(4)))
        
        raise NotImplementedError(f"Integrazione di cos^{n_val}(x) richiede formula di riduzione")
    
    def to_latex(self):
        n_val = self._get_numeric_n()
        arg_latex = self.arg.to_latex()
        
        if n_val is not None and abs(n_val - 1) < 1e-10:
            return f"\\cos({arg_latex})"
        
        if isinstance(self.n, Constant):
            n_str = self.n.to_latex()
        else:
            n_str = str(self.n) if isinstance(self.n, (int, float)) else f"{{{self.n.to_latex()}}}"
        
        return f"\\cos^{{{n_str}}}({arg_latex})"


class TanPow(Expr):
    """Potenza di tangente: tan^n(x)"""
    
    def __init__(self, arg, n):
        self.arg = arg
        self.n = n
    
    def __eq__(self, other):
        if not isinstance(other, TanPow):
            return False
        n1 = self._get_numeric_n()
        n2 = other._get_numeric_n()
        if n1 is not None and n2 is not None:
            return self.arg == other.arg and abs(n1 - n2) < 1e-10
        return self.arg == other.arg and self.n == other.n
    
    def _get_numeric_n(self):
        if isinstance(self.n, (int, float)):
            return self.n
        elif isinstance(self.n, Constant):
            return self.n.value
        return None
    
    def simplify(self):
        arg = self.arg.simplify()
        n_val = self._get_numeric_n()
        
        if n_val is None:
            return TanPow(arg, self.n)
        
        if abs(n_val) < 1e-10:
            return Constant(1)
        if abs(n_val - 1) < 1e-10:
            return Tan(arg)
        
        if isinstance(arg, Constant) and abs(arg.value) < 1e-10 and n_val > 0:
            return Constant(0)
        
        return TanPow(arg, self.n)
    
    def evaluate(self, subs):
        n_val = self._get_numeric_n()
        if n_val is None:
            raise ValueError(f"Non è possibile valutare tan^{self.n}(x) con n non numerico")
        return math.tan(self.arg.evaluate(subs)) ** n_val
    
    def diff(self, var):
        n_val = self._get_numeric_n()
        
        if n_val is None:
            return Mul(self, Add(
                Mul(self.n.diff(var), Ln(Tan(self.arg))),
                Mul(self.n, Div(Pow(Sec(self.arg), Constant(2)), Tan(self.arg)) * self.arg.diff(var))
            ))
        
        if abs(n_val) < 1e-10:
            return Constant(0)
        
        tan_pow_n_minus_1 = TanPow(self.arg, n_val - 1) if abs(n_val - 1) > 1e-10 else Constant(1)
        result = Mul(
            Mul(Constant(n_val), tan_pow_n_minus_1),
            Mul(Pow(Sec(self.arg), Constant(2)), self.arg.diff(var))
        )
        return result
    
    def to_latex(self):
        n_val = self._get_numeric_n()
        arg_latex = self.arg.to_latex()
        
        if n_val is not None and abs(n_val - 1) < 1e-10:
            return f"\\tan({arg_latex})"
        
        return f"\\tan^{{{self.n}}}({arg_latex})"


# =============================================================================
# 2. POTENZE DI FUNZIONI RECIPROCHE (sec, csc, cot)
# =============================================================================

class SecPow(Expr):
    """Potenza di secante: sec^n(x)"""
    
    def __init__(self, arg, n):
        self.arg = arg
        self.n = n
    
    def __eq__(self, other):
        if not isinstance(other, SecPow):
            return False
        n1 = self._get_numeric_n()
        n2 = other._get_numeric_n()
        if n1 is not None and n2 is not None:
            return self.arg == other.arg and abs(n1 - n2) < 1e-10
        return self.arg == other.arg and self.n == other.n
    
    def _get_numeric_n(self):
        if isinstance(self.n, (int, float)):
            return self.n
        elif isinstance(self.n, Constant):
            return self.n.value
        return None
    
    def simplify(self):
        arg = self.arg.simplify()
        n_val = self._get_numeric_n()
        
        if n_val is None:
            return SecPow(arg, self.n)
        
        if abs(n_val) < 1e-10:
            return Constant(1)
        if abs(n_val - 1) < 1e-10:
            return Sec(arg)
        if abs(n_val - 2) < 1e-10:
            return Add(Constant(1), Pow(Tan(arg), Constant(2)))
        
        return SecPow(arg, self.n)
    
    def evaluate(self, subs):
        n_val = self._get_numeric_n()
        if n_val is None:
            raise ValueError(f"Non è possibile valutare sec^{self.n}(x) con n non numerico")
        return (1 / math.cos(self.arg.evaluate(subs))) ** n_val
    
    def diff(self, var):
        n_val = self._get_numeric_n()
        
        if n_val is None:
            return Mul(self, Add(
                Mul(self.n.diff(var), Ln(Sec(self.arg))),
                Mul(self.n, Mul(Tan(self.arg), self.arg.diff(var)))
            ))
        
        if abs(n_val) < 1e-10:
            return Constant(0)
        
        result = Mul(
            Mul(Constant(n_val), self),
            Mul(Tan(self.arg), self.arg.diff(var))
        )
        return result
    
    def to_latex(self):
        return f"\\sec^{{{self.n}}}({self.arg.to_latex()})"


class CscPow(Expr):
    """Potenza di cosecante: csc^n(x)"""
    
    def __init__(self, arg, n):
        self.arg = arg
        self.n = n
    
    def __eq__(self, other):
        if not isinstance(other, CscPow):
            return False
        n1 = self._get_numeric_n()
        n2 = other._get_numeric_n()
        if n1 is not None and n2 is not None:
            return self.arg == other.arg and abs(n1 - n2) < 1e-10
        return self.arg == other.arg and self.n == other.n
    
    def _get_numeric_n(self):
        if isinstance(self.n, (int, float)):
            return self.n
        elif isinstance(self.n, Constant):
            return self.n.value
        return None
    
    def simplify(self):
        arg = self.arg.simplify()
        n_val = self._get_numeric_n()
        
        if n_val is None:
            return CscPow(arg, self.n)
        
        if abs(n_val) < 1e-10:
            return Constant(1)
        if abs(n_val - 1) < 1e-10:
            return Csc(arg)
        if abs(n_val - 2) < 1e-10:
            return Add(Constant(1), Pow(Cot(arg), Constant(2)))
        
        return CscPow(arg, self.n)
    
    def evaluate(self, subs):
        n_val = self._get_numeric_n()
        if n_val is None:
            raise ValueError(f"Non è possibile valutare csc^{self.n}(x) con n non numerico")
        return (1 / math.sin(self.arg.evaluate(subs))) ** n_val
    
    def diff(self, var):
        n_val = self._get_numeric_n()
        
        if n_val is None:
            return Mul(self, Add(
                Mul(self.n.diff(var), Ln(Csc(self.arg))),
                Mul(self.n, Mul(Constant(-1), Mul(Cot(self.arg), self.arg.diff(var))))
            ))
        
        if abs(n_val) < 1e-10:
            return Constant(0)
        
        result = Mul(
            Mul(Constant(-n_val), self),
            Mul(Cot(self.arg), self.arg.diff(var))
        )
        return result
    
    def to_latex(self):
        return f"\\csc^{{{self.n}}}({self.arg.to_latex()})"


class CotPow(Expr):
    """Potenza di cotangente: cot^n(x)"""
    
    def __init__(self, arg, n):
        self.arg = arg
        self.n = n
    
    def __eq__(self, other):
        if not isinstance(other, CotPow):
            return False
        n1 = self._get_numeric_n()
        n2 = other._get_numeric_n()
        if n1 is not None and n2 is not None:
            return self.arg == other.arg and abs(n1 - n2) < 1e-10
        return self.arg == other.arg and self.n == other.n
    
    def _get_numeric_n(self):
        if isinstance(self.n, (int, float)):
            return self.n
        elif isinstance(self.n, Constant):
            return self.n.value
        return None
    
    def simplify(self):
        arg = self.arg.simplify()
        n_val = self._get_numeric_n()
        
        if n_val is None:
            return CotPow(arg, self.n)
        
        if abs(n_val) < 1e-10:
            return Constant(1)
        if abs(n_val - 1) < 1e-10:
            return Cot(arg)
        
        return CotPow(arg, self.n)
    
    def evaluate(self, subs):
        n_val = self._get_numeric_n()
        if n_val is None:
            raise ValueError(f"Non è possibile valutare cot^{self.n}(x) con n non numerico")
        return (1 / math.tan(self.arg.evaluate(subs))) ** n_val
    
    def diff(self, var):
        n_val = self._get_numeric_n()
        
        if n_val is None:
            return Mul(self, Add(
                Mul(self.n.diff(var), Ln(Cot(self.arg))),
                Mul(self.n, Div(Mul(Constant(-1), Pow(Csc(self.arg), Constant(2))), Cot(self.arg)) * self.arg.diff(var))
            ))
        
        if abs(n_val) < 1e-10:
            return Constant(0)
        
        cot_pow_n_minus_1 = CotPow(self.arg, n_val - 1) if abs(n_val - 1) > 1e-10 else Constant(1)
        result = Mul(
            Mul(Constant(-n_val), cot_pow_n_minus_1),
            Mul(Pow(Csc(self.arg), Constant(2)), self.arg.diff(var))
        )
        return result
    
    def to_latex(self):
        return f"\\cot^{{{self.n}}}({self.arg.to_latex()})"


# =============================================================================
# 3. POTENZE DI FUNZIONI INVERSE
# =============================================================================

class AsinPow(Expr):
    """Potenza di arcoseno: arcsin^n(x)"""
    
    def __init__(self, arg, n):
        self.arg = arg
        self.n = n
    
    def _get_numeric_n(self):
        if isinstance(self.n, (int, float)):
            return self.n
        elif isinstance(self.n, Constant):
            return self.n.value
        return None
    
    def simplify(self):
        arg = self.arg.simplify()
        n_val = self._get_numeric_n()
        
        if n_val is None:
            return AsinPow(arg, self.n)
        
        if abs(n_val) < 1e-10:
            return Constant(1)
        if abs(n_val - 1) < 1e-10:
            return Asin(arg)
        
        return AsinPow(arg, self.n)
    
    def evaluate(self, subs):
        n_val = self._get_numeric_n()
        if n_val is None:
            raise ValueError(f"Non è possibile valutare arcsin^{self.n}(x) con n non numerico")
        return math.asin(self.arg.evaluate(subs)) ** n_val
    
    def diff(self, var):
        n_val = self._get_numeric_n()
        
        if abs(n_val) < 1e-10:
            return Constant(0)
        
        asin_pow_n_minus_1 = AsinPow(self.arg, n_val - 1) if abs(n_val - 1) > 1e-10 else Constant(1)
        result = Mul(
            Mul(Constant(n_val), asin_pow_n_minus_1),
            Div(self.arg.diff(var), Sqrt(Sub(Constant(1), Pow(self.arg, Constant(2)))))
        )
        return result
    
    def to_latex(self):
        n_val = self._get_numeric_n()
        if n_val is not None and abs(n_val - 1) < 1e-10:
            return f"\\arcsin({self.arg.to_latex()})"
        return f"\\arcsin^{{{self.n}}}({self.arg.to_latex()})"


class AcosPow(Expr):
    """Potenza di arcocoseno: arccos^n(x)"""
    
    def __init__(self, arg, n):
        self.arg = arg
        self.n = n
    
    def _get_numeric_n(self):
        if isinstance(self.n, (int, float)):
            return self.n
        elif isinstance(self.n, Constant):
            return self.n.value
        return None
    
    def simplify(self):
        arg = self.arg.simplify()
        n_val = self._get_numeric_n()
        
        if n_val is None:
            return AcosPow(arg, self.n)
        
        if abs(n_val) < 1e-10:
            return Constant(1)
        if abs(n_val - 1) < 1e-10:
            return Acos(arg)
        
        return AcosPow(arg, self.n)
    
    def evaluate(self, subs):
        n_val = self._get_numeric_n()
        return math.acos(self.arg.evaluate(subs)) ** n_val
    
    def diff(self, var):
        n_val = self._get_numeric_n()
        
        if abs(n_val) < 1e-10:
            return Constant(0)
        
        acos_pow_n_minus_1 = AcosPow(self.arg, n_val - 1) if abs(n_val - 1) > 1e-10 else Constant(1)
        result = Mul(
            Mul(Constant(-n_val), acos_pow_n_minus_1),
            Div(self.arg.diff(var), Sqrt(Sub(Constant(1), Pow(self.arg, Constant(2)))))
        )
        return result
    
    def to_latex(self):
        n_val = self._get_numeric_n()
        if n_val is not None and abs(n_val - 1) < 1e-10:
            return f"\\arccos({self.arg.to_latex()})"
        return f"\\arccos^{{{self.n}}}({self.arg.to_latex()})"


class AtanPow(Expr):
    """Potenza di arcotangente: arctan^n(x)"""
    
    def __init__(self, arg, n):
        self.arg = arg
        self.n = n
    
    def _get_numeric_n(self):
        if isinstance(self.n, (int, float)):
            return self.n
        elif isinstance(self.n, Constant):
            return self.n.value
        return None
    
    def simplify(self):
        arg = self.arg.simplify()
        n_val = self._get_numeric_n()
        
        if n_val is None:
            return AtanPow(arg, self.n)
        
        if abs(n_val) < 1e-10:
            return Constant(1)
        if abs(n_val - 1) < 1e-10:
            return Atan(arg)
        
        return AtanPow(arg, self.n)
    
    def evaluate(self, subs):
        n_val = self._get_numeric_n()
        return math.atan(self.arg.evaluate(subs)) ** n_val
    
    def diff(self, var):
        n_val = self._get_numeric_n()
        
        if abs(n_val) < 1e-10:
            return Constant(0)
        
        atan_pow_n_minus_1 = AtanPow(self.arg, n_val - 1) if abs(n_val - 1) > 1e-10 else Constant(1)
        result = Mul(
            Mul(Constant(n_val), atan_pow_n_minus_1),
            Div(self.arg.diff(var), Add(Constant(1), Pow(self.arg, Constant(2))))
        )
        return result
    
    def to_latex(self):
        n_val = self._get_numeric_n()
        if n_val is not None and abs(n_val - 1) < 1e-10:
            return f"\\arctan({self.arg.to_latex()})"
        return f"\\arctan^{{{self.n}}}({self.arg.to_latex()})"


class AcotPow(Expr):
    """Potenza di arcocotangente: arccot^n(x)"""
    
    def __init__(self, arg, n):
        self.arg = arg
        self.n = n
    
    def _get_numeric_n(self):
        if isinstance(self.n, (int, float)):
            return self.n
        elif isinstance(self.n, Constant):
            return self.n.value
        return None
    
    def simplify(self):
        arg = self.arg.simplify()
        n_val = self._get_numeric_n()
        
        if n_val is None:
            return AcotPow(arg, self.n)
        
        if abs(n_val) < 1e-10:
            return Constant(1)
        if abs(n_val - 1) < 1e-10:
            return Acot(arg)
        
        return AcotPow(arg, self.n)
    
    def evaluate(self, subs):
        n_val = self._get_numeric_n()
        return math.atan(1 / self.arg.evaluate(subs)) ** n_val
    
    def diff(self, var):
        n_val = self._get_numeric_n()
        
        if abs(n_val) < 1e-10:
            return Constant(0)
        
        acot_pow_n_minus_1 = AcotPow(self.arg, n_val - 1) if abs(n_val - 1) > 1e-10 else Constant(1)
        result = Mul(
            Mul(Constant(-n_val), acot_pow_n_minus_1),
            Div(self.arg.diff(var), Add(Constant(1), Pow(self.arg, Constant(2))))
        )
        return result
    
    def to_latex(self):
        n_val = self._get_numeric_n()
        if n_val is not None and abs(n_val - 1) < 1e-10:
            return f"\\text{{arccot}}({self.arg.to_latex()})"
        return f"\\text{{arccot}}^{{{self.n}}}({self.arg.to_latex()})"


class AsecPow(Expr):
    """Potenza di arcosecante: arcsec^n(x)"""
    
    def __init__(self, arg, n):
        self.arg = arg
        self.n = n
    
    def _get_numeric_n(self):
        if isinstance(self.n, (int, float)):
            return self.n
        elif isinstance(self.n, Constant):
            return self.n.value
        return None
    
    def simplify(self):
        arg = self.arg.simplify()
        n_val = self._get_numeric_n()
        
        if n_val is None:
            return AsecPow(arg, self.n)
        
        if abs(n_val) < 1e-10:
            return Constant(1)
        if abs(n_val - 1) < 1e-10:
            return Asec(arg)
        
        return AsecPow(arg, self.n)
    
    def evaluate(self, subs):
        n_val = self._get_numeric_n()
        return math.acos(1 / self.arg.evaluate(subs)) ** n_val
    
    def diff(self, var):
        n_val = self._get_numeric_n()
        
        if abs(n_val) < 1e-10:
            return Constant(0)
        
        asec_pow_n_minus_1 = AsecPow(self.arg, n_val - 1) if abs(n_val - 1) > 1e-10 else Constant(1)
        den = Mul(Abs(self.arg), Sqrt(Sub(Pow(self.arg, Constant(2)), Constant(1))))
        result = Mul(
            Mul(Constant(n_val), asec_pow_n_minus_1),
            Div(self.arg.diff(var), den)
        )
        return result
    
    def to_latex(self):
        n_val = self._get_numeric_n()
        if n_val is not None and abs(n_val - 1) < 1e-10:
            return f"\\text{{arcsec}}({self.arg.to_latex()})"
        return f"\\text{{arcsec}}^{{{self.n}}}({self.arg.to_latex()})"


class AcscPow(Expr):
    """Potenza di arcocosecante: arccsc^n(x)"""
    
    def __init__(self, arg, n):
        self.arg = arg
        self.n = n
    
    def _get_numeric_n(self):
        if isinstance(self.n, (int, float)):
            return self.n
        elif isinstance(self.n, Constant):
            return self.n.value
        return None
    
    def simplify(self):
        arg = self.arg.simplify()
        n_val = self._get_numeric_n()
        
        if n_val is None:
            return AcscPow(arg, self.n)
        
        if abs(n_val) < 1e-10:
            return Constant(1)
        if abs(n_val - 1) < 1e-10:
            return Acsc(arg)
        
        return AcscPow(arg, self.n)
    
    def evaluate(self, subs):
        n_val = self._get_numeric_n()
        return math.asin(1 / self.arg.evaluate(subs)) ** n_val
    
    def diff(self, var):
        n_val = self._get_numeric_n()
        
        if abs(n_val) < 1e-10:
            return Constant(0)
        
        acsc_pow_n_minus_1 = AcscPow(self.arg, n_val - 1) if abs(n_val - 1) > 1e-10 else Constant(1)
        den = Mul(Abs(self.arg), Sqrt(Sub(Pow(self.arg, Constant(2)), Constant(1))))
        result = Mul(
            Mul(Constant(-n_val), acsc_pow_n_minus_1),
            Div(self.arg.diff(var), den)
        )
        return result
    
    def to_latex(self):
        n_val = self._get_numeric_n()
        if n_val is not None and abs(n_val - 1) < 1e-10:
            return f"\\text{{arccsc}}({self.arg.to_latex()})"
        return f"\\text{{arccsc}}^{{{self.n}}}({self.arg.to_latex()})"


# =============================================================================
# 4. POTENZE DI FUNZIONI IPERBOLICHE
# =============================================================================

class SinhPow(Expr):
    """Potenza di seno iperbolico: sinh^n(x)"""
    
    def __init__(self, arg, n):
        self.arg = arg
        self.n = n
    
    def _get_numeric_n(self):
        if isinstance(self.n, (int, float)):
            return self.n
        elif isinstance(self.n, Constant):
            return self.n.value
        return None
    
    def simplify(self):
        arg = self.arg.simplify()
        n_val = self._get_numeric_n()
        
        if n_val is None:
            return SinhPow(arg, self.n)
        
        if abs(n_val) < 1e-10:
            return Constant(1)
        if abs(n_val - 1) < 1e-10:
            return Sinh(arg)
        
        return SinhPow(arg, self.n)
    
    def evaluate(self, subs):
        n_val = self._get_numeric_n()
        return math.sinh(self.arg.evaluate(subs)) ** n_val
    
    def diff(self, var):
        n_val = self._get_numeric_n()
        
        if abs(n_val) < 1e-10:
            return Constant(0)
        
        sinh_pow_n_minus_1 = SinhPow(self.arg, n_val - 1) if abs(n_val - 1) > 1e-10 else Constant(1)
        result = Mul(
            Mul(Constant(n_val), sinh_pow_n_minus_1),
            Mul(Cosh(self.arg), self.arg.diff(var))
        )
        return result
    
    def to_latex(self):
        n_val = self._get_numeric_n()
        if n_val is not None and abs(n_val - 1) < 1e-10:
            return f"\\sinh({self.arg.to_latex()})"
        return f"\\sinh^{{{self.n}}}({self.arg.to_latex()})"


class CoshPow(Expr):
    """Potenza di coseno iperbolico: cosh^n(x)"""
    
    def __init__(self, arg, n):
        self.arg = arg
        self.n = n
    
    def _get_numeric_n(self):
        if isinstance(self.n, (int, float)):
            return self.n
        elif isinstance(self.n, Constant):
            return self.n.value
        return None
    
    def simplify(self):
        arg = self.arg.simplify()
        n_val = self._get_numeric_n()
        
        if n_val is None:
            return CoshPow(arg, self.n)
        
        if abs(n_val) < 1e-10:
            return Constant(1)
        if abs(n_val - 1) < 1e-10:
            return Cosh(arg)
        
        return CoshPow(arg, self.n)
    
    def evaluate(self, subs):
        n_val = self._get_numeric_n()
        return math.cosh(self.arg.evaluate(subs)) ** n_val
    
    def diff(self, var):
        n_val = self._get_numeric_n()
        
        if abs(n_val) < 1e-10:
            return Constant(0)
        
        cosh_pow_n_minus_1 = CoshPow(self.arg, n_val - 1) if abs(n_val - 1) > 1e-10 else Constant(1)
        result = Mul(
            Mul(Constant(n_val), cosh_pow_n_minus_1),
            Mul(Sinh(self.arg), self.arg.diff(var))
        )
        return result
    
    def to_latex(self):
        n_val = self._get_numeric_n()
        if n_val is not None and abs(n_val - 1) < 1e-10:
            return f"\\cosh({self.arg.to_latex()})"
        return f"\\cosh^{{{self.n}}}({self.arg.to_latex()})"


class TanhPow(Expr):
    """Potenza di tangente iperbolica: tanh^n(x)"""
    
    def __init__(self, arg, n):
        self.arg = arg
        self.n = n
    
    def _get_numeric_n(self):
        if isinstance(self.n, (int, float)):
            return self.n
        elif isinstance(self.n, Constant):
            return self.n.value
        return None
    
    def simplify(self):
        arg = self.arg.simplify()
        n_val = self._get_numeric_n()
        
        if n_val is None:
            return TanhPow(arg, self.n)
        
        if abs(n_val) < 1e-10:
            return Constant(1)
        if abs(n_val - 1) < 1e-10:
            return Tanh(arg)
        
        return TanhPow(arg, self.n)
    
    def evaluate(self, subs):
        n_val = self._get_numeric_n()
        return math.tanh(self.arg.evaluate(subs)) ** n_val
    
    def diff(self, var):
        n_val = self._get_numeric_n()
        
        if abs(n_val) < 1e-10:
            return Constant(0)
        
        tanh_pow_n_minus_1 = TanhPow(self.arg, n_val - 1) if abs(n_val - 1) > 1e-10 else Constant(1)
        result = Mul(
            Mul(Constant(n_val), tanh_pow_n_minus_1),
            Mul(Sub(Constant(1), Pow(Tanh(self.arg), Constant(2))), self.arg.diff(var))
        )
        return result
    
    def to_latex(self):
        n_val = self._get_numeric_n()
        if n_val is not None and abs(n_val - 1) < 1e-10:
            return f"\\tanh({self.arg.to_latex()})"
        return f"\\tanh^{{{self.n}}}({self.arg.to_latex()})"


# =============================================================================
# 5. POTENZE DI FUNZIONI IPERBOLICHE RECIPROCHE
# =============================================================================

class SechPow(Expr):
    """Potenza di secante iperbolica: sech^n(x)"""
    
    def __init__(self, arg, n):
        self.arg = arg
        self.n = n
    
    def _get_numeric_n(self):
        if isinstance(self.n, (int, float)):
            return self.n
        elif isinstance(self.n, Constant):
            return self.n.value
        return None
    
    def simplify(self):
        arg = self.arg.simplify()
        n_val = self._get_numeric_n()
        
        if n_val is None:
            return SechPow(arg, self.n)
        
        if abs(n_val) < 1e-10:
            return Constant(1)
        if abs(n_val - 1) < 1e-10:
            return Sech(arg)
        
        return SechPow(arg, self.n)
    
    def evaluate(self, subs):
        n_val = self._get_numeric_n()
        return (1 / math.cosh(self.arg.evaluate(subs))) ** n_val
    
    def diff(self, var):
        n_val = self._get_numeric_n()
        
        if abs(n_val) < 1e-10:
            return Constant(0)
        
        result = Mul(
            Mul(Constant(-n_val), self),
            Mul(Tanh(self.arg), self.arg.diff(var))
        )
        return result
    
    def to_latex(self):
        return f"\\text{{sech}}^{{{self.n}}}({self.arg.to_latex()})"


class CschPow(Expr):
    """Potenza di cosecante iperbolica: csch^n(x)"""
    
    def __init__(self, arg, n):
        self.arg = arg
        self.n = n
    
    def _get_numeric_n(self):
        if isinstance(self.n, (int, float)):
            return self.n
        elif isinstance(self.n, Constant):
            return self.n.value
        return None
    
    def simplify(self):
        arg = self.arg.simplify()
        n_val = self._get_numeric_n()
        
        if n_val is None:
            return CschPow(arg, self.n)
        
        if abs(n_val) < 1e-10:
            return Constant(1)
        if abs(n_val - 1) < 1e-10:
            return Csch(arg)
        
        return CschPow(arg, self.n)
    
    def evaluate(self, subs):
        n_val = self._get_numeric_n()
        return (1 / math.sinh(self.arg.evaluate(subs))) ** n_val
    
    def diff(self, var):
        n_val = self._get_numeric_n()
        
        if abs(n_val) < 1e-10:
            return Constant(0)
        
        result = Mul(
            Mul(Constant(-n_val), self),
            Mul(Coth(self.arg), self.arg.diff(var))
        )
        return result
    
    def to_latex(self):
        return f"\\text{{csch}}^{{{self.n}}}({self.arg.to_latex()})"


class CothPow(Expr):
    """Potenza di cotangente iperbolica: coth^n(x)"""
    
    def __init__(self, arg, n):
        self.arg = arg
        self.n = n
    
    def _get_numeric_n(self):
        if isinstance(self.n, (int, float)):
            return self.n
        elif isinstance(self.n, Constant):
            return self.n.value
        return None
    
    def simplify(self):
        arg = self.arg.simplify()
        n_val = self._get_numeric_n()
        
        if n_val is None:
            return CothPow(arg, self.n)
        
        if abs(n_val) < 1e-10:
            return Constant(1)
        if abs(n_val - 1) < 1e-10:
            return Coth(arg)
        
        return CothPow(arg, self.n)
    
    def evaluate(self, subs):
        n_val = self._get_numeric_n()
        return (1 / math.tanh(self.arg.evaluate(subs))) ** n_val
    
    def diff(self, var):
        n_val = self._get_numeric_n()
        
        if abs(n_val) < 1e-10:
            return Constant(0)
        
        coth_pow_n_minus_1 = CothPow(self.arg, n_val - 1) if abs(n_val - 1) > 1e-10 else Constant(1)
        result = Mul(
            Mul(Constant(-n_val), coth_pow_n_minus_1),
            Mul(Pow(Csch(self.arg), Constant(2)), self.arg.diff(var))
        )
        return result
    
    def to_latex(self):
        return f"\\coth^{{{self.n}}}({self.arg.to_latex()})"


# =============================================================================
# 6. POTENZE DI FUNZIONI IPERBOLICHE INVERSE
# =============================================================================

class AsinhPow(Expr):
    """Potenza di arcoseno iperbolico: asinh^n(x)"""
    
    def __init__(self, arg, n):
        self.arg = arg
        self.n = n
    
    def _get_numeric_n(self):
        if isinstance(self.n, (int, float)):
            return self.n
        elif isinstance(self.n, Constant):
            return self.n.value
        return None
    
    def simplify(self):
        arg = self.arg.simplify()
        n_val = self._get_numeric_n()
        
        if n_val is None:
            return AsinhPow(arg, self.n)
        
        if abs(n_val) < 1e-10:
            return Constant(1)
        if abs(n_val - 1) < 1e-10:
            return Asinh(arg)
        
        return AsinhPow(arg, self.n)
    
    def evaluate(self, subs):
        n_val = self._get_numeric_n()
        return math.asinh(self.arg.evaluate(subs)) ** n_val
    
    def diff(self, var):
        n_val = self._get_numeric_n()
        
        if abs(n_val) < 1e-10:
            return Constant(0)
        
        asinh_pow_n_minus_1 = AsinhPow(self.arg, n_val - 1) if abs(n_val - 1) > 1e-10 else Constant(1)
        result = Mul(
            Mul(Constant(n_val), asinh_pow_n_minus_1),
            Div(self.arg.diff(var), Sqrt(Add(Pow(self.arg, Constant(2)), Constant(1))))
        )
        return result
    
    def to_latex(self):
        n_val = self._get_numeric_n()
        if n_val is not None and abs(n_val - 1) < 1e-10:
            return f"\\text{{arsinh}}({self.arg.to_latex()})"
        return f"\\text{{arsinh}}^{{{self.n}}}({self.arg.to_latex()})"


class AcoshPow(Expr):
    """Potenza di arcocoseno iperbolico: acosh^n(x)"""
    
    def __init__(self, arg, n):
        self.arg = arg
        self.n = n
    
    def _get_numeric_n(self):
        if isinstance(self.n, (int, float)):
            return self.n
        elif isinstance(self.n, Constant):
            return self.n.value
        return None
    
    def simplify(self):
        arg = self.arg.simplify()
        n_val = self._get_numeric_n()
        
        if n_val is None:
            return AcoshPow(arg, self.n)
        
        if abs(n_val) < 1e-10:
            return Constant(1)
        if abs(n_val - 1) < 1e-10:
            return Acosh(arg)
        
        return AcoshPow(arg, self.n)
    
    def evaluate(self, subs):
        n_val = self._get_numeric_n()
        return math.acosh(self.arg.evaluate(subs)) ** n_val
    
    def diff(self, var):
        n_val = self._get_numeric_n()
        
        if abs(n_val) < 1e-10:
            return Constant(0)
        
        acosh_pow_n_minus_1 = AcoshPow(self.arg, n_val - 1) if abs(n_val - 1) > 1e-10 else Constant(1)
        result = Mul(
            Mul(Constant(n_val), acosh_pow_n_minus_1),
            Div(self.arg.diff(var), Sqrt(Sub(Pow(self.arg, Constant(2)), Constant(1))))
        )
        return result
    
    def to_latex(self):
        n_val = self._get_numeric_n()
        if n_val is not None and abs(n_val - 1) < 1e-10:
            return f"\\text{{arcosh}}({self.arg.to_latex()})"
        return f"\\text{{arcosh}}^{{{self.n}}}({self.arg.to_latex()})"


class AtanhPow(Expr):
    """Potenza di arcotangente iperbolica: atanh^n(x)"""
    
    def __init__(self, arg, n):
        self.arg = arg
        self.n = n
    
    def _get_numeric_n(self):
        if isinstance(self.n, (int, float)):
            return self.n
        elif isinstance(self.n, Constant):
            return self.n.value
        return None
    
    def simplify(self):
        arg = self.arg.simplify()
        n_val = self._get_numeric_n()
        
        if n_val is None:
            return AtanhPow(arg, self.n)
        
        if abs(n_val) < 1e-10:
            return Constant(1)
        if abs(n_val - 1) < 1e-10:
            return Atanh(arg)
        
        return AtanhPow(arg, self.n)
    
    def evaluate(self, subs):
        n_val = self._get_numeric_n()
        return math.atanh(self.arg.evaluate(subs)) ** n_val
    
    def diff(self, var):
        n_val = self._get_numeric_n()
        
        if abs(n_val) < 1e-10:
            return Constant(0)
        
        atanh_pow_n_minus_1 = AtanhPow(self.arg, n_val - 1) if abs(n_val - 1) > 1e-10 else Constant(1)
        result = Mul(
            Mul(Constant(n_val), atanh_pow_n_minus_1),
            Div(self.arg.diff(var), Sub(Constant(1), Pow(self.arg, Constant(2))))
        )
        return result
    
    def to_latex(self):
        n_val = self._get_numeric_n()
        if n_val is not None and abs(n_val - 1) < 1e-10:
            return f"\\text{{artanh}}({self.arg.to_latex()})"
        return f"\\text{{artanh}}^{{{self.n}}}({self.arg.to_latex()})"


# =============================================================================
# 7. POTENZE DI FUNZIONI IPERBOLICHE RECIPROCHE INVERSE
# =============================================================================

class AsechPow(Expr):
    """Potenza di arcosecante iperbolica: asech^n(x)"""
    
    def __init__(self, arg, n):
        self.arg = arg
        self.n = n
    
    def _get_numeric_n(self):
        if isinstance(self.n, (int, float)):
            return self.n
        elif isinstance(self.n, Constant):
            return self.n.value
        return None
    
    def simplify(self):
        arg = self.arg.simplify()
        n_val = self._get_numeric_n()
        
        if n_val is None:
            return AsechPow(arg, self.n)
        
        if abs(n_val) < 1e-10:
            return Constant(1)
        if abs(n_val - 1) < 1e-10:
            return Asech(arg)
        
        return AsechPow(arg, self.n)
    
    def evaluate(self, subs):
        n_val = self._get_numeric_n()
        val = self.arg.evaluate(subs)
        return math.acosh(1 / val) ** n_val
    
    def diff(self, var):
        n_val = self._get_numeric_n()
        
        if abs(n_val) < 1e-10:
            return Constant(0)
        
        asech_pow_n_minus_1 = AsechPow(self.arg, n_val - 1) if abs(n_val - 1) > 1e-10 else Constant(1)
        
        asech_deriv = Div(
            Mul(Constant(-1), self.arg.diff(var)),
            Mul(self.arg, Sqrt(Sub(Constant(1), Pow(self.arg, Constant(2)))))
        )
        
        result = Mul(Mul(Constant(n_val), asech_pow_n_minus_1), asech_deriv)
        return result
    
    def to_latex(self):
        n_val = self._get_numeric_n()
        if n_val is not None and abs(n_val - 1) < 1e-10:
            return f"\\text{{arsech}}({self.arg.to_latex()})"
        return f"\\text{{arsech}}^{{{self.n}}}({self.arg.to_latex()})"


class AcschPow(Expr):
    """Potenza di arcocosecante iperbolica: acsch^n(x)"""
    
    def __init__(self, arg, n):
        self.arg = arg
        self.n = n
    
    def _get_numeric_n(self):
        if isinstance(self.n, (int, float)):
            return self.n
        elif isinstance(self.n, Constant):
            return self.n.value
        return None
    
    def simplify(self):
        arg = self.arg.simplify()
        n_val = self._get_numeric_n()
        
        if n_val is None:
            return AcschPow(arg, self.n)
        
        if abs(n_val) < 1e-10:
            return Constant(1)
        if abs(n_val - 1) < 1e-10:
            return Acsch(arg)
        
        return AcschPow(arg, self.n)
    
    def evaluate(self, subs):
        n_val = self._get_numeric_n()
        val = self.arg.evaluate(subs)
        return math.asinh(1 / val) ** n_val
    
    def diff(self, var):
        n_val = self._get_numeric_n()
        
        if abs(n_val) < 1e-10:
            return Constant(0)
        
        acsch_pow_n_minus_1 = AcschPow(self.arg, n_val - 1) if abs(n_val - 1) > 1e-10 else Constant(1)
        
        acsch_deriv = Div(
            Mul(Constant(-1), self.arg.diff(var)),
            Mul(Abs(self.arg), Sqrt(Add(Constant(1), Pow(self.arg, Constant(2)))))
        )
        
        result = Mul(Mul(Constant(n_val), acsch_pow_n_minus_1), acsch_deriv)
        return result
    
    def to_latex(self):
        n_val = self._get_numeric_n()
        if n_val is not None and abs(n_val - 1) < 1e-10:
            return f"\\text{{arcsch}}({self.arg.to_latex()})"
        return f"\\text{{arcsch}}^{{{self.n}}}({self.arg.to_latex()})"


class AcothPow(Expr):
    """Potenza di arcocotangente iperbolica: acoth^n(x)"""
    
    def __init__(self, arg, n):
        self.arg = arg
        self.n = n
    
    def _get_numeric_n(self):
        if isinstance(self.n, (int, float)):
            return self.n
        elif isinstance(self.n, Constant):
            return self.n.value
        return None
    
    def simplify(self):
        arg = self.arg.simplify()
        n_val = self._get_numeric_n()
        
        if n_val is None:
            return AcothPow(arg, self.n)
        
        if abs(n_val) < 1e-10:
            return Constant(1)
        if abs(n_val - 1) < 1e-10:
            return Acoth(arg)
        
        return AcothPow(arg, self.n)
    
    def evaluate(self, subs):
        n_val = self._get_numeric_n()
        val = self.arg.evaluate(subs)
        return (0.5 * math.log((val + 1) / (val - 1))) ** n_val
    
    def diff(self, var):
        n_val = self._get_numeric_n()
        
        if abs(n_val) < 1e-10:
            return Constant(0)
        
        acoth_pow_n_minus_1 = AcothPow(self.arg, n_val - 1) if abs(n_val - 1) > 1e-10 else Constant(1)
        
        acoth_deriv = Div(
            self.arg.diff(var),
            Sub(Constant(1), Pow(self.arg, Constant(2)))
        )
        
        result = Mul(Mul(Constant(n_val), acoth_pow_n_minus_1), acoth_deriv)
        return result
    
    def to_latex(self):
        n_val = self._get_numeric_n()
        if n_val is not None and abs(n_val - 1) < 1e-10:
            return f"\\text{{arcoth}}({self.arg.to_latex()})"
        return f"\\text{{arcoth}}^{{{self.n}}}({self.arg.to_latex()})"


# =============================================================================
# 8. FUNZIONI HELPER PER CREARE FACILMENTE LE POTENZE
# =============================================================================

def sin_pow(arg, n):
    if isinstance(n, (int, float)) and n == 0:
        return Constant(1)
    if isinstance(n, (int, float)) and n == 1:
        return Sin(arg)
    return SinPow(arg, n)

def cos_pow(arg, n):
    if isinstance(n, (int, float)) and n == 0:
        return Constant(1)
    if isinstance(n, (int, float)) and n == 1:
        return Cos(arg)
    return CosPow(arg, n)

def tan_pow(arg, n):
    if isinstance(n, (int, float)) and n == 0:
        return Constant(1)
    if isinstance(n, (int, float)) and n == 1:
        return Tan(arg)
    return TanPow(arg, n)

def sec_pow(arg, n):
    if isinstance(n, (int, float)) and n == 0:
        return Constant(1)
    if isinstance(n, (int, float)) and n == 1:
        return Sec(arg)
    return SecPow(arg, n)

def csc_pow(arg, n):
    if isinstance(n, (int, float)) and n == 0:
        return Constant(1)
    if isinstance(n, (int, float)) and n == 1:
        return Csc(arg)
    return CscPow(arg, n)

def cot_pow(arg, n):
    if isinstance(n, (int, float)) and n == 0:
        return Constant(1)
    if isinstance(n, (int, float)) and n == 1:
        return Cot(arg)
    return CotPow(arg, n)

def asin_pow(arg, n):
    if isinstance(n, (int, float)) and n == 0:
        return Constant(1)
    if isinstance(n, (int, float)) and n == 1:
        return Asin(arg)
    return AsinPow(arg, n)

def acos_pow(arg, n):
    if isinstance(n, (int, float)) and n == 0:
        return Constant(1)
    if isinstance(n, (int, float)) and n == 1:
        return Acos(arg)
    return AcosPow(arg, n)

def atan_pow(arg, n):
    if isinstance(n, (int, float)) and n == 0:
        return Constant(1)
    if isinstance(n, (int, float)) and n == 1:
        return Atan(arg)
    return AtanPow(arg, n)

def acot_pow(arg, n):
    if isinstance(n, (int, float)) and n == 0:
        return Constant(1)
    if isinstance(n, (int, float)) and n == 1:
        return Acot(arg)
    return AcotPow(arg, n)

def asec_pow(arg, n):
    if isinstance(n, (int, float)) and n == 0:
        return Constant(1)
    if isinstance(n, (int, float)) and n == 1:
        return Asec(arg)
    return AsecPow(arg, n)

def acsc_pow(arg, n):
    if isinstance(n, (int, float)) and n == 0:
        return Constant(1)
    if isinstance(n, (int, float)) and n == 1:
        return Acsc(arg)
    return AcscPow(arg, n)

def sinh_pow(arg, n):
    if isinstance(n, (int, float)) and n == 0:
        return Constant(1)
    if isinstance(n, (int, float)) and n == 1:
        return Sinh(arg)
    return SinhPow(arg, n)

def cosh_pow(arg, n):
    if isinstance(n, (int, float)) and n == 0:
        return Constant(1)
    if isinstance(n, (int, float)) and n == 1:
        return Cosh(arg)
    return CoshPow(arg, n)

def tanh_pow(arg, n):
    if isinstance(n, (int, float)) and n == 0:
        return Constant(1)
    if isinstance(n, (int, float)) and n == 1:
        return Tanh(arg)
    return TanhPow(arg, n)

def sech_pow(arg, n):
    if isinstance(n, (int, float)) and n == 0:
        return Constant(1)
    if isinstance(n, (int, float)) and n == 1:
        return Sech(arg)
    return SechPow(arg, n)

def csch_pow(arg, n):
    if isinstance(n, (int, float)) and n == 0:
        return Constant(1)
    if isinstance(n, (int, float)) and n == 1:
        return Csch(arg)
    return CschPow(arg, n)

def coth_pow(arg, n):
    if isinstance(n, (int, float)) and n == 0:
        return Constant(1)
    if isinstance(n, (int, float)) and n == 1:
        return Coth(arg)
    return CothPow(arg, n)

def asinh_pow(arg, n):
    if isinstance(n, (int, float)) and n == 0:
        return Constant(1)
    if isinstance(n, (int, float)) and n == 1:
        return Asinh(arg)
    return AsinhPow(arg, n)

def acosh_pow(arg, n):
    if isinstance(n, (int, float)) and n == 0:
        return Constant(1)
    if isinstance(n, (int, float)) and n == 1:
        return Acosh(arg)
    return AcoshPow(arg, n)

def atanh_pow(arg, n):
    if isinstance(n, (int, float)) and n == 0:
        return Constant(1)
    if isinstance(n, (int, float)) and n == 1:
        return Atanh(arg)
    return AtanhPow(arg, n)

def asech_pow(arg, n):
    if isinstance(n, (int, float)) and n == 0:
        return Constant(1)
    if isinstance(n, (int, float)) and n == 1:
        return Asech(arg)
    return AsechPow(arg, n)

def acsch_pow(arg, n):
    if isinstance(n, (int, float)) and n == 0:
        return Constant(1)
    if isinstance(n, (int, float)) and n == 1:
        return Acsch(arg)
    return AcschPow(arg, n)

def acoth_pow(arg, n):
    if isinstance(n, (int, float)) and n == 0:
        return Constant(1)
    if isinstance(n, (int, float)) and n == 1:
        return Acoth(arg)
    return AcothPow(arg, n)


# =============================================================================
# 9. DIZIONARIO COMPLETO E FUNZIONE FACTORY
# =============================================================================

TRIG_POWERS = {
    'sin': sin_pow, 'cos': cos_pow, 'tan': tan_pow,
    'sec': sec_pow, 'csc': csc_pow, 'cot': cot_pow,
    'asin': asin_pow, 'acos': acos_pow, 'atan': atan_pow,
    'acot': acot_pow, 'asec': asec_pow, 'acsc': acsc_pow,
    'sinh': sinh_pow, 'cosh': cosh_pow, 'tanh': tanh_pow,
    'sech': sech_pow, 'csch': csch_pow, 'coth': coth_pow,
    'asinh': asinh_pow, 'acosh': acosh_pow, 'atanh': atanh_pow,
    'asech': asech_pow, 'acsch': acsch_pow, 'acoth': acoth_pow,
}


def create_trig_power(func_name, arg, n):
    """
    Crea una potenza trigonometrica.
    
    Args:
        func_name: nome della funzione ('sin', 'cos', 'tan', 'sec', 'csc', 'cot',
                    'asin', 'acos', 'atan', 'asec', 'acsc', 'acot',
                    'sinh', 'cosh', 'tanh', 'sech', 'csch', 'coth',
                    'asinh', 'acosh', 'atanh', 'asech', 'acsch', 'acoth')
        arg: argomento della funzione
        n: esponente
    
    Returns:
        Espressione della potenza trigonometrica
    """
    if func_name not in TRIG_POWERS:
        raise ValueError(f"Funzione {func_name} non supportata. "
                        f"Supportate: {list(TRIG_POWERS.keys())}")
    return TRIG_POWERS[func_name](arg, n)


# =============================================================================
# 10. TEST
# =============================================================================

if __name__ == "__main__":
    x = Variable("x")
    
    print("=" * 70)
    print("TEST COMPLETO POTENZE TRIGONOMETRICHE")
    print("=" * 70)
    
    test_cases = [
        (sin_pow(x, 2), "sin^2(x)", "d/dx sin^2(x)"),
        (cos_pow(x, 3), "cos^3(x)", "d/dx cos^3(x)"),
        (tan_pow(x, 2), "tan^2(x)", "d/dx tan^2(x)"),
        (sec_pow(x, 2), "sec^2(x)", "d/dx sec^2(x)"),
        (csc_pow(x, 2), "csc^2(x)", "d/dx csc^2(x)"),
        (asin_pow(x, 2), "arcsin^2(x)", "d/dx arcsin^2(x)"),
        (atan_pow(x, 2), "arctan^2(x)", "d/dx arctan^2(x)"),
        (sinh_pow(x, 2), "sinh^2(x)", "d/dx sinh^2(x)"),
        (cosh_pow(x, 2), "cosh^2(x)", "d/dx cosh^2(x)"),
        (asech_pow(x, 2), "asech^2(x)", "d/dx asech^2(x)"),
    ]
    
    for expr, name, deriv_name in test_cases:
        print(f"\n{name} = {expr.to_latex()}")
        print(f"{deriv_name} = {expr.diff('x').simplify().to_latex()}")
    
    print("\n" + "=" * 70)
    print("TEST FACTORY FUNCTION")
    print("=" * 70)
    
    expr1 = create_trig_power('sin', x, 3)
    expr2 = create_trig_power('asech', x, 2)
    print(f"create_trig_power('sin', x, 3) = {expr1.to_latex()}")
    print(f"create_trig_power('asech', x, 2) = {expr2.to_latex()}")
    
    print("\n" + "=" * 70)
    print("Tutte le 24 funzioni trigonometriche con potenze sono state implementate!")
    print("=" * 70)