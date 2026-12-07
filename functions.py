import math
import cmath
import numpy as np
from scipy.special import( 
    factorial, gamma, polygamma, zeta, lambertw, fresnel, erf, erfc, erfi,
)
from expressions import Expr, Constant, Div, Mul, Pow, Add, Sub, Abs, Variable, Pi, Euler, Ln

# =============================================================================
# 1. FUNZIONI GONIOMETRICHE E RECIPROCHE
# =============================================================================

class Sin(Expr):
    def __init__(self, arg): 
        self.arg = arg
    
    def __eq__(self, other):
        return isinstance(other, Sin) and self.arg == other.arg
    
    def evaluate(self, subs): 
        return math.sin(self.arg.evaluate(subs))
    
    def simplify(self):
        arg = self.arg.simplify()
        
        # sin(0) = 0
        if isinstance(arg, Constant) and arg.value == 0:
            return Constant(0)
        
        # sin(π/2) = 1
        if isinstance(arg, Mul) and isinstance(arg.left, Constant) and abs(arg.left.value - 0.5) < 1e-10:
            if arg.right == Pi:
                return Constant(1)
        
        # sin(π) = 0
        if arg == Pi:
            return Constant(0)
        
        # sin(-x) = -sin(x)
        if isinstance(arg, Mul) and isinstance(arg.left, Constant) and arg.left.value == -1:
            return Mul(Constant(-1), Sin(arg.right))
        
        # sin(π - x) = sin(x)
        if isinstance(arg, Sub) and arg.left == Pi:
            return Sin(arg.right)
        
        return Sin(arg)
    
    def diff(self, var): 
        return Mul(Cos(self.arg), self.arg.diff(var))
    
    def diff_with_steps(self, var):
        arg_res, arg_steps = self.arg.diff_with_steps(var)
        step = f"Derivata di seno: \\frac{{d}}{{d{var}}}\\sin(u) = \\cos(u) \\cdot u'"
        return Mul(Cos(self.arg), arg_res), arg_steps + [step]
    
    def integrate(self, var):
        from expressions import _integrate_trig_linear
        return _integrate_trig_linear(self, var, is_sin=True)
    
    def to_latex(self): 
        return f"\\sin({self.arg.to_latex()})"

class Cos(Expr):
    def __init__(self, arg): 
        self.arg = arg
    
    def __eq__(self, other):
        return isinstance(other, Cos) and self.arg == other.arg
    
    def evaluate(self, subs): 
        return math.cos(self.arg.evaluate(subs))
    
    def simplify(self):
        arg = self.arg.simplify()
        
        # cos(0) = 1
        if isinstance(arg, Constant) and arg.value == 0:
            return Constant(1)
        
        # cos(π/2) = 0
        if isinstance(arg, Mul) and isinstance(arg.left, Constant) and abs(arg.left.value - 0.5) < 1e-10:
            if arg.right == Pi:
                return Constant(0)
        
        # cos(π) = -1
        if arg == Pi:
            return Constant(-1)
        
        # cos(-x) = cos(x)
        if isinstance(arg, Mul) and isinstance(arg.left, Constant) and arg.left.value == -1:
            return Cos(arg.right)
        
        # cos(π - x) = -cos(x)
        if isinstance(arg, Sub) and arg.left == Pi:
            return Mul(Constant(-1), Cos(arg.right))
        
        return Cos(arg)
    
    def diff(self, var): 
        return Mul(Constant(-1), Mul(Sin(self.arg), self.arg.diff(var)))
    
    def diff_with_steps(self, var):
        arg_res, arg_steps = self.arg.diff_with_steps(var)
        step = f"Derivata di coseno: \\frac{{d}}{{d{var}}}\\cos(u) = -\\sin(u) \\cdot u'"
        return Mul(Constant(-1), Mul(Sin(self.arg), arg_res)), arg_steps + [step]
    
    def integrate(self, var):
        from expressions import _integrate_trig_linear
        return _integrate_trig_linear(self, var, is_sin=False)
    
    def to_latex(self): 
        return f"\\cos({self.arg.to_latex()})"

class Tan(Expr):
    def __init__(self, arg): 
        self.arg = arg
    
    def __eq__(self, other):
        return isinstance(other, Tan) and self.arg == other.arg
    
    def evaluate(self, subs): 
        return math.tan(self.arg.evaluate(subs))
    
    def simplify(self):
        arg = self.arg.simplify()
        
        # tan(0) = 0
        if isinstance(arg, Constant) and arg.value == 0:
            return Constant(0)
        
        # tan(-x) = -tan(x)
        if isinstance(arg, Mul) and isinstance(arg.left, Constant) and arg.left.value == -1:
            return Mul(Constant(-1), Tan(arg.right))
        
        return Tan(arg)
    
    def diff(self, var): 
        return Mul(Pow(Sec(self.arg), Constant(2)), self.arg.diff(var))
    
    def diff_with_steps(self, var):
        arg_res, arg_steps = self.arg.diff_with_steps(var)
        step = f"Derivata di tangente: \\frac{{d}}{{d{var}}}\\tan(u) = \\sec^2(u) \\cdot u'"
        return Mul(Pow(Sec(self.arg), Constant(2)), arg_res), arg_steps + [step]
    
    def to_latex(self): 
        return f"\\tan({self.arg.to_latex()})"

class Cot(Expr):
    def __init__(self, arg): 
        self.arg = arg
    
    def __eq__(self, other):
        return isinstance(other, Cot) and self.arg == other.arg
    
    def evaluate(self, subs): 
        return 1 / math.tan(self.arg.evaluate(subs))
    
    def simplify(self):
        arg = self.arg.simplify()
        
        # cot(0) non è definito, ma evitiamo semplificazioni problematiche
        
        # cot(-x) = -cot(x)
        if isinstance(arg, Mul) and isinstance(arg.left, Constant) and arg.left.value == -1:
            return Mul(Constant(-1), Cot(arg.right))
        
        return Cot(arg)
    
    def diff(self, var): 
        return Mul(Constant(-1), Mul(Pow(Csc(self.arg), Constant(2)), self.arg.diff(var)))
    
    def diff_with_steps(self, var):
        arg_res, arg_steps = self.arg.diff_with_steps(var)
        step = f"Derivata di cotangente: \\frac{{d}}{{d{var}}}\\cot(u) = -\\csc^2(u) \\cdot u'"
        return Mul(Constant(-1), Mul(Pow(Csc(self.arg), Constant(2)), arg_res)), arg_steps + [step]
    
    def to_latex(self): 
        return f"\\cot({self.arg.to_latex()})"

class Sec(Expr):
    def __init__(self, arg): 
        self.arg = arg
    
    def __eq__(self, other):
        return isinstance(other, Sec) and self.arg == other.arg
    
    def evaluate(self, subs): 
        return 1 / math.cos(self.arg.evaluate(subs))
    
    def simplify(self):
        arg = self.arg.simplify()
        
        # sec(0) = 1
        if isinstance(arg, Constant) and arg.value == 0:
            return Constant(1)
        
        # sec(-x) = sec(x)
        if isinstance(arg, Mul) and isinstance(arg.left, Constant) and arg.left.value == -1:
            return Sec(arg.right)
        
        return Sec(arg)
    
    def diff(self, var): 
        return Mul(Mul(Sec(self.arg), Tan(self.arg)), self.arg.diff(var))
    
    def diff_with_steps(self, var):
        arg_res, arg_steps = self.arg.diff_with_steps(var)
        step = f"Derivata di secante: \\frac{{d}}{{d{var}}}\\sec(u) = \\sec(u)\\tan(u) \\cdot u'"
        return Mul(Mul(Sec(self.arg), Tan(self.arg)), arg_res), arg_steps + [step]
    
    def to_latex(self): 
        return f"\\sec({self.arg.to_latex()})"

class Csc(Expr):
    def __init__(self, arg): 
        self.arg = arg
    
    def __eq__(self, other):
        return isinstance(other, Csc) and self.arg == other.arg
    
    def evaluate(self, subs): 
        return 1 / math.sin(self.arg.evaluate(subs))
    
    def simplify(self):
        arg = self.arg.simplify()
        
        # csc(π/2) = 1
        if isinstance(arg, Mul) and isinstance(arg.left, Constant) and abs(arg.left.value - 0.5) < 1e-10:
            if arg.right == Pi:
                return Constant(1)
        
        # csc(-x) = -csc(x)
        if isinstance(arg, Mul) and isinstance(arg.left, Constant) and arg.left.value == -1:
            return Mul(Constant(-1), Csc(arg.right))
        
        return Csc(arg)
    
    def diff(self, var): 
        return Mul(Constant(-1), Mul(Mul(Csc(self.arg), Cot(self.arg)), self.arg.diff(var)))
    
    def diff_with_steps(self, var):
        arg_res, arg_steps = self.arg.diff_with_steps(var)
        step = f"Derivata di cosecante: \\frac{{d}}{{d{var}}}\\csc(u) = -\\csc(u)\\cot(u) \\cdot u'"
        return Mul(Constant(-1), Mul(Mul(Csc(self.arg), Cot(self.arg)), arg_res)), arg_steps + [step]
    
    def to_latex(self): 
        return f"\\csc({self.arg.to_latex()})"

# =============================================================================
# 2. FUNZIONI GONIOMETRICHE INVERSE E RECIPROCHE INVERSE
# =============================================================================

class Asin(Expr):
    def __init__(self, arg): 
        self.arg = arg
    
    def __eq__(self, other):
        return isinstance(other, Asin) and self.arg == other.arg
    
    def evaluate(self, subs): 
        return math.asin(self.arg.evaluate(subs))
    
    def simplify(self):
        arg = self.arg.simplify()
        
        # arcsin(0) = 0
        if isinstance(arg, Constant) and arg.value == 0:
            return Constant(0)
        
        # arcsin(1) = π/2
        if isinstance(arg, Constant) and abs(arg.value - 1) < 1e-10:
            return Div(Pi, Constant(2))
        
        # arcsin(-x) = -arcsin(x)
        if isinstance(arg, Mul) and isinstance(arg.left, Constant) and arg.left.value == -1:
            return Mul(Constant(-1), Asin(arg.right))
        
        return Asin(arg)
    
    def diff(self, var): 
        return Div(self.arg.diff(var), Sqrt(Sub(Constant(1), Pow(self.arg, Constant(2)))))
    
    def diff_with_steps(self, var):
        arg_res, arg_steps = self.arg.diff_with_steps(var)
        step = f"Derivata di arcoseno: \\frac{{d}}{{d{var}}}\\arcsin(u) = \\frac{{u'}}{{\\sqrt{{1-u^2}}}}"
        return Div(arg_res, Sqrt(Sub(Constant(1), Pow(self.arg, Constant(2))))), arg_steps + [step]
    
    def to_latex(self): 
        return f"\\arcsin({self.arg.to_latex()})"

class Acos(Expr):
    def __init__(self, arg): 
        self.arg = arg
    
    def __eq__(self, other):
        return isinstance(other, Acos) and self.arg == other.arg
    
    def evaluate(self, subs): 
        return math.acos(self.arg.evaluate(subs))
    
    def simplify(self):
        arg = self.arg.simplify()
        
        # arccos(1) = 0
        if isinstance(arg, Constant) and abs(arg.value - 1) < 1e-10:
            return Constant(0)
        
        # arccos(0) = π/2
        if isinstance(arg, Constant) and arg.value == 0:
            return Div(Pi, Constant(2))
        
        # arccos(-x) = π - arccos(x)
        if isinstance(arg, Mul) and isinstance(arg.left, Constant) and arg.left.value == -1:
            return Sub(Pi, Acos(arg.right))
        
        return Acos(arg)
    
    def diff(self, var): 
        return Mul(Constant(-1), Div(self.arg.diff(var), Sqrt(Sub(Constant(1), Pow(self.arg, Constant(2))))))
    
    def diff_with_steps(self, var):
        arg_res, arg_steps = self.arg.diff_with_steps(var)
        step = f"Derivata di arcocoseno: \\frac{{d}}{{d{var}}}\\arccos(u) = -\\frac{{u'}}{{\\sqrt{{1-u^2}}}}"
        return Mul(Constant(-1), Div(arg_res, Sqrt(Sub(Constant(1), Pow(self.arg, Constant(2)))))), arg_steps + [step]
    
    def to_latex(self): 
        return f"\\arccos({self.arg.to_latex()})"

class Atan(Expr):
    def __init__(self, arg): 
        self.arg = arg
    
    def __eq__(self, other):
        return isinstance(other, Atan) and self.arg == other.arg
    
    def evaluate(self, subs): 
        return math.atan(self.arg.evaluate(subs))
    
    def simplify(self):
        arg = self.arg.simplify()
        
        # arctan(0) = 0
        if isinstance(arg, Constant) and arg.value == 0:
            return Constant(0)
        
        # arctan(1) = π/4
        if isinstance(arg, Constant) and abs(arg.value - 1) < 1e-10:
            return Div(Pi, Constant(4))
        
        # arctan(-x) = -arctan(x)
        if isinstance(arg, Mul) and isinstance(arg.left, Constant) and arg.left.value == -1:
            return Mul(Constant(-1), Atan(arg.right))
        
        return Atan(arg)
    
    def diff(self, var): 
        return Div(self.arg.diff(var), Add(Constant(1), Pow(self.arg, Constant(2))))
    
    def diff_with_steps(self, var):
        arg_res, arg_steps = self.arg.diff_with_steps(var)
        step = f"Derivata di arcotangente: \\frac{{d}}{{d{var}}}\\arctan(u) = \\frac{{u'}}{{1+u^2}}"
        return Div(arg_res, Add(Constant(1), Pow(self.arg, Constant(2)))), arg_steps + [step]
    
    def to_latex(self): 
        return f"\\arctan({self.arg.to_latex()})"

class Acot(Expr):
    def __init__(self, arg): 
        self.arg = arg
    
    def __eq__(self, other):
        return isinstance(other, Acot) and self.arg == other.arg
    
    def evaluate(self, subs): 
        return math.atan(1 / self.arg.evaluate(subs))
    
    def simplify(self):
        arg = self.arg.simplify()
        
        # arccot(1) = π/4
        if isinstance(arg, Constant) and abs(arg.value - 1) < 1e-10:
            return Div(Pi, Constant(4))
        
        # arccot(-x) = π - arccot(x)
        if isinstance(arg, Mul) and isinstance(arg.left, Constant) and arg.left.value == -1:
            return Sub(Pi, Acot(arg.right))
        
        return Acot(arg)
    
    def diff(self, var): 
        return Mul(Constant(-1), Div(self.arg.diff(var), Add(Constant(1), Pow(self.arg, Constant(2)))))
    
    def diff_with_steps(self, var):
        arg_res, arg_steps = self.arg.diff_with_steps(var)
        step = f"Derivata di arcocotangente: \\frac{{d}}{{d{var}}}\\arccot(u) = -\\frac{{u'}}{{1+u^2}}"
        return Mul(Constant(-1), Div(arg_res, Add(Constant(1), Pow(self.arg, Constant(2))))), arg_steps + [step]
    
    def to_latex(self): 
        return f"\\text{{arccot}}({self.arg.to_latex()})"

class Acsc(Expr):
    def __init__(self, arg): 
        self.arg = arg
    
    def __eq__(self, other):
        return isinstance(other, Acsc) and self.arg == other.arg
    
    def evaluate(self, subs): 
        return math.asin(1 / self.arg.evaluate(subs))
    
    def simplify(self):
        arg = self.arg.simplify()
        
        # arccsc(1) = π/2
        if isinstance(arg, Constant) and abs(arg.value - 1) < 1e-10:
            return Div(Pi, Constant(2))
        
        # arccsc(-x) = -arccsc(x)
        if isinstance(arg, Mul) and isinstance(arg.left, Constant) and arg.left.value == -1:
            return Mul(Constant(-1), Acsc(arg.right))
        
        return Acsc(arg)
    
    def diff(self, var): 
        den = Mul(Abs(self.arg), Sqrt(Sub(Pow(self.arg, Constant(2)), Constant(1))))
        return Div(self.arg.diff(var), den)
    
    def diff_with_steps(self, var):
        arg_res, arg_steps = self.arg.diff_with_steps(var)
        step = f"Derivata di arcocosecante: \\frac{{d}}{{d{var}}}\\arccsc(u) = \\frac{{u'}}{{|u|\\sqrt{{u^2-1}}}}"
        den = Mul(Abs(self.arg), Sqrt(Sub(Pow(self.arg, Constant(2)), Constant(1))))
        return Div(arg_res, den), arg_steps + [step]
    
    def to_latex(self): 
        return f"\\text{{arccsc}}({self.arg.to_latex()})"

class Asec(Expr):
    def __init__(self, arg): 
        self.arg = arg
    
    def __eq__(self, other):
        return isinstance(other, Asec) and self.arg == other.arg
    
    def evaluate(self, subs): 
        return math.acos(1 / self.arg.evaluate(subs))
    
    def simplify(self):
        arg = self.arg.simplify()
        
        # arcsec(1) = 0
        if isinstance(arg, Constant) and abs(arg.value - 1) < 1e-10:
            return Constant(0)
        
        # arcsec(-x) = π - arcsec(x)
        if isinstance(arg, Mul) and isinstance(arg.left, Constant) and arg.left.value == -1:
            return Sub(Pi, Asec(arg.right))
        
        return Asec(arg)
    
    def diff(self, var): 
        den = Mul(Abs(self.arg), Sqrt(Sub(Pow(self.arg, Constant(2)), Constant(1))))
        return Div(self.arg.diff(var), den)
    
    def diff_with_steps(self, var):
        arg_res, arg_steps = self.arg.diff_with_steps(var)
        step = f"Derivata di arcosecante: \\frac{{d}}{{d{var}}}\\arcsec(u) = \\frac{{u'}}{{|u|\\sqrt{{u^2-1}}}}"
        den = Mul(Abs(self.arg), Sqrt(Sub(Pow(self.arg, Constant(2)), Constant(1))))
        return Div(arg_res, den), arg_steps + [step]
    
    def to_latex(self): 
        return f"\\text{{arcsec}}({self.arg.to_latex()})"

# =============================================================================
# 3. FUNZIONI IPERBOLICHE E RECIPROCHE
# =============================================================================

class Sinh(Expr):
    def __init__(self, arg): 
        self.arg = arg
    
    def __eq__(self, other):
        return isinstance(other, Sinh) and self.arg == other.arg
    
    def evaluate(self, subs): 
        return math.sinh(self.arg.evaluate(subs))
    
    def simplify(self):
        arg = self.arg.simplify()
        
        # sinh(0) = 0
        if isinstance(arg, Constant) and arg.value == 0:
            return Constant(0)
        
        # sinh(-x) = -sinh(x)
        if isinstance(arg, Mul) and isinstance(arg.left, Constant) and arg.left.value == -1:
            return Mul(Constant(-1), Sinh(arg.right))
        
        return Sinh(arg)
    
    def diff(self, var): 
        return Mul(Cosh(self.arg), self.arg.diff(var))
    
    def diff_with_steps(self, var):
        arg_res, arg_steps = self.arg.diff_with_steps(var)
        step = f"Derivata di seno iperbolico: \\frac{{d}}{{d{var}}}\\sinh(u) = \\cosh(u) \\cdot u'"
        return Mul(Cosh(self.arg), arg_res), arg_steps + [step]
    
    def to_latex(self): 
        return f"\\sinh({self.arg.to_latex()})"

class Cosh(Expr):
    def __init__(self, arg): 
        self.arg = arg
    
    def __eq__(self, other):
        return isinstance(other, Cosh) and self.arg == other.arg
    
    def evaluate(self, subs): 
        return math.cosh(self.arg.evaluate(subs))
    
    def simplify(self):
        arg = self.arg.simplify()
        
        # cosh(0) = 1
        if isinstance(arg, Constant) and arg.value == 0:
            return Constant(1)
        
        # cosh(-x) = cosh(x)
        if isinstance(arg, Mul) and isinstance(arg.left, Constant) and arg.left.value == -1:
            return Cosh(arg.right)
        
        return Cosh(arg)
    
    def diff(self, var): 
        return Mul(Sinh(self.arg), self.arg.diff(var))
    
    def diff_with_steps(self, var):
        arg_res, arg_steps = self.arg.diff_with_steps(var)
        step = f"Derivata di coseno iperbolico: \\frac{{d}}{{d{var}}}\\cosh(u) = \\sinh(u) \\cdot u'"
        return Mul(Sinh(self.arg), arg_res), arg_steps + [step]
    
    def to_latex(self): 
        return f"\\cosh({self.arg.to_latex()})"

class Tanh(Expr):
    def __init__(self, arg): 
        self.arg = arg
    
    def __eq__(self, other):
        return isinstance(other, Tanh) and self.arg == other.arg
    
    def evaluate(self, subs): 
        return math.tanh(self.arg.evaluate(subs))
    
    def simplify(self):
        arg = self.arg.simplify()
        
        # tanh(0) = 0
        if isinstance(arg, Constant) and arg.value == 0:
            return Constant(0)
        
        # tanh(-x) = -tanh(x)
        if isinstance(arg, Mul) and isinstance(arg.left, Constant) and arg.left.value == -1:
            return Mul(Constant(-1), Tanh(arg.right))
        
        return Tanh(arg)
    
    def diff(self, var): 
        return Mul(Sub(Constant(1), Pow(Tanh(self.arg), Constant(2))), self.arg.diff(var))
    
    def diff_with_steps(self, var):
        arg_res, arg_steps = self.arg.diff_with_steps(var)
        step = f"Derivata di tangente iperbolica: \\frac{{d}}{{d{var}}}\\tanh(u) = (1-\\tanh^2(u)) \\cdot u'"
        return Mul(Sub(Constant(1), Pow(Tanh(self.arg), Constant(2))), arg_res), arg_steps + [step]
    
    def to_latex(self): 
        return f"\\tanh({self.arg.to_latex()})"

class Coth(Expr):
    def __init__(self, arg): 
        self.arg = arg
    
    def __eq__(self, other):
        return isinstance(other, Coth) and self.arg == other.arg
    
    def evaluate(self, subs): 
        return 1 / math.tanh(self.arg.evaluate(subs))
    
    def simplify(self):
        arg = self.arg.simplify()
        
        # coth(-x) = -coth(x)
        if isinstance(arg, Mul) and isinstance(arg.left, Constant) and arg.left.value == -1:
            return Mul(Constant(-1), Coth(arg.right))
        
        return Coth(arg)
    
    def diff(self, var): 
        return Mul(Constant(-1), Mul(Pow(Csch(self.arg), Constant(2)), self.arg.diff(var)))
    
    def diff_with_steps(self, var):
        arg_res, arg_steps = self.arg.diff_with_steps(var)
        step = f"Derivata di cotangente iperbolica: \\frac{{d}}{{d{var}}}\\coth(u) = -\\csch^2(u) \\cdot u'"
        return Mul(Constant(-1), Mul(Pow(Csch(self.arg), Constant(2)), arg_res)), arg_steps + [step]
    
    def to_latex(self): 
        return f"\\coth({self.arg.to_latex()})"

class Sech(Expr):
    def __init__(self, arg): 
        self.arg = arg
    
    def __eq__(self, other):
        return isinstance(other, Sech) and self.arg == other.arg
    
    def evaluate(self, subs): 
        return 1 / math.cosh(self.arg.evaluate(subs))
    
    def simplify(self):
        arg = self.arg.simplify()
        
        # sech(0) = 1
        if isinstance(arg, Constant) and arg.value == 0:
            return Constant(1)
        
        # sech(-x) = sech(x)
        if isinstance(arg, Mul) and isinstance(arg.left, Constant) and arg.left.value == -1:
            return Sech(arg.right)
        
        return Sech(arg)
    
    def diff(self, var): 
        return Mul(Constant(-1), Mul(Mul(Sech(self.arg), Tanh(self.arg)), self.arg.diff(var)))
    
    def diff_with_steps(self, var):
        arg_res, arg_steps = self.arg.diff_with_steps(var)
        step = f"Derivata di secante iperbolica: \\frac{{d}}{{d{var}}}\\text{{sech}}(u) = -\\text{{sech}}(u)\\tanh(u) \\cdot u'"
        return Mul(Constant(-1), Mul(Mul(Sech(self.arg), Tanh(self.arg)), arg_res)), arg_steps + [step]
    
    def to_latex(self): 
        return f"\\text{{sech}}({self.arg.to_latex()})"

class Csch(Expr):
    def __init__(self, arg): 
        self.arg = arg
    
    def __eq__(self, other):
        return isinstance(other, Csch) and self.arg == other.arg
    
    def evaluate(self, subs): 
        return 1 / math.sinh(self.arg.evaluate(subs))
    
    def simplify(self):
        arg = self.arg.simplify()
        
        # csch(-x) = -csch(x)
        if isinstance(arg, Mul) and isinstance(arg.left, Constant) and arg.left.value == -1:
            return Mul(Constant(-1), Csch(arg.right))
        
        return Csch(arg)
    
    def diff(self, var): 
        return Mul(Constant(-1), Mul(Mul(Csch(self.arg), Coth(self.arg)), self.arg.diff(var)))
    
    def diff_with_steps(self, var):
        arg_res, arg_steps = self.arg.diff_with_steps(var)
        step = f"Derivata di cosecante iperbolica: \\frac{{d}}{{d{var}}}\\text{{csch}}(u) = -\\text{{csch}}(u)\\coth(u) \\cdot u'"
        return Mul(Constant(-1), Mul(Mul(Csch(self.arg), Coth(self.arg)), arg_res)), arg_steps + [step]
    
    def to_latex(self): 
        return f"\\text{{csch}}({self.arg.to_latex()})"

# =============================================================================
# 4. FUNZIONI IPERBOLICHE INVERSE E RECIPROCHE INVERSE
# =============================================================================

class Asinh(Expr):
    def __init__(self, arg): 
        self.arg = arg
    
    def __eq__(self, other):
        return isinstance(other, Asinh) and self.arg == other.arg
    
    def evaluate(self, subs): 
        return math.asinh(self.arg.evaluate(subs))
    
    def simplify(self):
        arg = self.arg.simplify()
        
        # asinh(0) = 0
        if isinstance(arg, Constant) and arg.value == 0:
            return Constant(0)
        
        # asinh(-x) = -asinh(x)
        if isinstance(arg, Mul) and isinstance(arg.left, Constant) and arg.left.value == -1:
            return Mul(Constant(-1), Asinh(arg.right))
        
        return Asinh(arg)
    
    def diff(self, var): 
        return Div(self.arg.diff(var), Sqrt(Add(Pow(self.arg, Constant(2)), Constant(1))))
    
    def diff_with_steps(self, var):
        arg_res, arg_steps = self.arg.diff_with_steps(var)
        step = f"Derivata di arcoseno iperbolico: \\frac{{d}}{{d{var}}}\\text{{arsinh}}(u) = \\frac{{u'}}{{\\sqrt{{u^2+1}}}}"
        return Div(arg_res, Sqrt(Add(Pow(self.arg, Constant(2)), Constant(1)))), arg_steps + [step]
    
    def to_latex(self): 
        return f"\\text{{arsinh}}({self.arg.to_latex()})"

class Acosh(Expr):
    def __init__(self, arg): 
        self.arg = arg
    
    def __eq__(self, other):
        return isinstance(other, Acosh) and self.arg == other.arg
    
    def evaluate(self, subs): 
        return math.acosh(self.arg.evaluate(subs))
    
    def simplify(self):
        arg = self.arg.simplify()
        
        # acosh(1) = 0
        if isinstance(arg, Constant) and abs(arg.value - 1) < 1e-10:
            return Constant(0)
        
        return Acosh(arg)
    
    def diff(self, var): 
        return Div(self.arg.diff(var), Sqrt(Sub(Pow(self.arg, Constant(2)), Constant(1))))
    
    def diff_with_steps(self, var):
        arg_res, arg_steps = self.arg.diff_with_steps(var)
        step = f"Derivata di arcocoseno iperbolico: \\frac{{d}}{{d{var}}}\\text{{arcosh}}(u) = \\frac{{u'}}{{\\sqrt{{u^2-1}}}}"
        return Div(arg_res, Sqrt(Sub(Pow(self.arg, Constant(2)), Constant(1)))), arg_steps + [step]
    
    def to_latex(self): 
        return f"\\text{{arcosh}}({self.arg.to_latex()})"

class Atanh(Expr):
    def __init__(self, arg): 
        self.arg = arg
    
    def __eq__(self, other):
        return isinstance(other, Atanh) and self.arg == other.arg
    
    def evaluate(self, subs): 
        return math.atanh(self.arg.evaluate(subs))
    
    def simplify(self):
        arg = self.arg.simplify()
        
        # atanh(0) = 0
        if isinstance(arg, Constant) and arg.value == 0:
            return Constant(0)
        
        # atanh(-x) = -atanh(x)
        if isinstance(arg, Mul) and isinstance(arg.left, Constant) and arg.left.value == -1:
            return Mul(Constant(-1), Atanh(arg.right))
        
        return Atanh(arg)
    
    def diff(self, var): 
        return Div(self.arg.diff(var), Sub(Constant(1), Pow(self.arg, Constant(2))))
    
    def diff_with_steps(self, var):
        arg_res, arg_steps = self.arg.diff_with_steps(var)
        step = f"Derivata di arcotangente iperbolica: \\frac{{d}}{{d{var}}}\\text{{artanh}}(u) = \\frac{{u'}}{{1-u^2}}"
        return Div(arg_res, Sub(Constant(1), Pow(self.arg, Constant(2)))), arg_steps + [step]
    
    def to_latex(self): 
        return f"\\text{{artanh}}({self.arg.to_latex()})"

class Acsch(Expr):
    def __init__(self, arg): 
        self.arg = arg
    
    def __eq__(self, other):
        return isinstance(other, Acsch) and self.arg == other.arg
    
    def evaluate(self, subs): 
        return math.asinh(1 / self.arg.evaluate(subs))
    
    def simplify(self):
        arg = self.arg.simplify()
        
        # acsch(-x) = -acsch(x)
        if isinstance(arg, Mul) and isinstance(arg.left, Constant) and arg.left.value == -1:
            return Mul(Constant(-1), Acsch(arg.right))
        
        return Acsch(arg)
    
    def diff(self, var): 
        den = Mul(Abs(self.arg), Sqrt(Add(Constant(1), Pow(self.arg, Constant(-2)))))
        return Div(self.arg.diff(var), den)
    
    def diff_with_steps(self, var):
        arg_res, arg_steps = self.arg.diff_with_steps(var)
        step = f"Derivata di arcocosecante iperbolica: \\frac{{d}}{{d{var}}}\\text{{arcsch}}(u) = \\frac{{u'}}{{|u|\\sqrt{{1+1/u^2}}}}"
        den = Mul(Abs(self.arg), Sqrt(Add(Constant(1), Pow(self.arg, Constant(-2)))))
        return Div(arg_res, den), arg_steps + [step]
    
    def to_latex(self): 
        return f"\\text{{arcsch}}({self.arg.to_latex()})"

class Asech(Expr):
    def __init__(self, arg): 
        self.arg = arg
    
    def __eq__(self, other):
        return isinstance(other, Asech) and self.arg == other.arg
    
    def evaluate(self, subs): 
        return math.acosh(1 / self.arg.evaluate(subs))
    
    def simplify(self):
        arg = self.arg.simplify()
        
        # asech(1) = 0
        if isinstance(arg, Constant) and abs(arg.value - 1) < 1e-10:
            return Constant(0)
        
        return Asech(arg)
    
    def diff(self, var): 
        den = Mul(Abs(self.arg), Sqrt(Sub(Constant(1), Pow(self.arg, Constant(-2)))))
        return Div(self.arg.diff(var), den)
    
    def diff_with_steps(self, var):
        arg_res, arg_steps = self.arg.diff_with_steps(var)
        step = f"Derivata di arcosecante iperbolica: \\frac{{d}}{{d{var}}}\\text{{arsech}}(u) = \\frac{{u'}}{{|u|\\sqrt{{1/u^2-1}}}}"
        den = Mul(Abs(self.arg), Sqrt(Sub(Constant(1), Pow(self.arg, Constant(-2)))))
        return Div(arg_res, den), arg_steps + [step]
    
    def to_latex(self): 
        return f"\\text{{arsech}}({self.arg.to_latex()})"

class Acoth(Expr):
    def __init__(self, arg): 
        self.arg = arg
    
    def __eq__(self, other):
        return isinstance(other, Acoth) and self.arg == other.arg
    
    def evaluate(self, subs): 
        return 0.5 * math.log((self.arg.evaluate(subs) + 1) / (self.arg.evaluate(subs) - 1))
    
    def simplify(self):
        arg = self.arg.simplify()
        
        # acoth(-x) = -acoth(x)
        if isinstance(arg, Mul) and isinstance(arg.left, Constant) and arg.left.value == -1:
            return Mul(Constant(-1), Acoth(arg.right))
        
        return Acoth(arg)
    
    def diff(self, var): 
        return Div(self.arg.diff(var), Sub(Constant(1), Pow(self.arg, Constant(2))))
    
    def diff_with_steps(self, var):
        arg_res, arg_steps = self.arg.diff_with_steps(var)
        step = f"Derivata di arcocotangente iperbolica: \\frac{{d}}{{d{var}}}\\text{{arcoth}}(u) = \\frac{{u'}}{{1-u^2}}"
        return Div(arg_res, Sub(Constant(1), Pow(self.arg, Constant(2)))), arg_steps + [step]
    
    def to_latex(self): 
        return f"\\text{{arcoth}}({self.arg.to_latex()})"

# =============================================================================
# 5. ESPONENZIALI, LOGARITMI E RADICI
# =============================================================================

class Exp(Expr):
    def __init__(self, arg):
        self.arg = arg
    def __eq__(self, other):
        return isinstance(other, Exp) and self.arg == other.arg
    def evaluate(self, subs):
        import math
        arg = self.arg.evaluate(subs)
        try:
            return math.e ** arg
        except OverflowError:
            return float('inf')
    
    def simplify(self):
        arg = self.arg.simplify()
        
        # e^0 = 1
        if isinstance(arg, Constant) and arg.value == 0:
            return Constant(1)
        
        # e^1 = e
        if isinstance(arg, Constant) and abs(arg.value - 1) < 1e-10:
            return Euler
        
        return Exp(arg)
    
    def diff(self, var): 
        return Mul(self, self.arg.diff(var))
    
    def diff_with_steps(self, var):
        arg_res, arg_steps = self.arg.diff_with_steps(var)
        step = f"Derivata di esponenziale: \\frac{{d}}{{d{var}}}e^{{u}} = e^{{u}} \\cdot u'"
        return Mul(self, arg_res), arg_steps + [step]
    
    def integrate(self, var):
        # ∫ e^(ax) dx = e^(ax)/a
        if isinstance(self.arg, Mul) and isinstance(self.arg.left, Constant) and isinstance(self.arg.right, Variable):
            a = self.arg.left.value
            return Div(self, Constant(a))
        return self
    
    def to_latex(self): 
        return f"e^{{{self.arg.to_latex()}}}"

class Ln(Expr):
    def __init__(self, arg): 
        self.arg = arg
    
    def __eq__(self, other):
        return isinstance(other, Ln) and self.arg == other.arg
    
    def evaluate(self, subs): 
        val = self.arg.evaluate(subs)
        # Gestione di numeri complessi
        if isinstance(val, complex):
            return cmath.log(val)
        return math.log(val) if val > 0 else float('nan')
    
    def simplify(self):
        arg = self.arg.simplify()
        
        # ln(1) = 0
        if isinstance(arg, Constant) and abs(arg.value - 1) < 1e-10:
            return Constant(0)
        
        # ln(e) = 1
        if arg == E:
            return Constant(1)
        
        # ln(e^x) = x
        if isinstance(arg, Exp):
            return arg.arg
        
        return Ln(arg)
    
    def diff(self, var): 
        return Div(self.arg.diff(var), self.arg)
    
    def diff_with_steps(self, var):
        arg_res, arg_steps = self.arg.diff_with_steps(var)
        step = f"Derivata di logaritmo naturale: \\frac{{d}}{{d{var}}}\\ln(u) = \\frac{{u'}}{{u}}"
        return Div(arg_res, self.arg), arg_steps + [step]
    
    def integrate(self, var): 
        # ∫ ln(x) dx = x ln(x) - x
        if isinstance(self.arg, Variable) and self.arg.name == var:
            return Sub(Mul(self.arg, Ln(self.arg)), self.arg)
        # ∫ ln(ax+b) dx = (ax+b)(ln(ax+b)-1)/a
        elif isinstance(self.arg, Mul) and isinstance(self.arg.left, Constant) and isinstance(self.arg.right, Variable):
            a = self.arg.left.value
            return Div(Mul(self.arg, Sub(Ln(self.arg), Constant(1))), Constant(a))
        raise NotImplementedError("Integrazione di ln(f(x)) non implementata per f(x) non lineare")
    
    def to_latex(self): 
        return f"\\ln({self.arg.to_latex()})"

class Log10(Expr):
    def __init__(self, arg): 
        self.arg = arg
    
    def __eq__(self, other):
        return isinstance(other, Log10) and self.arg == other.arg
    
    def evaluate(self, subs): 
        val = self.arg.evaluate(subs)
        if val > 0:
            return math.log10(val)
        return float('nan')
    
    def simplify(self):
        arg = self.arg.simplify()
        
        # log10(1) = 0
        if isinstance(arg, Constant) and abs(arg.value - 1) < 1e-10:
            return Constant(0)
        
        # log10(10) = 1
        if isinstance(arg, Constant) and abs(arg.value - 10) < 1e-10:
            return Constant(1)
        
        return Log10(arg)
    
    def diff(self, var): 
        return Div(self.arg.diff(var), Mul(self.arg, Constant(math.log(10))))
    
    def diff_with_steps(self, var):
        arg_res, arg_steps = self.arg.diff_with_steps(var)
        step = f"Derivata di logaritmo in base 10: \\frac{{d}}{{d{var}}}\\log_{{10}}(u) = \\frac{{u'}}{{u \\ln(10)}}"
        return Div(arg_res, Mul(self.arg, Constant(math.log(10)))), arg_steps + [step]
    def integrate(self, var): 
        # ∫ log10(x) dx = x log10(x) - x / ln(10)
        if isinstance(self.arg, Variable) and self.arg.name == var:
            return Sub(Mul(self.arg, Log10(self.arg)), Div(self.arg, Constant(math.log(10))))
        raise NotImplementedError("Integrazione di log10(f(x)) non implementata per f(x) non lineare")
    
    def to_latex(self): 
        return f"\\log_{{10}}({self.arg.to_latex()})"

class Log2(Expr):
    def __init__(self, arg): 
        self.arg = arg
    
    def __eq__(self, other):
        return isinstance(other, Log2) and self.arg == other.arg
    
    def evaluate(self, subs): 
        val = self.arg.evaluate(subs)
        if val > 0:
            return math.log2(val)
        return float('nan')
    
    def simplify(self):
        arg = self.arg.simplify()
        
        # log2(1) = 0
        if isinstance(arg, Constant) and abs(arg.value - 1) < 1e-10:
            return Constant(0)
        
        # log2(2) = 1
        if isinstance(arg, Constant) and abs(arg.value - 2) < 1e-10:
            return Constant(1)
        
        return Log2(arg)
    
    def diff(self, var): 
        return Div(self.arg.diff(var), Mul(self.arg, Constant(math.log(2))))
    
    def diff_with_steps(self, var):
        arg_res, arg_steps = self.arg.diff_with_steps(var)
        step = f"Derivata di logaritmo in base 2: \\frac{{d}}{{d{var}}}\\log_{{2}}(u) = \\frac{{u'}}{{u \\ln(2)}}"
        return Div(arg_res, Mul(self.arg, Constant(math.log(2)))), arg_steps + [step]
    
    def integrate(self, var): 
        # ∫ log2(x) dx = x log2(x) - x / ln(2)
        if isinstance(self.arg, Variable) and self.arg.name == var:
            return Sub(Mul(self.arg, Log2(self.arg)), Div(self.arg, Constant(math.log(2))))
        raise NotImplementedError("Integrazione di log2(f(x)) non implementata per f(x) non lineare")
    
    def to_latex(self): 
        return f"\\log_{{2}}({self.arg.to_latex()})"

class Log(Expr):
    def __init__(self, arg, base=math.e): 
        self.arg = arg
        self.base = base
    
    def __eq__(self, other):
        return isinstance(other, Log) and self.arg == other.arg and abs(self.base - other.base) < 1e-10
    
    def evaluate(self, subs): 
        val = self.arg.evaluate(subs)
        if val > 0:
            return math.log(val, self.base)
        return float('nan')
    
    def simplify(self):
        arg = self.arg.simplify()
        
        # log_1(1) = ?
        if abs(self.base - 1) < 1e-10:
            return Constant(float('nan'))
        
        # log_a(1) = 0
        if isinstance(arg, Constant) and abs(arg.value - 1) < 1e-10:
            return Constant(0)
        
        # log_a(a) = 1
        if isinstance(arg, Constant) and abs(arg.value - self.base) < 1e-10:
            return Constant(1)
        
        return Log(arg, self.base)
    
    def diff(self, var): 
        return Div(self.arg.diff(var), Mul(self.arg, Constant(math.log(self.base))))
    
    def diff_with_steps(self, var):
        arg_res, arg_steps = self.arg.diff_with_steps(var)
        step = f"Derivata di logaritmo in base {self.base}: \\frac{{d}}{{d{var}}}\\log_{{{self.base}}}(u) = \\frac{{u'}}{{u \\ln({self.base})}}"
        return Div(arg_res, Mul(self.arg, Constant(math.log(self.base)))), arg_steps + [step]
    
    def to_latex(self): 
        if abs(self.base - math.e) < 1e-10:
            return f"\\ln({self.arg.to_latex()})"
        else:
            return f"\\log_{{{self.base}}}({self.arg.to_latex()})"

class Sqrt(Expr):
    def __init__(self, arg): 
        self.arg = arg
    
    def __eq__(self, other):
        return isinstance(other, Sqrt) and self.arg == other.arg
    
    def evaluate(self, subs): 
        return math.sqrt(self.arg.evaluate(subs))
    
    def simplify(self):
        arg = self.arg.simplify()
        
        # √0 = 0
        if isinstance(arg, Constant) and arg.value == 0:
            return Constant(0)
        
        # √1 = 1
        if isinstance(arg, Constant) and abs(arg.value - 1) < 1e-10:
            return Constant(1)
        
        # √(x^2) = |x|
        if isinstance(arg, Pow) and isinstance(arg.exponent, Constant) and arg.exponent.value == 2:
            return Abs(arg.base)
        
        return Sqrt(arg)
    
    def diff(self, var): 
        return Div(self.arg.diff(var), Mul(Constant(2), Sqrt(self.arg)))
    
    def diff_with_steps(self, var):
        arg_res, arg_steps = self.arg.diff_with_steps(var)
        step = f"Derivata di radice quadrata: \\frac{{d}}{{d{var}}}\\sqrt{{u}} = \\frac{{u'}}{{2\\sqrt{{u}}}}"
        return Div(arg_res, Mul(Constant(2), Sqrt(self.arg))), arg_steps + [step]
    
    def integrate(self, var):
        # ∫ √x dx = (2/3)x^(3/2)
        if isinstance(self.arg, Variable) and self.arg.name == var:
            return Mul(Constant(2/3), Pow(self.arg, Constant(3/2)))
        raise NotImplementedError("Integrazione di √(f(x)) non implementata")
    
    def to_latex(self): 
        return f"\\sqrt{{{self.arg.to_latex()}}}"
class Root(Expr):
    def __init__(self, arg, n=2): 
        self.arg = arg
        self.n = n
    
    def __eq__(self, other):
        return isinstance(other, Root) and self.arg == other.arg and self.n == other.n
    
    def evaluate(self, subs): 
        return self.arg.evaluate(subs) ** (1 / self.n)
    
    def simplify(self):
        arg = self.arg.simplify()
        
        # √[n](0) = 0
        if isinstance(arg, Constant) and arg.value == 0:
            return Constant(0)
        
        # √[n](1) = 1
        if isinstance(arg, Constant) and abs(arg.value - 1) < 1e-10:
            return Constant(1)
        
        # √[n](x^n) = |x|
        if isinstance(arg, Pow) and isinstance(arg.exponent, Constant) and abs(arg.exponent.value - self.n) < 1e-10:
            return Abs(arg.base)
        
        return Root(arg, self.n)
    
    def diff(self, var): 
        return Div(self.arg.diff(var), Mul(Constant(self.n), Pow(self.arg, Constant((self.n - 1) / self.n))))
    
    def diff_with_steps(self, var):
        arg_res, arg_steps = self.arg.diff_with_steps(var)
        step = f"Derivata di radice n-esima: \\frac{{d}}{{d{var}}}\\sqrt[{self.n}]{{u}} = \\frac{{u'}}{{n u^{{(n-1)/n}}}}"
        return Div(arg_res, Mul(Constant(self.n), Pow(self.arg, Constant((self.n - 1) / self.n)))), arg_steps + [step]
    
    def integrate(self, var):
        # ∫ √[n]x dx = (n/(n+1))x^((n+1)/n)
        if isinstance(self.arg, Variable) and self.arg.name == var:
            return Mul(Div(Constant(self.n), Constant(self.n + 1)), Pow(self.arg, Constant((self.n + 1) / self.n)))
        raise NotImplementedError("Integrazione di √[n](f(x)) non implementata")
    
    def to_latex(self): 
        return f"\\sqrt[{self.n}]{{{self.arg.to_latex()}}}"

# =============================================================================
# 6. FUNZIONI SPECIALI (GAMMA, ZETA, POLYGAMMA)
# =============================================================================

class Gamma(Expr):
    def __init__(self, arg): 
        self.arg = arg
    
    def __eq__(self, other):
        return isinstance(other, Gamma) and self.arg == other.arg
    
    def evaluate(self, subs): 
        return scipy_gamma(self.arg.evaluate(subs))
    
    def simplify(self):
        arg = self.arg.simplify()
        
        # Γ(1) = 1
        if isinstance(arg, Constant) and abs(arg.value - 1) < 1e-10:
            return Constant(1)
        
        # Γ(1/2) = √π
        if isinstance(arg, Constant) and abs(arg.value - 0.5) < 1e-10:
            return Sqrt(Pi)
        
        return Gamma(arg)
    
    def diff(self, var): 
        return Mul(Mul(self, Polygamma(Constant(0), self.arg)), self.arg.diff(var))
    
    def diff_with_steps(self, var):
        arg_res, arg_steps = self.arg.diff_with_steps(var)
        step = f"Derivata della funzione Gamma: \\frac{{d}}{{d{var}}}\\Gamma(u) = \\Gamma(u)\\psi(u) \\cdot u'"
        return Mul(Mul(self, Polygamma(Constant(0), self.arg)), arg_res), arg_steps + [step]
    
    def to_latex(self): 
        return f"\\Gamma({self.arg.to_latex()})"

class Zeta(Expr):
    def __init__(self, arg): 
        self.arg = arg
    
    def __eq__(self, other):
        return isinstance(other, Zeta) and self.arg == other.arg
    
    def evaluate(self, subs): 
        return scipy_zeta(self.arg.evaluate(subs), 1.0)
    
    def simplify(self):
        arg = self.arg.simplify()
        
        # ζ(2) = π²/6
        if isinstance(arg, Constant) and abs(arg.value - 2) < 1e-10:
            return Div(Pow(Pi, Constant(2)), Constant(6))
        
        return Zeta(arg)
    
    def diff(self, var):
        # La derivata di zeta non è implementata in scipy direttamente
        raise NotImplementedError("Derivata di Zeta non implementata")
    
    def to_latex(self): 
        return f"\\zeta({self.arg.to_latex()})"

class Polygamma(Expr):
    def __init__(self, order, arg):
        self.order = order
        self.arg = arg
    
    def __eq__(self, other):
        return isinstance(other, Polygamma) and self.order == other.order and self.arg == other.arg
    
    def evaluate(self, subs): 
        return scipy_polygamma(int(self.order.evaluate(subs)), self.arg.evaluate(subs))
    
    def simplify(self):
        return Polygamma(self.order.simplify(), self.arg.simplify())
    
    def to_latex(self): 
        return f"\\psi^{{({self.order.to_latex()})}}({self.arg.to_latex()})"

class Factorial(Expr):
    def __init__(self, arg): 
        self.arg = arg
    
    def __eq__(self, other):
        return isinstance(other, Factorial) and self.arg == other.arg
    
    def evaluate(self, subs): 
        return math.factorial(int(self.arg.evaluate(subs)))
    
    def simplify(self):
        arg = self.arg.simplify()
        
        # 0! = 1
        if isinstance(arg, Constant) and arg.value == 0:
            return Constant(1)
        
        # 1! = 1
        if isinstance(arg, Constant) and arg.value == 1:
            return Constant(1)
        
        return Factorial(arg)
    
    def diff(self, var):
        raise NotImplementedError("Derivata del fattoriale non implementata (usa Gamma)")
    
    def to_latex(self): 
        return f"({self.arg.to_latex()})!"

class Sign(Expr):
    def __init__(self, arg): 
        self.arg = arg
    
    def __eq__(self, other):
        return isinstance(other, Sign) and self.arg == other.arg
    
    def evaluate(self, subs):
        val = self.arg.evaluate(subs)
        if isinstance(val, complex):
            # Segno per numeri complessi: z/|z|
            if abs(val) < 1e-10:
                return 0
            return val / abs(val)
        return 1 if val > 0 else (-1 if val < 0 else 0)
    
    def simplify(self):
        arg = self.arg.simplify()
        
        # sign(0) = 0
        if isinstance(arg, Constant) and arg.value == 0:
            return Constant(0)
        
        return Sign(arg)
    
    def diff(self, var): 
        # La derivata del segno è zero quasi ovunque
        return Constant(0)
    
    def diff_with_steps(self, var):
        return Constant(0), ["La derivata della funzione segno è 0 (tranne che in 0 dove non è definita)"]
    
    def to_latex(self): 
        return f"\\text{{sgn}}({self.arg.to_latex()})"

class LambertW(Expr):
    def __init__(self, arg, branch=0):
        self.arg = arg
        self.branch = branch
    
    def __eq__(self, other):
        return isinstance(other, LambertW) and self.arg == other.arg and self.branch == other.branch
    
    def evaluate(self, subs):
        val = self.arg.evaluate(subs)
        # scipy.special.lambertw restituisce un numero complesso
        result = scipy_lambertw(val, k=self.branch)
        # Se il risultato è puramente reale, lo convertiamo per evitare problemi
        if abs(result.imag) < 1e-15:
            return result.real
        return result
    
    def simplify(self):
        arg = self.arg.simplify()
        
        # W(0) = 0
        if isinstance(arg, Constant) and arg.value == 0:
            return Constant(0)
        
        # W(e) = 1
        if isinstance(arg, Exp) and isinstance(arg.arg, Constant) and abs(arg.arg.value - 1) < 1e-10:
            return Constant(1)
        
        return LambertW(arg, self.branch)
    
    def diff(self, var):
        # Formula: W'(u) = [W(u) / (u * (1 + W(u)))] * u'
        w_u = self
        u = self.arg
        u_prime = self.arg.diff(var)
        
        numerator = Mul(w_u, u_prime)
        denominator = Mul(u, Add(Constant(1), w_u))
        return Div(numerator, denominator)
    
    def diff_with_steps(self, var):
        arg_res, arg_steps = self.arg.diff_with_steps(var)
        step_desc = (
            f"Derivata della funzione W di Lambert: "
            f"\\frac{{d}}{{d{var}}}W(u) = \\frac{{W(u)}}{{u(1 + W(u))}} \\cdot u'"
        )
        result = self.diff(var)
        return result, arg_steps + [step_desc]
    
    def integrate(self, var):
        # ∫ W(x) dx = x(W(x) - 1 + 1/W(x))
        return Mul(self.arg, Add(Sub(self, Constant(1)), Div(Constant(1), self)))
    
    def to_latex(self):
        branch_str = f"_{{{self.branch}}}" if self.branch != 0 else ""
        return f"W{branch_str}({self.arg.to_latex()})"
# =============================================================================
# 7. FUNZIONI DI ARROTONDAMENTO
# =============================================================================

class Floor(Expr):
    """Funzione floor: ⌊x⌋, il più grande intero ≤ x."""
    def __init__(self, arg):
        self.arg = arg
    
    def __eq__(self, other):
        return isinstance(other, Floor) and self.arg == other.arg
    
    def evaluate(self, subs):
        val = self.arg.evaluate(subs)
        if isinstance(val, complex):
            return complex(math.floor(val.real), math.floor(val.imag))
        return math.floor(val)
    
    def simplify(self):
        arg = self.arg.simplify()
        if isinstance(arg, Constant):
            try:
                return Constant(math.floor(arg.value))
            except (ValueError, OverflowError):
                pass
        return Floor(arg)
    
    def diff(self, var):
        # La derivata di floor è 0 quasi ovunque (distribuzione)
        return Constant(0)
    
    def diff_with_steps(self, var):
        return Constant(0), [
            "\\text{La derivata di } \\lfloor u \\rfloor \\text{ è } 0 "
            "\\text{quasi ovunque (salvo nei punti interi)}"
        ]
    
    def to_latex(self):
        return f"\\lfloor {self.arg.to_latex()} \\rfloor"


class Ceil(Expr):
    """Funzione ceil: ⌈x⌉, il più piccolo intero ≥ x."""
    def __init__(self, arg):
        self.arg = arg
    
    def __eq__(self, other):
        return isinstance(other, Ceil) and self.arg == other.arg
    
    def evaluate(self, subs):
        val = self.arg.evaluate(subs)
        if isinstance(val, complex):
            return complex(math.ceil(val.real), math.ceil(val.imag))
        return math.ceil(val)
    
    def simplify(self):
        arg = self.arg.simplify()
        if isinstance(arg, Constant):
            try:
                return Constant(math.ceil(arg.value))
            except (ValueError, OverflowError):
                pass
        return Ceil(arg)
    
    def diff(self, var):
        return Constant(0)
    
    def diff_with_steps(self, var):
        return Constant(0), [
            "\\text{La derivata di } \\lceil u \\rceil \\text{ è } 0 "
            "\\text{quasi ovunque (salvo nei punti interi)}"
        ]
    
    def to_latex(self):
        return f"\\lceil {self.arg.to_latex()} \\rceil"


class Round(Expr):
    """Funzione round: arrotonda all'intero più vicino."""
    def __init__(self, arg):
        self.arg = arg
    
    def __eq__(self, other):
        return isinstance(other, Round) and self.arg == other.arg
    
    def evaluate(self, subs):
        val = self.arg.evaluate(subs)
        if isinstance(val, complex):
            return complex(round(val.real), round(val.imag))
        return round(val)
    
    def simplify(self):
        arg = self.arg.simplify()
        if isinstance(arg, Constant):
            try:
                return Constant(round(arg.value))
            except (ValueError, OverflowError):
                pass
        return Round(arg)
    
    def diff(self, var):
        return Constant(0)
    
    def to_latex(self):
        return f"\\text{{round}}({self.arg.to_latex()})"


# =============================================================================
# 8. FUNZIONI DI ERRORE (ERF, ERFC)
# =============================================================================

class Erf(Expr):
    """
    Funzione di errore di Gauss: erf(x) = (2/√π) ∫₀ˣ e^(-t²) dt.
    Range: (-1, 1). Usata in probabilità, diffusione, PDE del calore.
    """
    def __init__(self, arg):
        self.arg = arg
    
    def __eq__(self, other):
        return isinstance(other, Erf) and self.arg == other.arg
    
    def evaluate(self, subs):
        from scipy.special import erf as scipy_erf
        val = self.arg.evaluate(subs)
        if isinstance(val, complex):
            # erf per argomenti complessi via serie di Taylor (approssimazione)
            return complex(scipy_erf(val.real), scipy_erf(val.imag))
        return float(scipy_erf(val))
    
    def simplify(self):
        arg = self.arg.simplify()
        # erf(0) = 0
        if isinstance(arg, Constant) and arg.value == 0:
            return Constant(0)
        return Erf(arg)
    
    def diff(self, var):
        # d/dx erf(u) = (2/√π) · e^(-u²) · u'
        two_over_sqrt_pi = Constant(2 / math.sqrt(math.pi))
        exp_term = Exp(Mul(Constant(-1), Pow(self.arg, Constant(2))))
        return Mul(Mul(two_over_sqrt_pi, exp_term), self.arg.diff(var))
    
    def diff_with_steps(self, var):
        arg_res, arg_steps = self.arg.diff_with_steps(var)
        step = (
            "\\text{Derivata della funzione erf: } "
            "\\frac{d}{d" + var + "}\\text{erf}(u) = "
            "\\frac{2}{\\sqrt{\\pi}} e^{-u^2} \\cdot u'"
        )
        two_over_sqrt_pi = Constant(2 / math.sqrt(math.pi))
        exp_term = Exp(Mul(Constant(-1), Pow(self.arg, Constant(2))))
        return Mul(Mul(two_over_sqrt_pi, exp_term), arg_res), arg_steps + [step]
    
    def integrate(self, var):
        # ∫erf(x) dx = x·erf(x) + e^(-x²)/√π
        if isinstance(self.arg, Variable) and self.arg.name == var:
            x = self.arg
            return Add(
                Mul(x, Erf(x)),
                Div(Exp(Mul(Constant(-1), Pow(x, Constant(2)))), 
                    Constant(math.sqrt(math.pi)))
            )
        raise NotImplementedError(
            "Integrazione di erf(f(x)) non implementata per f non lineare"
        )
    
    def to_latex(self):
        return f"\\text{{erf}}({self.arg.to_latex()})"


class Erfc(Expr):
    """
    Funzione di errore complementare: erfc(x) = 1 - erf(x).
    Usata per code di distribuzioni, diffusione a tempi lunghi.
    """
    def __init__(self, arg):
        self.arg = arg
    
    def __eq__(self, other):
        return isinstance(other, Erfc) and self.arg == other.arg
    
    def evaluate(self, subs):
        from scipy.special import erfc as scipy_erfc
        val = self.arg.evaluate(subs)
        if isinstance(val, complex):
            return complex(scipy_erfc(val.real), scipy_erfc(val.imag))
        return float(scipy_erfc(val))
    
    def simplify(self):
        arg = self.arg.simplify()
        # erfc(0) = 1
        if isinstance(arg, Constant) and arg.value == 0:
            return Constant(1)
        return Erfc(arg)
    
    def diff(self, var):
        # d/dx erfc(u) = -(2/√π) · e^(-u²) · u'
        two_over_sqrt_pi = Constant(-2 / math.sqrt(math.pi))
        exp_term = Exp(Mul(Constant(-1), Pow(self.arg, Constant(2))))
        return Mul(Mul(two_over_sqrt_pi, exp_term), self.arg.diff(var))
    
    def to_latex(self):
        return f"\\text{{erfc}}({self.arg.to_latex()})"


class Erfi(Expr):
    """
    Funzione di errore immaginaria: erfi(x) = -i·erf(ix).
    Usata in soluzioni di PDE del calore con sorgenti.
    """
    def __init__(self, arg):
        self.arg = arg
    
    def __eq__(self, other):
        return isinstance(other, Erfi) and self.arg == other.arg
    
    def evaluate(self, subs):
        from scipy.special import erfi as scipy_erfi
        val = self.arg.evaluate(subs)
        if isinstance(val, complex):
            return complex(scipy_erfi(val.real), scipy_erfi(val.imag))
        return float(scipy_erfi(val))
    
    def simplify(self):
        arg = self.arg.simplify()
        if isinstance(arg, Constant) and arg.value == 0:
            return Constant(0)
        return Erfi(arg)
    
    def diff(self, var):
        # d/dx erfi(u) = (2/√π) · e^(+u²) · u'
        two_over_sqrt_pi = Constant(2 / math.sqrt(math.pi))
        exp_term = Exp(Pow(self.arg, Constant(2)))
        return Mul(Mul(two_over_sqrt_pi, exp_term), self.arg.diff(var))
    
    def to_latex(self):
        return f"\\text{{erfi}}({self.arg.to_latex()})"


# =============================================================================
# 9. FUNZIONI DI FRESNEL
# =============================================================================

class FresnelS(Expr):
    """
    Integrale di Fresnel S(x) = ∫₀ˣ sin(πt²/2) dt.
    Usato in ottica (diffrazione), elettromagnetismo.
    """
    def __init__(self, arg):
        self.arg = arg
    
    def __eq__(self, other):
        return isinstance(other, FresnelS) and self.arg == other.arg
    
    def evaluate(self, subs):
        from scipy.special import fresnel
        val = self.arg.evaluate(subs)
        S, _ = fresnel(val)
        return float(S)
    
    def simplify(self):
        arg = self.arg.simplify()
        if isinstance(arg, Constant) and arg.value == 0:
            return Constant(0)
        return FresnelS(arg)
    
    def diff(self, var):
        # d/dx S(u) = sin(πu²/2) · u'
        arg_term = Sin(Mul(Div(Pi, Constant(2)), Pow(self.arg, Constant(2))))
        return Mul(arg_term, self.arg.diff(var))
    
    def to_latex(self):
        return f"S({self.arg.to_latex()})"


class FresnelC(Expr):
    """
    Integrale di Fresnel C(x) = ∫₀ˣ cos(πt²/2) dt.
    """
    def __init__(self, arg):
        self.arg = arg
    
    def __eq__(self, other):
        return isinstance(other, FresnelC) and self.arg == other.arg
    
    def evaluate(self, subs):
        from scipy.special import fresnel
        val = self.arg.evaluate(subs)
        _, C = fresnel(val)
        return float(C)
    
    def simplify(self):
        arg = self.arg.simplify()
        if isinstance(arg, Constant) and arg.value == 0:
            return Constant(0)
        return FresnelC(arg)
    
    def diff(self, var):
        # d/dx C(u) = cos(πu²/2) · u'
        arg_term = Cos(Mul(Div(Pi, Constant(2)), Pow(self.arg, Constant(2))))
        return Mul(arg_term, self.arg.diff(var))
    
    def to_latex(self):
        return f"C({self.arg.to_latex()})"


# =============================================================================
# 10. INTEGRALI NON ELEMENTARI
# =============================================================================

class Ei(Expr):
    """
    Integrale esponenziale: Ei(x) = -∫_{-x}^∞ e^(-t)/t dt.
    Usato in soluzioni di PDE e teoria dei numeri.
    """
    def __init__(self, arg):
        self.arg = arg
    
    def __eq__(self, other):
        return isinstance(other, Ei) and self.arg == other.arg
    
    def evaluate(self, subs):
        from scipy.special import expi
        val = self.arg.evaluate(subs)
        return float(expi(val))
    
    def simplify(self):
        return Ei(self.arg.simplify())
    
    def diff(self, var):
        # d/dx Ei(u) = e^u / u · u'
        return Mul(Div(Exp(self.arg), self.arg), self.arg.diff(var))
    
    def to_latex(self):
        return f"\\text{{Ei}}({self.arg.to_latex()})"


class Si(Expr):
    """
    Seno integrale: Si(x) = ∫₀ˣ sin(t)/t dt.
    Usato in elaborazione dei segnali, ottica.
    """
    def __init__(self, arg):
        self.arg = arg
    
    def __eq__(self, other):
        return isinstance(other, Si) and self.arg == other.arg
    
    def evaluate(self, subs):
        from scipy.special import sici
        val = self.arg.evaluate(subs)
        Si_val, _ = sici(val)
        return float(Si_val)
    
    def simplify(self):
        arg = self.arg.simplify()
        if isinstance(arg, Constant) and arg.value == 0:
            return Constant(0)
        return Si(arg)
    
    def diff(self, var):
        # d/dx Si(u) = sin(u)/u · u'
        return Mul(Div(Sin(self.arg), self.arg), self.arg.diff(var))
    
    def to_latex(self):
        return f"\\text{{Si}}({self.arg.to_latex()})"


class Ci(Expr):
    """
    Coseno integrale: Ci(x) = -∫ₓ^∞ cos(t)/t dt.
    """
    def __init__(self, arg):
        self.arg = arg
    
    def __eq__(self, other):
        return isinstance(other, Ci) and self.arg == other.arg
    
    def evaluate(self, subs):
        from scipy.special import sici
        val = self.arg.evaluate(subs)
        _, Ci_val = sici(val)
        return float(Ci_val)
    
    def simplify(self):
        return Ci(self.arg.simplify())
    
    def diff(self, var):
        # d/dx Ci(u) = cos(u)/u · u'
        return Mul(Div(Cos(self.arg), self.arg), self.arg.diff(var))
    
    def to_latex(self):
        return f"\\text{{Ci}}({self.arg.to_latex()})"


class Li(Expr):
    """
    Logaritmo integrale: Li(x) = ∫₂ˣ dt/ln(t).
    Usato in teoria dei numeri (teorema dei numeri primi).
    """
    def __init__(self, arg):
        self.arg = arg
    
    def __eq__(self, other):
        return isinstance(other, Li) and self.arg == other.arg
    
    def evaluate(self, subs):
        from scipy.special import expi
        val = self.arg.evaluate(subs)
        return float(expi(math.log(val)))
    
    def simplify(self):
        return Li(self.arg.simplify())
    
    def diff(self, var):
        # d/dx Li(u) = 1 / ln(u) · u'
        return Mul(Div(Constant(1), Ln(self.arg)), self.arg.diff(var))
    
    def to_latex(self):
        return f"\\text{{Li}}({self.arg.to_latex()})"


# =============================================================================
# 11. FUNZIONE SINC
# =============================================================================

class Sinc(Expr):
    """
    Funzione sinc: sinc(x) = sin(x)/x, con sinc(0) = 1.
    Usata in elaborazione dei segnali, teoria dell'informazione,
    interpolazione, trasformate di Fourier.
    """
    def __init__(self, arg):
        self.arg = arg
    
    def __eq__(self, other):
        return isinstance(other, Sinc) and self.arg == other.arg
    
    def evaluate(self, subs):
        val = self.arg.evaluate(subs)
        if isinstance(val, complex):
            # sinc(z) = sin(z)/z per z ≠ 0
            if abs(val) < 1e-15:
                return complex(1.0, 0.0)
            return cmath.sin(val) / val
        if abs(val) < 1e-15:
            return 1.0
        return math.sin(val) / val
    
    def simplify(self):
        arg = self.arg.simplify()
        # sinc(0) = 1
        if isinstance(arg, Constant) and abs(arg.value) < 1e-15:
            return Constant(1)
        return Sinc(arg)
    
    def diff(self, var):
        # d/dx sinc(u) = [cos(u)/u - sin(u)/u²] · u'
        u = self.arg
        term1 = Div(Cos(u), u)
        term2 = Div(Sin(u), Pow(u, Constant(2)))
        return Mul(Sub(term1, term2), u.diff(var))
    
    def diff_with_steps(self, var):
        arg_res, arg_steps = self.arg.diff_with_steps(var)
        step = (
            "\\text{Derivata di sinc: } "
            "\\frac{d}{d" + var + "}\\text{sinc}(u) = "
            "\\left(\\frac{\\cos u}{u} - \\frac{\\sin u}{u^2}\\right) u'"
        )
        u = self.arg
        term1 = Div(Cos(u), u)
        term2 = Div(Sin(u), Pow(u, Constant(2)))
        return Mul(Sub(term1, term2), arg_res), arg_steps + [step]
    
    def integrate(self, var):
        # ∫sinc(x) dx = Si(x)  (seno integrale)
        if isinstance(self.arg, Variable) and self.arg.name == var:
            return Si(self.arg)
        raise NotImplementedError(
            "Integrazione di sinc(f(x)) non implementata per f non lineare"
        )
    
    def to_latex(self):
        return f"\\text{{sinc}}({self.arg.to_latex()})"


# =============================================================================
# 12. FUNZIONI BETA E LOG-GAMMA
# =============================================================================

class Beta(Expr):
    """
    Funzione Beta di Eulero: B(a, b) = Γ(a)Γ(b)/Γ(a+b) = ∫₀¹ t^(a-1)(1-t)^(b-1) dt.
    Usata in statistica (distribuzione Beta), integrali, teoria delle stringhe.
    """
    def __init__(self, a, b):
        self.a = a
        self.b = b
    
    def __eq__(self, other):
        return isinstance(other, Beta) and self.a == other.a and self.b == other.b
    
    def evaluate(self, subs):
        from scipy.special import beta as scipy_beta
        a_val = self.a.evaluate(subs)
        b_val = self.b.evaluate(subs)
        return float(scipy_beta(a_val, b_val))
    
    def simplify(self):
        a = self.a.simplify()
        b = self.b.simplify()
        # B(1, 1) = 1
        if (isinstance(a, Constant) and abs(a.value - 1) < 1e-10 and
            isinstance(b, Constant) and abs(b.value - 1) < 1e-10):
            return Constant(1)
        # B(1, b) = 1/b
        if isinstance(a, Constant) and abs(a.value - 1) < 1e-10:
            return Div(Constant(1), b)
        # B(a, 1) = 1/a
        if isinstance(b, Constant) and abs(b.value - 1) < 1e-10:
            return Div(Constant(1), a)
        return Beta(a, b)
    
    def diff(self, var):
        # ∂/∂x B(a,b) = B(a,b) · [ψ(a)·a' - ψ(a+b)·(a+b)']  (per il primo arg)
        # Implementazione base: derivata parziale rispetto al primo argomento
        # Se a è costante e b dipende da var, gestisci il secondo
        a_prime = self.a.diff(var)
        b_prime = self.b.diff(var)
        
        # Se a è costante e b varia: ∂B/∂b = B(a,b) · [ψ(b) - ψ(a+b)]
        if isinstance(a_prime, Constant) and a_prime.value == 0:
            psi_b = Polygamma(Constant(0), self.b)
            psi_ab = Polygamma(Constant(0), Add(self.a, self.b))
            return Mul(Mul(self, Sub(psi_b, psi_ab)), b_prime)
        
        # Se b è costante e a varia: ∂B/∂a = B(a,b) · [ψ(a) - ψ(a+b)]
        if isinstance(b_prime, Constant) and b_prime.value == 0:
            psi_a = Polygamma(Constant(0), self.a)
            psi_ab = Polygamma(Constant(0), Add(self.a, self.b))
            return Mul(Mul(self, Sub(psi_a, psi_ab)), a_prime)
        
        # Caso generale: entrambi variano (approssimazione lineare)
        psi_a = Polygamma(Constant(0), self.a)
        psi_b = Polygamma(Constant(0), self.b)
        psi_ab = Polygamma(Constant(0), Add(self.a, self.b))
        return Mul(self, Sub(Mul(Sub(psi_a, psi_ab), a_prime),
                             Mul(Sub(psi_b, psi_ab), b_prime)))
    
    def to_latex(self):
        return f"B({self.a.to_latex()}, {self.b.to_latex()})"


class LogGamma(Expr):
    """
    Logaritmo della funzione Gamma: ln Γ(x).
    Usata per calcolare Γ(x) per x grandi senza overflow.
    """
    def __init__(self, arg):
        self.arg = arg
    
    def __eq__(self, other):
        return isinstance(other, LogGamma) and self.arg == other.arg
    
    def evaluate(self, subs):
        from scipy.special import gammaln
        val = self.arg.evaluate(subs)
        if isinstance(val, complex):
            # gammaln supporta solo reali
            from scipy.special import loggamma as scipy_loggamma
            return complex(scipy_loggamma(val))
        return float(gammaln(val))
    
    def simplify(self):
        arg = self.arg.simplify()
        # ln Γ(1) = 0
        if isinstance(arg, Constant) and abs(arg.value - 1) < 1e-10:
            return Constant(0)
        return LogGamma(arg)
    
    def diff(self, var):
        # d/dx ln Γ(u) = ψ(u) · u'
        return Mul(Polygamma(Constant(0), self.arg), self.arg.diff(var))
    
    def diff_with_steps(self, var):
        arg_res, arg_steps = self.arg.diff_with_steps(var)
        step = (
            "\\text{Derivata di } \\ln\\Gamma(u) = \\psi(u) \\cdot u' "
            "\\quad (\\psi = \\text{digamma})"
        )
        return Mul(Polygamma(Constant(0), self.arg), arg_res), arg_steps + [step]
    
    def to_latex(self):
        return f"\\ln\\Gamma({self.arg.to_latex()})"