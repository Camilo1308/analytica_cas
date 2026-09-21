"""
Interfaccia stile GeoGebra per il CAS esistente.
"""

from expressions import (
    Expr, Constant, Variable, Add, Sub, Mul, Div, Pow, Abs, Ln,
    Pi, Euler, _integrate_trig_linear
)
from functions import (
    Sin, Cos, Tan, Sec, Csc, Cot,
    Asin, Acos, Atan, Asec, Acsc, Acot,
    Sinh, Cosh, Tanh, Sech, Csch, Coth,
    Asinh, Acosh, Atanh, Asech, Acsch, Acoth,
    Exp, Sqrt, Log
)

import math
import re


# =============================================================================
# CONFIGURAZIONE
# =============================================================================

class CASConfig:
    auto_simplify = True
    show_steps = False
    precision = 6
    use_fractions = True


# =============================================================================
# CONVERSIONI UTILI
# =============================================================================

def _to_expr(obj):
    if isinstance(obj, Expr):
        return obj
    elif isinstance(obj, (int, float)):
        return Constant(obj)
    elif isinstance(obj, GeoExpr):
        return obj.expr
    elif isinstance(obj, complex):
        return Constant(obj)
    else:
        return Constant(obj)


def _float_to_latex(val):
    if not CASConfig.use_fractions:
        return str(round(val, CASConfig.precision))
    
    from fractions import Fraction
    frac = Fraction(val).limit_denominator(100)
    
    if frac.denominator == 1:
        return str(frac.numerator)
    elif abs(frac.numerator) < abs(frac.denominator):
        return f"\\frac{{{frac.numerator}}}{{{frac.denominator}}}"
    else:
        integer = frac.numerator // frac.denominator
        remainder = abs(frac.numerator % frac.denominator)
        if remainder == 0:
            return str(integer)
        sign = "-" if frac.numerator < 0 else ""
        return f"{sign}{abs(integer)}\\frac{{{remainder}}}{{{frac.denominator}}}"


def cbrt(expr):
    return Pow(_to_expr(expr), Constant(1/3))


# =============================================================================
# CLASSE GEOEXPR
# =============================================================================

class GeoExpr:
    def __init__(self, expr, variables=None):
        self.variables = variables or {}
        
        if isinstance(expr, str):
            self.expr = self._parse_string(expr)
        elif isinstance(expr, Expr):
            self.expr = expr
        else:
            self.expr = _to_expr(expr)
        
        if CASConfig.auto_simplify:
            try:
                self.expr = self.expr.simplify()
            except:
                pass
    
    def _parse_string(self, expr_str):
        expr_str = expr_str.replace('^', '**').replace(' ', '')
        
        func_map = {
            'sin': 'Sin', 'cos': 'Cos', 'tan': 'Tan',
            'sec': 'Sec', 'csc': 'Csc', 'cot': 'Cot',
            'asin': 'Asin', 'acos': 'Acos', 'atan': 'Atan',
            'asec': 'Asec', 'acsc': 'Acsc', 'acot': 'Acot',
            'sinh': 'Sinh', 'cosh': 'Cosh', 'tanh': 'Tanh',
            'sech': 'Sech', 'csch': 'Csch', 'coth': 'Coth',
            'asinh': 'Asinh', 'acosh': 'Acosh', 'atanh': 'Atanh',
            'asech': 'Asech', 'acsch': 'Acsch', 'acoth': 'Acoth',
            'ln': 'Ln', 'log': 'Log', 'exp': 'Exp',
            'sqrt': 'Sqrt', 'cbrt': 'cbrt', 'root': 'root',
            'abs': 'Abs'
        }
        
        for gg, py in func_map.items():
            expr_str = expr_str.replace(f"{gg}(", f"{py}(")
        
        expr_str = expr_str.replace('pi', 'Pi')
        expr_str = expr_str.replace('e', 'Euler')
        expr_str = expr_str.replace('cbrt(', 'Pow(')
        expr_str = re.sub(r'Pow\(([^,]+)\)', r'Pow(\1, 1/3)', expr_str)
        
        namespace = {
            'Sin': Sin, 'Cos': Cos, 'Tan': Tan,
            'Sec': Sec, 'Csc': Csc, 'Cot': Cot,
            'Asin': Asin, 'Acos': Acos, 'Atan': Atan,
            'Asec': Asec, 'Acsc': Acsc, 'Acot': Acot,
            'Sinh': Sinh, 'Cosh': Cosh, 'Tanh': Tanh,
            'Sech': Sech, 'Csch': Csch, 'Coth': Coth,
            'Asinh': Asinh, 'Acosh': Acosh, 'Atanh': Atanh,
            'Asech': Asech, 'Acsch': Acsch, 'Acoth': Acoth,
            'Exp': Exp, 'Ln': Ln, 'Log': Log,
            'Sqrt': Sqrt, 'Pow': Pow,
            'Abs': Abs,
            'Pi': Pi, 'Euler': Euler,
            'Constant': Constant, 'Variable': Variable,
            'Add': Add, 'Sub': Sub, 'Mul': Mul, 'Div': Div,
            'cbrt': cbrt
        }
        
        for name, var in self.variables.items():
            namespace[name] = var
        
        try:
            result = eval(expr_str, {"__builtins__": {}}, namespace)
            return result if isinstance(result, Expr) else Constant(result)
        except Exception as e:
            raise ValueError(f"Errore nel parsing: {expr_str}\n{e}")
    
    def simplify(self):
        try:
            return GeoExpr(self.expr.simplify(), self.variables)
        except:
            return self
    
    def derivative(self, var="x"):
        return GeoExpr(self.expr.diff(var), self.variables)
    
    def d(self, var="x"):
        return self.derivative(var)
    
    def diff(self, var="x"):
        return self.derivative(var)
    
    def integral(self, var="x"):
        try:
            result = self.expr.integrate(var)
            return GeoExpr(result, self.variables)
        except:
            return None
    
    def i(self, var="x"):
        return self.integral(var)
    
    def integrate(self, var="x"):
        return self.integral(var)
    
    def evaluate(self, **kwargs):
        subs = {}
        for k, v in kwargs.items():
            if isinstance(v, GeoVar):
                subs[k] = v.var
            else:
                subs[k] = v
        return self.expr.evaluate(subs)
    
    def to_latex(self):
        return self.expr.to_latex()
    
    def __add__(self, other):
        return GeoExpr(Add(self.expr, _to_expr(other)), self.variables)
    
    def __radd__(self, other):
        return GeoExpr(Add(_to_expr(other), self.expr), self.variables)
    
    def __sub__(self, other):
        return GeoExpr(Sub(self.expr, _to_expr(other)), self.variables)
    
    def __rsub__(self, other):
        return GeoExpr(Sub(_to_expr(other), self.expr), self.variables)
    
    def __mul__(self, other):
        return GeoExpr(Mul(self.expr, _to_expr(other)), self.variables)
    
    def __rmul__(self, other):
        return GeoExpr(Mul(_to_expr(other), self.expr), self.variables)
    
    def __truediv__(self, other):
        return GeoExpr(Div(self.expr, _to_expr(other)), self.variables)
    
    def __rtruediv__(self, other):
        return GeoExpr(Div(_to_expr(other), self.expr), self.variables)
    
    def __pow__(self, other):
        return GeoExpr(Pow(self.expr, _to_expr(other)), self.variables)
    
    def __neg__(self):
        return GeoExpr(Mul(Constant(-1), self.expr), self.variables)
    
    def __eq__(self, other):
        if isinstance(other, GeoExpr):
            return self.expr == other.expr
        return self.expr == _to_expr(other)
    
    def __repr__(self):
        return self.to_latex()


# =============================================================================
# VARIABILI E FUNZIONI
# =============================================================================

class GeoVar:
    _instances = {}
    
    def __new__(cls, name):
        if name in cls._instances:
            return cls._instances[name]
        instance = super().__new__(cls)
        instance.name = name
        instance.var = Variable(name)
        cls._instances[name] = instance
        return instance
    
    def __call__(self, value=None):
        if value is not None:
            return GeoExpr(self.var).evaluate(**{self.name: value})
        return GeoExpr(self.var)
    
    def __add__(self, other):
        return GeoExpr(Add(self.var, _to_expr(other)))
    
    def __sub__(self, other):
        return GeoExpr(Sub(self.var, _to_expr(other)))
    
    def __mul__(self, other):
        return GeoExpr(Mul(self.var, _to_expr(other)))
    
    def __truediv__(self, other):
        return GeoExpr(Div(self.var, _to_expr(other)))
    
    def __pow__(self, other):
        return GeoExpr(Pow(self.var, _to_expr(other)))
    
    def __neg__(self):
        return GeoExpr(Mul(Constant(-1), self.var))
    
    def __repr__(self):
        return self.name


# Variabili predefinite
x = GeoVar("x")
y = GeoVar("y")
z = GeoVar("z")
t = GeoVar("t")

def var(name):
    return GeoVar(name)

def const(value):
    return GeoExpr(Constant(value))

# Funzioni trigonometriche
def sin(expr): return GeoExpr(Sin(_to_expr(expr)))
def cos(expr): return GeoExpr(Cos(_to_expr(expr)))
def tan(expr): return GeoExpr(Tan(_to_expr(expr)))
def sec(expr): return GeoExpr(Sec(_to_expr(expr)))
def csc(expr): return GeoExpr(Csc(_to_expr(expr)))
def cot(expr): return GeoExpr(Cot(_to_expr(expr)))

# Funzioni inverse
def asin(expr): return GeoExpr(Asin(_to_expr(expr)))
def acos(expr): return GeoExpr(Acos(_to_expr(expr)))
def atan(expr): return GeoExpr(Atan(_to_expr(expr)))
def asec(expr): return GeoExpr(Asec(_to_expr(expr)))
def acsc(expr): return GeoExpr(Acsc(_to_expr(expr)))
def acot(expr): return GeoExpr(Acot(_to_expr(expr)))

# Funzioni iperboliche
def sinh(expr): return GeoExpr(Sinh(_to_expr(expr)))
def cosh(expr): return GeoExpr(Cosh(_to_expr(expr)))
def tanh(expr): return GeoExpr(Tanh(_to_expr(expr)))
def sech(expr): return GeoExpr(Sech(_to_expr(expr)))
def csch(expr): return GeoExpr(Csch(_to_expr(expr)))
def coth(expr): return GeoExpr(Coth(_to_expr(expr)))

# Funzioni iperboliche inverse
def asinh(expr): return GeoExpr(Asinh(_to_expr(expr)))
def acosh(expr): return GeoExpr(Acosh(_to_expr(expr)))
def atanh(expr): return GeoExpr(Atanh(_to_expr(expr)))
def asech(expr): return GeoExpr(Asech(_to_expr(expr)))
def acsch(expr): return GeoExpr(Acsch(_to_expr(expr)))
def acoth(expr): return GeoExpr(Acoth(_to_expr(expr)))

# Logaritmi ed esponenziali
def ln(expr): return GeoExpr(Ln(_to_expr(expr)))
def log(expr): return ln(expr)
def exp(expr): return GeoExpr(Exp(_to_expr(expr)))

# Radici
def sqrt(expr): return GeoExpr(Sqrt(_to_expr(expr)))
def abs_val(expr): return GeoExpr(Abs(_to_expr(expr)))


# =============================================================================
# OPERAZIONI AVANZATE
# =============================================================================

def derivative(f, var="x"):
    if isinstance(f, GeoExpr):
        return f.derivative(var)
    return GeoExpr(f).derivative(var)

def d(f, var="x"):
    return derivative(f, var)

def integral(f, var="x"):
    if isinstance(f, GeoExpr):
        return f.integral(var)
    return GeoExpr(f).integral(var)

def simplify(expr):
    if isinstance(expr, GeoExpr):
        return expr.simplify()
    return GeoExpr(expr).simplify()

def evaluate(expr, **kwargs):
    if isinstance(expr, GeoExpr):
        return expr.evaluate(**kwargs)
    return GeoExpr(expr).evaluate(**kwargs)


# =============================================================================
# FUNZIONE STILE GEOGEBRA
# =============================================================================

class GeoFunction:
    def __init__(self, expression, var="x"):
        self.var = var
        self.var_obj = GeoVar(var)
        
        if isinstance(expression, str):
            self.expr = GeoExpr(expression, {var: self.var_obj.var})
        elif isinstance(expression, GeoExpr):
            self.expr = expression
        else:
            self.expr = GeoExpr(expression)
        
        if CASConfig.auto_simplify:
            self.expr = self.expr.simplify()
    
    def __call__(self, value):
        if isinstance(value, (int, float)):
            return self.expr.evaluate(**{self.var: value})
        return GeoExpr(self.expr.expr, {self.var: value})
    
    def derivative(self):
        return GeoFunction(self.expr.derivative(self.var), self.var)
    
    def integral(self):
        return GeoFunction(self.expr.integral(self.var), self.var)
    
    def simplify(self):
        return GeoFunction(self.expr.simplify(), self.var)
    
    def to_latex(self):
        return self.expr.to_latex()
    
    def __repr__(self):
        return f"f({self.var}) = {self.to_latex()}"


# =============================================================================
# COSTANTI
# =============================================================================

pi = GeoExpr(Pi)
e = GeoExpr(Euler)


# =============================================================================
# FUNZIONE INTERATTIVA
# =============================================================================

def interactive():
    """Avvia una shell interattiva stile GeoGebra."""
    print("=" * 70)
    print("CAS Interattivo - Stile GeoGebra")
    print("=" * 70)
    print("\nFunzioni disponibili:")
    print("  sin, cos, tan, sec, csc, cot")
    print("  asin, acos, atan, asec, acsc, acot")
    print("  sinh, cosh, tanh, sech, csch, coth")
    print("  asinh, acosh, atanh, asech, acsch, acoth")
    print("  ln, log, exp, sqrt, abs")
    print("\nOperazioni:")
    print("  +, -, *, /, ^ (potenza)")
    print("  derivative(f), integral(f), simplify(f)")
    print("\nComandi:")
    print("  f(x) = espressione  - definisce una funzione")
    print("  exit()              - esce")
    print("-" * 70)
    
    namespace = {
        'x': x, 'y': y, 'z': z,
        'sin': sin, 'cos': cos, 'tan': tan,
        'sec': sec, 'csc': csc, 'cot': cot,
        'asin': asin, 'acos': acos, 'atan': atan,
        'asec': asec, 'acsc': acsc, 'acot': acot,
        'sinh': sinh, 'cosh': cosh, 'tanh': tanh,
        'sech': sech, 'csch': csch, 'coth': coth,
        'asinh': asinh, 'acosh': acosh, 'atanh': atanh,
        'asech': asech, 'acsch': acsch, 'acoth': acoth,
        'ln': ln, 'log': log, 'exp': exp,
        'sqrt': sqrt, 'abs': abs_val,
        'pi': pi, 'e': e,
        'derivative': derivative, 'd': derivative,
        'integral': integral, 'i': integral,
        'simplify': simplify, 'evaluate': evaluate,
        'GeoFunction': GeoFunction, 'GeoExpr': GeoExpr,
        'CASConfig': CASConfig
    }
    
    functions = {}
    
    while True:
        try:
            cmd = input("\n>>> ").strip()
            if cmd in ["exit()", "exit"]:
                print("Arrivederci!")
                break
            if not cmd:
                continue
            
            if '=' in cmd and '(' in cmd:
                parts = cmd.split('=', 1)
                left = parts[0].strip()
                right = parts[1].strip()
                
                if '(' in left:
                    func_name = left[:left.index('(')]
                    var_name = left[left.index('(')+1:left.index(')')]
                    
                    expr = GeoExpr(right, {var_name: Variable(var_name)})
                    func = GeoFunction(expr, var_name)
                    functions[func_name] = func
                    namespace[func_name] = func
                    print(f"{func_name}({var_name}) = {func.to_latex()}")
                    continue
            
            result = eval(cmd, namespace, functions)
            if result is not None:
                if isinstance(result, GeoExpr):
                    print(f"= {result.to_latex()}")
                elif isinstance(result, GeoFunction):
                    print(f"= {result}")
                elif isinstance(result, (int, float)):
                    if isinstance(result, float):
                        print(f"= {_float_to_latex(result)}")
                    else:
                        print(f"= {result}")
                else:
                    print(f"= {result}")
                    
        except KeyboardInterrupt:
            print("\nArrivederci!")
            break
        except Exception as e:
            print(f"Errore: {e}")


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("CAS Stile GeoGebra - Test")
    print("=" * 70)
    
    expr = sin(x)**2 + cos(x)**2
    print(f"sin^2(x) + cos^2(x) = {expr.simplify()}")
    
    print("\nPer la modalità interattiva, chiama: interactive()")