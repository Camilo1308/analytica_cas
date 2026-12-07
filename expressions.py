import cmath
import math
from typing import Dict, Tuple, List, Union, Optional

class Expr:
    # --- Metodi per permettere operazioni come: 2 * x + 5 ---
    def __add__(self, other):
        if isinstance(other, (int, float)): other = Constant(other)
        return Add(self, other)
    def __radd__(self, other): return self.__add__(other)

    def __sub__(self, other):
        if isinstance(other, (int, float)): other = Constant(other)
        return Sub(self, other)
    def __rsub__(self, other): return Sub(Constant(other), self)

    def __mul__(self, other):
        if isinstance(other, (int, float)): other = Constant(other)
        return Mul(self, other)
    def __rmul__(self, other): return self.__mul__(other)

    def __pow__(self, other):
        if isinstance(other, (int, float)): other = Constant(other)
        return Pow(self, other)
    def __rpow__(self, other): return Pow(Constant(other), self)

    def __truediv__(self, other):
        if isinstance(other, (int, float)): other = Constant(other)
        return Div(self, other)
    def __rtruediv__(self, other): return Div(Constant(other), self)

    def __neg__(self):
        return Mul(Constant(-1), self)

    # --- Firme dei Metodi ---
    def simplify(self): raise NotImplementedError()
    def evaluate(self, subs): raise NotImplementedError()
    def diff(self, var): raise NotImplementedError()
    def to_latex(self): raise NotImplementedError()
    def __eq__(self, other): raise NotImplementedError()
    
    # Metodo per lo Step-by-Step
    def diff_with_steps(self, var):
        return self.diff(var), []

    def integrate(self, var):
        raise NotImplementedError("Integrazione non implementata per questa classe")
    
    def substitute(self, old, new):
        """Sostituisce una variabile con un'espressione"""
        return _substitute_recursive(self, old, new)


# Funzione helper per sostituzione ricorsiva
def _substitute_recursive(expr, old, new):
    """Sostituisce ricorsivamente old con new nell'espressione"""
    if expr == old:
        return new
    elif isinstance(expr, (Add, Sub, Mul, Div, Pow)):
        return type(expr)(
            _substitute_recursive(expr.left, old, new),
            _substitute_recursive(expr.right, old, new)
        )
    elif hasattr(expr, 'arg'):
        return type(expr)(_substitute_recursive(expr.arg, old, new))
    elif hasattr(expr, 'argument'):
        return type(expr)(_substitute_recursive(expr.argument, old, new))
    elif hasattr(expr, 'base'):
        return type(expr)(
            _substitute_recursive(expr.base, old, new),
            _substitute_recursive(expr.exponent, old, new)
        )
    return expr


# Funzione helper per integrazione di funzioni trigonometriche lineari
def _integrate_trig_linear(trig_func, var, is_sin=True):
    """Helper per integrare sin(ax+b) o cos(ax+b)"""
    arg = trig_func.arg
    from functions import Sin, Cos  # Import locale per evitare dipendenze circolari
    
    # Caso: sin(x) o cos(x)
    if isinstance(arg, Variable) and arg.name == var:
        if is_sin:
            return Mul(Constant(-1), Cos(arg))
        else:
            return Sin(arg)
    
    # Caso: sin(kx) o cos(kx)
    elif isinstance(arg, Mul) and isinstance(arg.left, Constant) and isinstance(arg.right, Variable) and arg.right.name == var:
        k = arg.left.value
        if is_sin:
            return Mul(Constant(-1/k), Cos(arg))
        else:
            return Mul(Constant(1/k), Sin(arg))
    
    # Caso: sin(ax+b) o cos(ax+b)
    elif isinstance(arg, Add) and isinstance(arg.left, Mul) and isinstance(arg.right, Constant):
        if isinstance(arg.left.left, Constant) and isinstance(arg.left.right, Variable) and arg.left.right.name == var:
            a = arg.left.left.value
            if is_sin:
                return Mul(Constant(-1/a), Cos(arg))
            else:
                return Mul(Constant(1/a), Sin(arg))
    
    raise NotImplementedError(f"Integrazione di {trig_func.to_latex()} non implementata per argomento non lineare")


class Constant(Expr):
    def __init__(self, value, latex: Optional[str] = None):
        self.value = value
        self.latex = latex
    
    def __eq__(self, other):
        if isinstance(other, Constant):
            return abs(self.value - other.value) < 1e-10
        return False
    
    def diff(self, var): 
        return Constant(0)
    
    def diff_with_steps(self, var):
        return Constant(0), ["La derivata della costante " + self.to_latex() + " è 0"]
    
    def integrate(self, var):
        return Mul(self, Variable(var))
    
    def evaluate(self, subs): 
        return self.value
    
    def simplify(self): 
        return self
    
    def to_latex(self):
        if self.latex: return self.latex
        val = self.value
        if isinstance(val, complex):
            re, im = round(val.real, 4), round(val.imag, 4)
            if im == 0: 
                return str(int(re)) if re == int(re) else str(re)
            if re == 0:
                return f"{abs(im)}i" if im > 0 else f"-{abs(im)}i"
            return f"({re} {'+' if im > 0 else '-'} {abs(im)}i)"
        # Conversione di frazioni in LaTeX per valori float
        if isinstance(val, float) and val != int(val):
            from fractions import Fraction
            frac = Fraction(val).limit_denominator(100)
            if frac.denominator != 1 and abs(frac.numerator) < 100:
                return f"\\frac{{{frac.numerator}}}{{{frac.denominator}}}"
        return str(int(val)) if val == int(val) else str(round(val, 4))

class Variable(Expr):
    """
    Variabile simbolica, es. x, y, t.
    Confronto e hash per nome, così due Variable('x') costruite
    separatamente sono la stessa chiave in un dizionario.
    """

    def __init__(self, name):
        self.name = name

    # ------------------------------------------------------------------
    # Uguaglianza e hash (coerenti tra loro)
    # ------------------------------------------------------------------

    def __eq__(self, other):
        return isinstance(other, Variable) and self.name == other.name

    def __hash__(self):
        return hash(('Variable', self.name))

    def __repr__(self):
        return f"Variable('{self.name}')"

    def __str__(self):
        return self.name

    # ------------------------------------------------------------------
    # Valutazione
    # ------------------------------------------------------------------

    def evaluate(self, subs):
        """
        Cerca la variabile in `subs`. Prova prima per oggetto (se hashable),
        poi per nome (stringa). Solleva KeyError se non trovata.
        """
        try:
            if self in subs:
                return subs[self]
        except TypeError:
            pass
        if self.name in subs:
            return subs[self.name]
        raise KeyError(
            f"Variabile '{self.name}' non definita nell'ambiente {list(subs.keys())}"
        )

    # ------------------------------------------------------------------
    # Derivazione
    # ------------------------------------------------------------------

    def diff(self, var):
        """
        d/dx x = 1, d/dx y = 0 (con x != y).
        Accetta sia Variable che stringa come `var`.
        """
        var_name = getattr(var, 'name', var)
        if self.name == var_name:
            return Constant(1)
        return Constant(0)

    def diff_with_steps(self, var):
        """
        Restituisce (risultato, lista_di_passi).
        Passo descrittivo coerente con Add/Mul/Div.
        """
        var_name = getattr(var, 'name', var)
        result = self.diff(var)
        if self.name == var_name:
            step = f"Derivata della variabile: \\frac{{d}}{{d{var_name}}}({var_name}) = 1"
        else:
            step = f"Derivata di una costante rispetto a {var_name}: 0"
        return result, [step]

    # ------------------------------------------------------------------
    # Semplificazione
    # ------------------------------------------------------------------

    def simplify(self):
        """Una variabile è già semplificata."""
        return self

    # ------------------------------------------------------------------
    # Sostituzione (per limiti all'infinito e altre trasformazioni)
    # ------------------------------------------------------------------

    def subs(self, mapping):
        """
        Sostituisce `self` con il valore in `mapping`, se presente.
        `mapping` può essere {Variable: Expr} oppure {'x': Expr}.
        """
        # prova per oggetto
        try:
            if self in mapping:
                return mapping[self]
        except TypeError:
            pass
        # prova per nome
        if self.name in mapping:
            return mapping[self.name]
        # nessuna sostituzione: restituisci se stessa
        return self

    # ------------------------------------------------------------------
    # Integrazione
    # ------------------------------------------------------------------

    def integrate(self, var):
        """
        ∫ x dx = x²/2 ; ∫ y dx = y·x (rispetto a var).
        """
        var_name = getattr(var, 'name', var)
        if self.name == var_name:
            # ∫ x dx = x²/2
            return Div(Pow(self, Constant(2)), Constant(2))
        # ∫ y dx = y · x
        return Mul(self, Variable(var_name))

    # ------------------------------------------------------------------
    # LaTeX
    # ------------------------------------------------------------------

    def to_latex(self):
        return self.name

class Add(Expr):
    def __init__(self, left, right): 
        self.left, self.right = left, right
    
    def __eq__(self, other):
        if isinstance(other, Add):
            return (self.left == other.left and self.right == other.right) or \
                   (self.left == other.right and self.right == other.left)
        return False
    
    def diff(self, var): 
        return Add(self.left.diff(var), self.right.diff(var))
    
    def simplify(self):
        left = self.left.simplify()
        right = self.right.simplify()

        # Accorpamento numerico: Constant(a) + Constant(b) -> Constant(a+b)
        if isinstance(left, Constant) and isinstance(right, Constant):
            return Constant(left.value + right.value)

        # Gestione dello zero: f + 0 -> f
        if isinstance(left, Constant) and left.value == 0: 
            return right
        if isinstance(right, Constant) and right.value == 0: 
            return left
        
        # x + x -> 2x
        if left == right:
            return Mul(Constant(2), left)
        
        # Semplificazione di espressioni trigonometriche sin^2 + cos^2 = 1
        if isinstance(left, Pow) and isinstance(right, Pow):
            if (isinstance(left.exponent, Constant) and left.exponent.value == 2 and
                isinstance(right.exponent, Constant) and right.exponent.value == 2):
                try:
                    from functions import Sin, Cos
                    if hasattr(left.base, 'arg') and hasattr(right.base, 'arg'):
                        if left.base.arg == right.base.arg:
                            if (isinstance(left.base, Sin) and isinstance(right.base, Cos)) or \
                               (isinstance(left.base, Cos) and isinstance(right.base, Sin)):
                                return Constant(1)
                except ImportError:
                    pass
        
        return Add(left, right)
    
    def diff_with_steps(self, var):
        l_res, l_steps = self.left.diff_with_steps(var)
        r_res, r_steps = self.right.diff_with_steps(var)
        step = "Regola della somma: (f + g)' = f' + g'"
        return Add(l_res, r_res), l_steps + r_steps + [step]
    
    def integrate(self, var):
        return Add(self.left.integrate(var), self.right.integrate(var))
    
    def evaluate(self, subs): 
        return self.left.evaluate(subs) + self.right.evaluate(subs)
    
    def to_latex(self): 
        left_latex = self.left.to_latex()
        right_latex = self.right.to_latex()
        
        # Se il right inizia con '-', mostra come sottrazione
        if right_latex.startswith('-'):
            return f"{left_latex} {right_latex}"
        
        # Usa \; per forzare spazi visibili attorno al +
        return f"{left_latex} \\; + \\; {right_latex}"

class Mul(Expr):
    def __init__(self, left, right): 
        self.left, self.right = left, right
    
    def __eq__(self, other):
        if isinstance(other, Mul):
            return (self.left == other.left and self.right == other.right) or \
                   (self.left == other.right and self.right == other.left)
        return False
    
    def diff(self, var): 
        return Add(Mul(self.left.diff(var), self.right), Mul(self.left, self.right.diff(var)))
    
    def simplify(self):
        left = self.left.simplify()
        right = self.right.simplify()

        # Accorpamento numerico
        if isinstance(left, Constant) and isinstance(right, Constant):
            return Constant(left.value * right.value)

        # Gestione dello zero
        if (isinstance(left, Constant) and left.value == 0) or \
           (isinstance(right, Constant) and right.value == 0):
            return Constant(0)

        # Gestione dell'unità
        if isinstance(left, Constant) and left.value == 1: 
            return right
        if isinstance(right, Constant) and right.value == 1: 
            return left
        
        # Gestione di -1
        if isinstance(left, Constant) and left.value == -1:
            return Mul(Constant(-1), right).simplify()
        if isinstance(right, Constant) and right.value == -1:
            return Mul(Constant(-1), left).simplify()
        
        # Semplificazione di sin(2x) = 2 sin x cos x
        try:
            from functions import Sin, Cos
            if isinstance(left, Constant) and left.value == 2 and isinstance(right, Mul):
                m_left, m_right = right.left, right.right
                if (isinstance(m_left, Sin) and isinstance(m_right, Cos)) or \
                   (isinstance(m_left, Cos) and isinstance(m_right, Sin)):
                    if hasattr(m_left, 'arg') and hasattr(m_right, 'arg') and m_left.arg == m_right.arg:
                        return Sin(Mul(Constant(2), m_left.arg))
                        
            if isinstance(left, Mul) and isinstance(left.left, Constant) and left.left.value == 2:
                m_left = left.right
                if (isinstance(m_left, Sin) and isinstance(right, Cos)) or \
                   (isinstance(m_left, Cos) and isinstance(right, Sin)):
                    if hasattr(m_left, 'arg') and hasattr(right, 'arg') and m_left.arg == right.arg:
                        return Sin(Mul(Constant(2), m_left.arg))
        except ImportError:
            pass
        
        return Mul(left, right)
    
    def diff_with_steps(self, var):
        l_res, l_steps = self.left.diff_with_steps(var)
        r_res, r_steps = self.right.diff_with_steps(var)
        step = "Regola del prodotto: \\frac{d}{d" + var + "}(u \\cdot v) = u'v + uv'"
        return Add(Mul(l_res, self.right), Mul(self.left, r_res)), l_steps + r_steps + [step]
    
    def integrate(self, var):
        if isinstance(self.left, Constant): 
            return Mul(self.left, self.right.integrate(var))
        if isinstance(self.right, Constant): 
            return Mul(self.left.integrate(var), self.right)
        raise NotImplementedError("Integrazione per parti non implementata")
    
    def evaluate(self, subs): 
        return self.left.evaluate(subs) * self.right.evaluate(subs)
    
    def to_latex(self): 
        left_latex = self.left.to_latex()
        right_latex = self.right.to_latex()
        
        # Gestione -1
        if isinstance(self.left, Constant) and self.left.value == -1:
            return f"-{right_latex}"
        if isinstance(self.right, Constant) and self.right.value == -1:
            return f"-{left_latex}"
        
        # Costante * Variabile (es. 2x): nessun separatore
        if isinstance(self.left, Constant) and isinstance(self.right, Variable):
            return f"{left_latex}{right_latex}"
        if isinstance(self.left, Variable) and isinstance(self.right, Constant):
            return f"{right_latex}{left_latex}"
        
        # Costante * Funzione (es. 2 sin(x)): spazio
        if isinstance(self.left, Constant) and not isinstance(self.right, Constant):
            return f"{left_latex} {right_latex}"
        if isinstance(self.right, Constant) and not isinstance(self.left, Constant):
            return f"{right_latex} {left_latex}"
        
        # Due espressioni non costanti: usa \cdot con spazi
        return f"{left_latex} \\, \\cdot \\, {right_latex}"

class Div(Expr):
    def __init__(self, left, right): 
        self.left, self.right = left, right
    
    def __eq__(self, other):
        return isinstance(other, Div) and self.left == other.left and self.right == other.right
    
    def diff(self, var):
        num = Sub(Mul(self.left.diff(var), self.right), Mul(self.left, self.right.diff(var)))
        return Div(num, Pow(self.right, Constant(2)))
    
    def diff_with_steps(self, var):
        l_res, l_steps = self.left.diff_with_steps(var)
        r_res, r_steps = self.right.diff_with_steps(var)
        step = "Regola del quoziente: \\frac{d}{d" + var + "}(\\frac{u}{v}) = \\frac{u'v - uv'}{v^2}"
        return Div(Sub(Mul(l_res, self.right), Mul(self.left, r_res)), Pow(self.right, Constant(2))), l_steps + r_steps + [step]
    
    def simplify(self):
        left = self.left.simplify()
        right = self.right.simplify()
        
        if isinstance(right, Constant) and right.value == 1:
            return left
        
        if isinstance(left, Constant) and isinstance(right, Constant):
            return Constant(left.value / right.value)
        
        return Div(left, right)
    
    def integrate(self, var):
        if isinstance(self.right, Constant):
            return Mul(Div(Constant(1), self.right), self.left.integrate(var))
        raise NotImplementedError("Integrazione di un quoziente non implementata")
    
    def evaluate(self, subs): 
        return self.left.evaluate(subs) / self.right.evaluate(subs)
    
    def to_latex(self): 
        return f"\\frac{{{self.left.to_latex()}}}{{{self.right.to_latex()}}}"

class Pow(Expr):
    def __init__(self, base, exp): 
        self.base, self.exponent = base, exp
    
    def __eq__(self, other):
        return isinstance(other, Pow) and self.base == other.base and self.exponent == other.exponent
    
    def diff(self, var):
        if isinstance(self.exponent, Constant):
            n = self.exponent.value
            if n == 0:
                return Constant(0)
            return Mul(Mul(Constant(n), Pow(self.base, Constant(n - 1))), self.base.diff(var))
        # Regola generale per f(x)^g(x): d/dx = f^g * (g' * ln(f) + g * f'/f)
        return Mul(self, Add(
            Mul(self.exponent.diff(var), Ln(self.base)),
            Mul(self.exponent, Div(self.base.diff(var), self.base))
        ))
    
    def simplify(self):
        base = self.base.simplify()
        exp = self.exponent.simplify()
        
        # x^0 = 1
        if isinstance(exp, Constant) and exp.value == 0:
            return Constant(1)
        
        # x^1 = x
        if isinstance(exp, Constant) and exp.value == 1:
            return base
        
        # 0^x = 0 (per x > 0)
        if isinstance(base, Constant) and base.value == 0:
            if isinstance(exp, Constant) and exp.value > 0:
                return Constant(0)
        
        # 1^x = 1
        if isinstance(base, Constant) and base.value == 1:
            return Constant(1)
        
        return Pow(base, exp)
    
    def diff_with_steps(self, var):
        if isinstance(self.exponent, Constant):
            n = self.exponent.value
            b_res, b_steps = self.base.diff_with_steps(var)
            step = "Regola della potenza: (u^{" + str(n) + "})' = " + str(n) + "u^{" + str(n-1) + "} \\cdot u'"
            return Mul(Mul(Constant(n), Pow(self.base, Constant(n-1))), b_res), b_steps + [step]
        else:
            b_res, b_steps = self.base.diff_with_steps(var)
            e_res, e_steps = self.exponent.diff_with_steps(var)
            step = "Regola della potenza con esponente variabile: (u^v)' = u^v (v' \\ln(u) + v u'/u)"
            result = Mul(self, Add(
                Mul(e_res, Ln(self.base)),
                Mul(self.exponent, Div(b_res, self.base))
            ))
            return result, b_steps + e_steps + [step]
    
    def integrate(self, var):
        # Integrazione standard: ∫ x^n dx = x^(n+1)/(n+1)
        if isinstance(self.base, Variable) and self.base.name == var and isinstance(self.exponent, Constant):
            n = self.exponent.value
            if n == -1:
                return Ln(Abs(self.base))
            return Div(Pow(self.base, Constant(n+1)), Constant(n+1))
        
        # Integrazione di sin^2(x) e cos^2(x)
        try:
            from functions import Sin, Cos
            if isinstance(self.base, Sin) and isinstance(self.exponent, Constant) and self.exponent.value == 2:
                u = self.base.arg
                term1 = Mul(Constant(0.5), Variable(var))
                term2 = Mul(Constant(0.5), _integrate_trig_linear(Cos(Mul(Constant(2), u)), var, is_sin=False))
                return Sub(term1, term2)

            if isinstance(self.base, Cos) and isinstance(self.exponent, Constant) and self.exponent.value == 2:
                u = self.base.arg
                term1 = Mul(Constant(0.5), Variable(var))
                term2 = Mul(Constant(0.5), _integrate_trig_linear(Cos(Mul(Constant(2), u)), var, is_sin=False))
                return Add(term1, term2)
        except ImportError:
            pass
        
        raise NotImplementedError("Integrazione per potenze non standard non implementata")
    
    def evaluate(self, subs): 
        return self.base.evaluate(subs) ** self.exponent.evaluate(subs)
    
    def to_latex(self): 
        base_latex = self.base.to_latex()
        exp_latex = self.exponent.to_latex()
        
        # Formattazione speciale per funzioni trigonometriche
        try:
            from functions import Sin, Cos, Tan, Ln
            if isinstance(self.base, (Sin, Cos, Tan, Ln)):
                func_name = self.base.__class__.__name__.lower()
                # Gestione speciale per ln -> \ln
                if func_name == 'ln':
                    func_name = 'ln'
                # Formatta come \sin^{2}(x) invece di \sin(x)^{2}
                return f"\\{func_name}^{{{exp_latex}}}({self.base.arg.to_latex()})"
        except ImportError:
            pass
        
        # Per potenze di espressioni complesse, aggiungi parentesi
        if isinstance(self.base, (Add, Sub, Div, Mul)) and not isinstance(self.base, (Constant, Variable)):
            base_latex = f"\\left({base_latex}\\right)"
        
        # Per esponenti frazionari o complessi, usa parentesi
        if isinstance(self.exponent, (Add, Sub, Div, Mul)):
            exp_latex = f"\\left({exp_latex}\\right)"
        
        return f"{base_latex}^{{{exp_latex}}}"

class Sub(Expr):
    def __init__(self, left, right): 
        self.left, self.right = left, right
    
    def __eq__(self, other):
        return isinstance(other, Sub) and self.left == other.left and self.right == other.right
    
    def diff(self, var): 
        return Sub(self.left.diff(var), self.right.diff(var))
    
    def simplify(self):
        left = self.left.simplify()
        right = self.right.simplify()
        
        # f - 0 = f
        if isinstance(right, Constant) and right.value == 0:
            return left
        
        # 0 - f = -f
        if isinstance(left, Constant) and left.value == 0:
            return Mul(Constant(-1), right)
        
        return Sub(left, right)
    
    def diff_with_steps(self, var):
        l_res, l_steps = self.left.diff_with_steps(var)
        r_res, r_steps = self.right.diff_with_steps(var)
        step = "Regola della sottrazione: (f - g)' = f' - g'"
        return Sub(l_res, r_res), l_steps + r_steps + [step]
    
    def integrate(self, var): 
        return Sub(self.left.integrate(var), self.right.integrate(var))
    
    def evaluate(self, subs): 
        return self.left.evaluate(subs) - self.right.evaluate(subs)
    
    def to_latex(self): 
        left_latex = self.left.to_latex()
        right_latex = self.right.to_latex()
        
        if right_latex.startswith('-'):
            return f"{left_latex} \\; + \\; {right_latex[1:]}"
        
        return f"{left_latex} \\; - \\; {right_latex}"

class Abs(Expr):
    def __init__(self, argument): 
        self.argument = argument
    
    def __eq__(self, other):
        return isinstance(other, Abs) and self.argument == other.argument
    
    def evaluate(self, subs): 
        val = self.argument.evaluate(subs)
        if isinstance(val, complex):
            return abs(val)
        return abs(val)
    
    def simplify(self):
        arg = self.argument.simplify()
        # |0| = 0
        if isinstance(arg, Constant) and arg.value == 0:
            return Constant(0)
        return Abs(arg)
    
    def diff(self, var):
        # d/dx |u| = (u/|u|) * u', con u != 0
        return Mul(Div(self.argument, Abs(self.argument)), self.argument.diff(var))
    
    def diff_with_steps(self, var):
        arg_res, arg_steps = self.argument.diff_with_steps(var)
        step = "Derivata del valore assoluto: \\frac{d}{d" + var + "}|u| = \\frac{u}{|u|} \\cdot u'"
        return Mul(Div(self.argument, Abs(self.argument)), arg_res), arg_steps + [step]
    
    def to_latex(self): 
        return f"\\left|{self.argument.to_latex()}\\right|"

class Ln(Expr):
    """Logaritmo naturale (base e)"""
    def __init__(self, argument):
        self.argument = argument
    
    def __eq__(self, other):
        return isinstance(other, Ln) and self.argument == other.argument
    
    def evaluate(self, subs):
        val = self.argument.evaluate(subs)
        if isinstance(val, complex):
            return cmath.log(val)
        return math.log(val) if val > 0 else float('nan')
    
    def simplify(self):
        arg = self.argument.simplify()
        
        # ln(1) = 0
        if isinstance(arg, Constant) and abs(arg.value - 1) < 1e-10:
            return Constant(0)
        
        # ln(e) = 1
        try:
            if arg == Euler:
                return Constant(1)
        except NameError:
            pass
        
        # ln(e^x) = x
        if isinstance(arg, Exp):
            return arg.arg
        
        return Ln(arg)
    
    def diff(self, var):
        return Div(self.argument.diff(var), self.argument)
    
    def diff_with_steps(self, var):
        arg_res, arg_steps = self.argument.diff_with_steps(var)
        step = "Regola del logaritmo naturale: \\frac{d}{d" + var + "}\\ln(u) = \\frac{u'}{" + self.argument.to_latex() + "}"
        return Div(arg_res, self.argument), arg_steps + [step]
    
    def integrate(self, var):
        # ∫ ln(x) dx = x ln(x) - x + C
        if isinstance(self.argument, Variable) and self.argument.name == var:
            return Sub(Mul(self.argument, Ln(self.argument)), self.argument)
        raise NotImplementedError("Integrazione di logaritmo di funzione non implementata")
    
    def to_latex(self):
        return f"\\ln({self.argument.to_latex()})"

# Alias per compatibilità con functions.py
Log = Ln

# Classe Exp per l'esponenziale (riferimento circolare risolto)
class Exp(Expr):
    """Funzione esponenziale e^x"""
    def __init__(self, argument):
        self.argument = argument
    
    def __eq__(self, other):
        return isinstance(other, Exp) and self.argument == other.argument
    
    def evaluate(self, subs):
        val = self.argument.evaluate(subs)
        if isinstance(val, complex):
            return cmath.exp(val)
        return math.exp(val)
    
    def simplify(self):
        arg = self.argument.simplify()
        
        # e^0 = 1
        if isinstance(arg, Constant) and arg.value == 0:
            return Constant(1)
        
        return Exp(arg)
    
    def diff(self, var):
        return Mul(self, self.argument.diff(var))
    
    def diff_with_steps(self, var):
        arg_res, arg_steps = self.argument.diff_with_steps(var)
        step = "Derivata dell'esponenziale: \\frac{d}{d" + var + "}e^{u} = e^{u} \\cdot u'"
        return Mul(self, arg_res), arg_steps + [step]
    
    def to_latex(self):
        return f"e^{{{self.argument.to_latex()}}}"

# Costanti globali
Pi = Constant(cmath.pi, "\\pi")
Euler = Constant(cmath.e, "e")
E = Euler  # Alias

# Helper per creare espressioni rapidamente
def X():
    return Variable("x")

def Y():
    return Variable("y")

def Z():
    return Variable("z")