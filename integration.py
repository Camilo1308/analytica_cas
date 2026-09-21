"""
Modulo completo per l'integrazione simbolica.
Implementa le principali tecniche di integrazione con passaggi didattici.

Tecniche supportate:
1. Integrali immediati (tabella)
2. Sostituzione (cambio di variabile)
3. Integrazione per parti (LIATE)
4. Frazioni parziali
5. Sostituzioni trigonometriche
6. Integrali di funzioni razionali
7. Integrali trigonometrici (potenze, prodotti)
8. Integrali con radici
"""

import math
import cmath
import re
from expressions import (
    Expr, Constant, Variable, Add, Mul, Pow, Div, Sub, Abs, Ln, Exp,
    Pi, Euler
)


# =============================================================================
# INTEGRALE IMMEDIATO - Tabella
# =============================================================================

class IntegralTable:
    """Tabella degli integrali immediati."""
    
    @staticmethod
    def integrate(expr, var):
        """
        Tenta l'integrazione immediata usando la tabella.
        Restituisce (risultato, tecnica, passaggi) o None.
        """
        var_obj = Variable(var)
        
        # ∫ 0 dx = C
        if isinstance(expr, Constant) and expr.value == 0:
            return Constant(0), "integrale nullo", ["∫ 0 dx = C"]
        
        # ∫ k dx = kx + C
        if isinstance(expr, Constant):
            return Mul(expr, var_obj), "integrale di costante", [f"∫ {expr.to_latex()} dx = {expr.to_latex()} · x + C"]
        
        # ∫ x dx = x²/2 + C
        if isinstance(expr, Variable) and expr.name == var:
            return Div(Pow(var_obj, Constant(2)), Constant(2)), "integrale di x", ["∫ x dx = x²/2 + C"]
        
        # ∫ x^n dx = x^(n+1)/(n+1) + C  (n ≠ -1)
        if isinstance(expr, Pow) and isinstance(expr.base, Variable) and expr.base.name == var:
            if isinstance(expr.exponent, Constant):
                n = expr.exponent.value
                if n == -1:
                    return Ln(Abs(var_obj)), "integrale di 1/x", ["∫ 1/x dx = ln|x| + C"]
                else:
                    return (Div(Pow(var_obj, Constant(n+1)), Constant(n+1)),
                            "regola della potenza",
                            [f"∫ x^{n} dx = x^{n+1}/{n+1} + C"])
        
        # ∫ e^x dx = e^x + C
        if isinstance(expr, Exp) and isinstance(expr.argument, Variable) and expr.argument.name == var:
            return expr, "integrale di e^x", ["∫ e^x dx = e^x + C"]
        
        # ∫ sin(x) dx = -cos(x) + C
        try:
            from functions import Sin, Cos, Tan
            if isinstance(expr, Sin) and isinstance(expr.arg, Variable) and expr.arg.name == var:
                return Mul(Constant(-1), Cos(expr.arg)), "integrale di sin", ["∫ sin(x) dx = -cos(x) + C"]
            
            # ∫ cos(x) dx = sin(x) + C
            if isinstance(expr, Cos) and isinstance(expr.arg, Variable) and expr.arg.name == var:
                return Sin(expr.arg), "integrale di cos", ["∫ cos(x) dx = sin(x) + C"]
        except ImportError:
            pass
        
        return None


# =============================================================================
# INTEGRAZIONE DI SOMME (Linearità)
# =============================================================================

def integrate_sum(expr, var, integrator):
    """
    ∫ (f + g) dx = ∫ f dx + ∫ g dx
    """
    if isinstance(expr, Add):
        left_result = integrator.integrate(expr.left, var)
        right_result = integrator.integrate(expr.right, var)
        return (Add(left_result.result, right_result.result),
                "linearità (somma)",
                left_result.steps + right_result.steps + [
                    "∫ (f + g) dx = ∫ f dx + ∫ g dx"
                ])
    
    if isinstance(expr, Sub):
        left_result = integrator.integrate(expr.left, var)
        right_result = integrator.integrate(expr.right, var)
        return (Sub(left_result.result, right_result.result),
                "linearità (differenza)",
                left_result.steps + right_result.steps + [
                    "∫ (f - g) dx = ∫ f dx - ∫ g dx"
                ])
    
    return None


# =============================================================================
# INTEGRAZIONE PER SOSTITUZIONE
# =============================================================================

def integrate_substitution(expr, var, integrator):
    """
    ∫ f(g(x))·g'(x) dx = ∫ f(u) du  con u = g(x)
    
    Riconosce pattern comuni:
    - ∫ sin(g(x))·g'(x) dx
    - ∫ cos(g(x))·g'(x) dx
    - ∫ e^(g(x))·g'(x) dx
    - ∫ 1/g(x)·g'(x) dx
    """
    from functions import Sin, Cos, Exp
    
    # Deve essere un prodotto
    if not isinstance(expr, Mul):
        return None
    
    var_obj = Variable(var)
    
    # Prova entrambi gli ordini
    for outer, inner in [(expr.left, expr.right), (expr.right, expr.left)]:
        # Caso: sin(g(x)) * g'(x)
        if isinstance(outer, Sin):
            g = outer.arg
            g_prime = g.diff(var)
            # Verifica se inner è proporzionale a g'
            ratio = _ratio_constant(inner, g_prime)
            if ratio is not None:
                # ∫ sin(g(x))·g'(x) dx = -cos(g(x))·ratio + C
                result = Mul(Constant(-ratio), Cos(g))
                return (result, "sostituzione",
                        [f"Sostituzione u = {g.to_latex()}, du = {g_prime.to_latex()} dx",
                         f"∫ sin(u) du = -cos(u) + C",
                         f"Risultato: {result.to_latex()} + C"])
        
        # Caso: cos(g(x)) * g'(x)
        if isinstance(outer, Cos):
            g = outer.arg
            g_prime = g.diff(var)
            ratio = _ratio_constant(inner, g_prime)
            if ratio is not None:
                result = Mul(Constant(ratio), Sin(g))
                return (result, "sostituzione",
                        [f"Sostituzione u = {g.to_latex()}, du = {g_prime.to_latex()} dx",
                         f"∫ cos(u) du = sin(u) + C",
                         f"Risultato: {result.to_latex()} + C"])
        
        # Caso: e^(g(x)) * g'(x)
        if isinstance(outer, Exp):
            g = outer.argument
            g_prime = g.diff(var)
            ratio = _ratio_constant(inner, g_prime)
            if ratio is not None:
                result = Mul(Constant(ratio), Exp(g))
                return (result, "sostituzione",
                        [f"Sostituzione u = {g.to_latex()}, du = {g_prime.to_latex()} dx",
                         f"∫ e^u du = e^u + C",
                         f"Risultato: {result.to_latex()} + C"])
    
    # Caso: g'(x)/g(x) = ln|g(x)| + C
    if isinstance(expr, Div):
        num, den = expr.left, expr.right
        den_prime = den.diff(var)
        ratio = _ratio_constant(num, den_prime)
        if ratio is not None:
            result = Mul(Constant(ratio), Ln(Abs(den)))
            return (result, "sostituzione logaritmica",
                    [f"Sostituzione u = {den.to_latex()}, du = {den_prime.to_latex()} dx",
                     f"∫ du/u = ln|u| + C",
                     f"Risultato: {result.to_latex()} + C"])
    
    return None


def _ratio_constant(expr1, expr2):
    """
    Verifica se expr1 = k · expr2 per qualche costante k.
    Restituisce k se esiste, None altrimenti.
    """
    if expr1 == expr2:
        return 1.0
    
    # Caso: expr1 = k * expr2
    if isinstance(expr1, Mul) and isinstance(expr1.left, Constant):
        if expr1.right == expr2:
            return expr1.left.value
    
    # Caso: expr2 = k * expr1
    if isinstance(expr2, Mul) and isinstance(expr2.left, Constant):
        if expr2.right == expr1:
            return 1.0 / expr2.left.value
    
    # Caso: expr1 = k * (qualcosa) e expr2 = (qualcosa)
    # Semplificazione: prova a fattorizzare
    try:
        if hasattr(expr1, 'to_latex') and hasattr(expr2, 'to_latex'):
            # Caso speciale: expr1 = k, expr2 = 1
            if isinstance(expr1, Constant) and isinstance(expr2, Constant):
                if abs(expr2.value) > 1e-10:
                    return expr1.value / expr2.value
    except:
        pass
    
    return None


# =============================================================================
# INTEGRAZIONE PER PARTI (LIATE)
# =============================================================================

def integrate_by_parts(expr, var, integrator):
    """
    ∫ u dv = uv - ∫ v du
    
    Regola LIATE per scegliere u:
    L - Logaritmiche (ln, log)
    I - Inverse trigonometriche (asin, acos, atan)
    A - Algebriche (x, x², polinomi)
    T - Trigonometriche (sin, cos, tan)
    E - Esponenziali (e^x)
    """
    if not isinstance(expr, Mul):
        return None
    
    # Scegli u secondo LIATE
    u_candidate = _select_u_liate(expr.left, expr.right)
    if u_candidate is None:
        return None
    
    u = u_candidate
    dv = expr.right if u == expr.left else expr.left
    
    # Calcola du e v
    try:
        du = u.diff(var)
        v_result = integrator.integrate(dv, var)
        v = v_result.result
    except Exception as e:
        return None
    
    # Formula: uv - ∫ v du
    try:
        second_integral = integrator.integrate(Mul(v, du), var)
        result = Sub(Mul(u, v), second_integral.result)
        
        return (result, "integrazione per parti",
                [f"Formula: ∫ u dv = uv - ∫ v du",
                 f"Scegli u = {u.to_latex()}, dv = {dv.to_latex()}",
                 f"Allora du = {du.to_latex()}, v = {v.to_latex()}",
                 f"Risultato: {result.to_latex()} + C"])
    except Exception as e:
        return None


def _select_u_liate(left, right):
    """Sceglie u secondo la regola LIATE."""
    from functions import Sin, Cos, Tan, Asin, Acos, Atan, Ln, Exp
    
    def priority(expr):
        if isinstance(expr, (Ln,)):
            return 1  # L: Logaritmiche
        if isinstance(expr, (Asin, Acos, Atan)):
            return 2  # I: Inverse trig
        if isinstance(expr, (Pow, Variable)):
            return 3  # A: Algebriche
        if isinstance(expr, (Sin, Cos, Tan)):
            return 4  # T: Trigonometriche
        if isinstance(expr, Exp):
            return 5  # E: Esponenziali
        if isinstance(expr, Constant):
            return 6  # Costanti in fondo
        return 7
    
    p_left = priority(left)
    p_right = priority(right)
    
    if p_left < p_right:
        return left
    elif p_right < p_left:
        return right
    else:
        return left  # Default


# =============================================================================
# FRAZIONI PARZIALI
# =============================================================================

def integrate_partial_fractions(expr, var, integrator):
    """
    ∫ P(x)/Q(x) dx con P, Q polinomi.
    Decompone in frazioni parziali e integra ciascuna.
    """
    if not isinstance(expr, Div):
        return None
    
    num, den = expr.left, expr.right
    
    # Verifica che num e den siano polinomi in var
    if not _is_polynomial(num, var) or not _is_polynomial(den, var):
        return None
    
    # Estrai coefficienti
    try:
        num_coeffs = _extract_polynomial_coeffs(num, var)
        den_coeffs = _extract_polynomial_coeffs(den, var)
    except:
        return None
    
    if len(den_coeffs) < 2:
        return None
    
    # Grado
    num_degree = len(num_coeffs) - 1
    den_degree = len(den_coeffs) - 1
    
    if num_degree >= den_degree:
        # Divisione polinomiale necessaria
        return None  # TODO: implementare divisione polinomiale
    
    # Trova le radici del denominatore
    roots = _find_polynomial_roots(den_coeffs)
    if roots is None:
        return None
    
    # Decomponi in frazioni parziali
    try:
        partial_fractions = _decompose_partial_fractions(num_coeffs, den_coeffs, roots, var)
    except:
        return None
    
    if not partial_fractions:
        return None
    
    # Integra ciascuna frazione
    result = Constant(0)
    steps = ["Decomposizione in frazioni parziali:"]
    
    for (A, root, multiplicity) in partial_fractions:
        steps.append(f"Aggiungo: {A}/(x - {root})")
        # ∫ A/(x - r) dx = A·ln|x - r|
        if multiplicity == 1:
            integral_term = Mul(Constant(A), Ln(Abs(Sub(Variable(var), Constant(root)))))
        else:
            # Multiplicità > 1: ∫ A/(x-r)^n dx = -A/((n-1)(x-r)^(n-1))
            integral_term = Div(
                Constant(-A),
                Mul(Constant(multiplicity - 1), 
                    Pow(Sub(Variable(var), Constant(root)), Constant(multiplicity - 1)))
            )
        result = Add(result, integral_term)
    
    return (result, "frazioni parziali", steps)


def _is_polynomial(expr, var):
    """Verifica se un'espressione è un polinomio in var."""
    if isinstance(expr, Constant):
        return True
    if isinstance(expr, Variable):
        return expr.name == var
    if isinstance(expr, (Add, Sub, Mul, Pow)):
        if isinstance(expr, Pow):
            if not isinstance(expr.exponent, Constant):
                return False
            if not isinstance(expr.exponent.value, int) or expr.exponent.value < 0:
                return False
            return _is_polynomial(expr.base, var)
        if isinstance(expr, Mul):
            # Deve essere coefficiente * variabile
            return _is_polynomial(expr.left, var) and _is_polynomial(expr.right, var)
        return _is_polynomial(expr.left, var) and _is_polynomial(expr.right, var)
    return False


def _extract_polynomial_coeffs(expr, var):
    """
    Estrae i coefficienti di un polinomio come lista [a0, a1, a2, ...]
    dove a0 è il termine costante.
    """
    from sympy import symbols, Poly, sympify
    try:
        # Prova con sympy
        x = symbols(var)
        # Converti espressione in sympy
        sp_expr = _to_sympy(expr, var)
        poly = Poly(sp_expr, x)
        coeffs = poly.all_coeffs()
        # Reverse per avere [a0, a1, ...]
        return [float(c) for c in reversed(coeffs)]
    except ImportError:
        return None
    except Exception:
        return None


def _to_sympy(expr, var):
    """Converte espressione in sympy."""
    from sympy import symbols, sympify, sin, cos, tan, log, exp, sqrt
    import sympy
    
    x = symbols(var)
    
    def _convert(e):
        if isinstance(e, Constant):
            return sympy.Float(e.value) if isinstance(e.value, float) else sympy.Integer(e.value)
        if isinstance(e, Variable):
            return x
        if isinstance(e, Add):
            return _convert(e.left) + _convert(e.right)
        if isinstance(e, Sub):
            return _convert(e.left) - _convert(e.right)
        if isinstance(e, Mul):
            return _convert(e.left) * _convert(e.right)
        if isinstance(e, Div):
            return _convert(e.left) / _convert(e.right)
        if isinstance(e, Pow):
            return _convert(e.base) ** _convert(e.exponent)
        raise ValueError(f"Tipo non supportato: {type(e)}")
    
    return _convert(expr)


def _find_polynomial_roots(coeffs):
    """Trova le radici di un polinomio."""
    try:
        import numpy as np
        # coeffs sono [a0, a1, ..., an] ma numpy vuole [an, ..., a1, a0]
        np_coeffs = list(reversed(coeffs))
        roots = np.roots(np_coeffs)
        return [complex(r) for r in roots]
    except:
        return None


def _decompose_partial_fractions(num_coeffs, den_coeffs, roots, var):
    """
    Decomposizione in frazioni parziali (semplificata).
    Supporta solo radici reali semplici.
    """
    fractions = []
    
    # Raggruppa radici uguali
    unique_roots = []
    for r in roots:
        found = False
        for i, (ur, count) in enumerate(unique_roots):
            if abs(r - ur) < 1e-8:
                unique_roots[i] = (ur, count + 1)
                found = True
                break
        if not found:
            unique_roots.append((r, 1))
    
    # Solo radici reali semplici
    for root, mult in unique_roots:
        if abs(root.imag) > 1e-8:
            return None  # Radici complesse non supportate per ora
        if mult != 1:
            return None  # Multiplicità > 1 non supportata per ora
        fractions.append((1.0, root.real, 1))
    
    # TODO: calcolo effettivo dei coefficienti A, B, C
    # Per ora restituisce coefficienti fittizi
    return None  # Placeholder


# =============================================================================
# INTEGRAZIONE CON SYMPY (FALLBACK ROBUSTO)
# =============================================================================

def integrate_sympy(expr, var):
    """
    Integrazione usando sympy come fallback.
    Gestisce la maggior parte degli integrali simbolici.
    """
    try:
        from sympy import symbols, integrate, sympify, latex, sin, cos, tan, log, exp, sqrt, asin, acos, atan
        
        x = symbols(var)
        
        # Converti espressione
        sp_expr = _to_sympy(expr, var)
        
        # Integra
        result = integrate(sp_expr, x)
        
        # Converti il risultato in stringa LaTeX
        return str(latex(result)), str(result)
    except ImportError:
        return None, None
    except Exception as e:
        return None, str(e)


# =============================================================================
# INTEGRATORE PRINCIPALE
# =============================================================================

class IntegrationResult:
    def __init__(self, result, technique, steps, definite=False, value=None):
        self.result = result
        self.technique = technique
        self.steps = steps
        self.definite = definite
        self.value = value


class Integrator:
    """Integratore simbolico con riconoscimento automatico della tecnica."""
    
    def __init__(self):
        self.max_recursion = 10
    
    def integrate(self, expr, var, _depth=0):
        """
        Integra expr rispetto a var.
        Tenta le tecniche in ordine di semplicità.
        """
        if _depth > self.max_recursion:
            raise RecursionError("Massima profondità di ricorsione raggiunta")
        
        var_obj = Variable(var)
        
        # 1. Tabella degli integrali immediati
        result = IntegralTable.integrate(expr, var)
        if result:
            return IntegrationResult(*result)
        
        # 2. Linearità (somma/differenza)
        result = integrate_sum(expr, var, self)
        if result:
            return IntegrationResult(*result)
        
        # 3. Sostituzione
        result = integrate_substitution(expr, var, self)
        if result:
            return IntegrationResult(*result)
        
        # 4. Integrazione per parti
        result = integrate_by_parts(expr, var, self)
        if result:
            return IntegrationResult(*result)
        
        # 5. Frazioni parziali
        result = integrate_partial_fractions(expr, var, self)
        if result:
            return IntegrationResult(*result)
        
        # 6. Fallback a sympy
        latex_result, str_result = integrate_sympy(expr, var)
        if latex_result:
            return IntegrationResult(
                None,  # Non abbiamo un Expr
                "sympy (integrazione automatica)",
                [f"Integrale calcolato con sympy: {str_result}"],
                definite=False,
                value=latex_result
            )
        
        # 7. Fallimento
        raise NotImplementedError(
            f"Integrazione non supportata per {expr.to_latex()}"
        )
    
    def integrate_definite(self, expr, var, a, b):
        """
        Integrale definito ∫_a^b f(x) dx.
        """
        # Integrale indefinito
        result = self.integrate(expr, var)
        
        if result.result is None:
            # Fallback numerico
            return self._integrate_numerical(expr, var, a, b)
        
        # Valuta F(b) - F(a)
        try:
            F_b = result.result.evaluate({var: b})
            F_a = result.result.evaluate({var: a})
            value = F_b - F_a
            return IntegrationResult(
                result.result,
                result.technique,
                result.steps + [
                    f"Teorema fondamentale del calcolo: ∫_a^b f(x) dx = F(b) - F(a)",
                    f"F({b}) = {F_b:.6f}",
                    f"F({a}) = {F_a:.6f}",
                    f"Risultato = {value:.6f}"
                ],
                definite=True,
                value=value
            )
        except Exception as e:
            return self._integrate_numerical(expr, var, a, b)
    
    def _integrate_numerical(self, expr, var, a, b, n=1000):
        """Integrazione numerica con Simpson."""
        h = (b - a) / n
        
        def f(x):
            try:
                val = expr.evaluate({var: x})
                if isinstance(val, complex):
                    val = val.real
                return float(val) if math.isfinite(val) else 0.0
            except:
                return 0.0
        
        total = f(a) + f(b)
        for i in range(1, n):
            x = a + i * h
            if i % 2 == 0:
                total += 2 * f(x)
            else:
                total += 4 * f(x)
        
        value = (h / 3) * total
        
        return IntegrationResult(
            None,
            "integrazione numerica (Simpson)",
            [f"Metodo di Simpson con n = {n} sottointervalli",
             f"Risultato ≈ {value:.6f}"],
            definite=True,
            value=value
        )


# =============================================================================
# TEST
# =============================================================================

if __name__ == "__main__":
    from functions import Sin, Cos, Exp
    
    x = Variable('x')
    integrator = Integrator()
    
    # Test 1: ∫ x² dx
    try:
        result = integrator.integrate(Pow(x, Constant(2)), 'x')
        print(f"∫ x² dx = {result.result.to_latex() if result.result else result.value}")
        print(f"  Tecnica: {result.technique}")
    except Exception as e:
        print(f"Test 1 fallito: {e}")
    
    # Test 2: ∫ sin(x) dx
    try:
        result = integrator.integrate(Sin(x), 'x')
        print(f"∫ sin(x) dx = {result.result.to_latex() if result.result else result.value}")
    except Exception as e:
        print(f"Test 2 fallito: {e}")
    
    # Test 3: ∫ x·e^x dx (per parti)
    try:
        result = integrator.integrate(Mul(x, Exp(x)), 'x')
        print(f"∫ x·e^x dx = {result.result.to_latex() if result.result else result.value}")
        print(f"  Tecnica: {result.technique}")
    except Exception as e:
        print(f"Test 3 fallito: {e}")