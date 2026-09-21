"""
Risolutore di equazioni algebriche complete.

Tipologie supportate:
1. Polinomiali (grado 1-18) - già esistente
2. Razionali fratte
3. Irrazionali (radicali)
4. Valore assoluto
5. Esponenziali
6. Logaritmiche
7. Trigonometriche (periodiche)
8. Biquadratiche e sostituzioni
9. Equazioni con parametri

Strategia:
- Classificazione automatica dell'equazione
- Solver specifico per ogni tipo
- Fallback a SymPy per casi non riconosciuti
- Verifica delle soluzioni (per equazioni con dominio ristretto)
"""

import numpy as np
import cmath
import math
import re
from typing import List, Tuple, Dict, Any, Optional, Union
from fractions import Fraction


# =============================================================================
# IMPORT OPTIONAL DI SYMPY
# =============================================================================

def _try_import_sympy():
    try:
        import sympy as sp
        return sp
    except ImportError:
        return None


# =============================================================================
# UTILITÀ GENERALI
# =============================================================================

def _format_complex(z: complex, precision: int = 6) -> str:
    """Formatta un numero complesso in stringa leggibile."""
    re, im = z.real, z.imag
    if abs(im) < 1e-10:
        return f"{re:.{precision}g}"
    if abs(re) < 1e-10:
        return f"{im:.{precision}g}i"
    sign = "+" if im >= 0 else "-"
    return f"{re:.{precision}g} {sign} {abs(im):.{precision}g}i"


def _format_complex_latex(z: complex, precision: int = 6) -> str:
    """Formatta un numero complesso in LaTeX."""
    re, im = z.real, z.imag
    if abs(im) < 1e-10:
        return f"{re:.{precision}g}"
    if abs(re) < 1e-10:
        return f"{im:.{precision}g}i"
    sign = "+" if im >= 0 else "-"
    return f"{re:.{precision}g} {sign} {abs(im):.{precision}g}i"


def _round_if_close(z: complex, tol: float = 1e-9) -> complex:
    """Arrotonda a intero se molto vicino."""
    if abs(z.imag) < tol:
        re = z.real
        if abs(re - round(re)) < tol:
            return complex(round(re), 0)
        return complex(re, 0)
    return z


# =============================================================================
# SOLVER POLINOMIALE (esistente, mantenuto invariato)
# =============================================================================

class PolynomialSolver:
    """
    Risolve equazioni polinomiali di grado 1..18.
    (Codice originale mantenuto)
    """
    
    MAX_DEGREE = 18
    
    def __init__(self, coefficients: List[float]):
        coeffs = list(coefficients)
        while len(coeffs) > 1 and abs(coeffs[0]) < 1e-15:
            coeffs.pop(0)
        
        self.coefficients = [float(c) for c in coeffs]
        self.degree = len(self.coefficients) - 1
        
        if self.degree > self.MAX_DEGREE:
            raise ValueError(f"Grado massimo supportato: {self.MAX_DEGREE}")
        if self.degree < 1:
            raise ValueError("Il polinomio deve avere grado ≥ 1")
    
    def solve(self) -> Dict[str, Any]:
        degree = self.degree
        a_lead = self.coefficients[0]
        if abs(a_lead) < 1e-15:
            raise ValueError("Coefficiente direttore nullo")
        
        monic = [c / a_lead for c in self.coefficients]
        
        if degree == 1:
            roots, method, steps = self._solve_linear(monic)
        elif degree == 2:
            roots, method, steps = self._solve_quadratic(monic)
        elif degree == 3:
            roots, method, steps = self._solve_cubic(monic)
        elif degree == 4:
            roots, method, steps = self._solve_quartic(monic)
        else:
            roots, method, steps = self._solve_general(monic)
        
        roots = self._refine_roots(roots, monic)
        roots = self._deduplicate(roots)
        roots = self._sort_roots(roots)
        
        roots_str = [_format_complex(r) for r in roots]
        roots_latex = [_format_complex_latex(r) for r in roots]
        
        real_count = sum(1 for r in roots if abs(r.imag) < 1e-9)
        complex_count = len(roots) - real_count
        
        return {
            'success': True,
            'degree': degree,
            'method': method,
            'coefficients': self.coefficients,
            'roots': roots,
            'roots_str': roots_str,
            'roots_latex': roots_latex,
            'real_count': real_count,
            'complex_count': complex_count,
            'steps': steps
        }
    
    def _solve_linear(self, monic):
        a1, a0 = monic[0], monic[1]
        x = -a0 / a1
        steps = [
            f"Equazione lineare: ${a1:.6g} x + {a0:.6g} = 0$",
            f"$x = -\\frac{{{a0:.6g}}}{{{a1:.6g}}} = {x:.6g}$"
        ]
        return [complex(x, 0)], "Formula lineare", steps
    
    def _solve_quadratic(self, monic):
        b, c = monic[1], monic[2]
        disc = b * b - 4 * c
        
        steps = [
            f"Equazione quadratica: $x^2 + {b:.6g} x + {c:.6g} = 0$",
            f"Discriminante: $\\Delta = b^2 - 4c = {disc:.6g}$"
        ]
        
        if disc >= 0:
            sq = math.sqrt(disc)
            x1 = (-b + sq) / 2
            x2 = (-b - sq) / 2
            steps.append(f"$\\Delta \\geq 0$: due radici reali")
            steps.append(f"$x_{{1,2}} = \\frac{{-b \\pm \\sqrt{{\\Delta}}}}{{2}} = {x1:.6g}, {x2:.6g}$")
            return [complex(x1, 0), complex(x2, 0)], "Formula quadratica", steps
        else:
            sq = cmath.sqrt(complex(disc, 0))
            x1 = (-b + sq) / 2
            x2 = (-b - sq) / 2
            steps.append(f"$\\Delta < 0$: due radici complesse coniugate")
            steps.append(f"$x_{{1,2}} = {_format_complex_latex(x1)}, {_format_complex_latex(x2)}$")
            return [x1, x2], "Formula quadratica (complesse)", steps
    
    def _solve_cubic(self, monic):
        a, b, c = monic[1], monic[2], monic[3]
        steps = [
            f"Equazione cubica: $x^3 + {a:.6g} x^2 + {b:.6g} x + {c:.6g} = 0$",
            "Applico il metodo di Cardano"
        ]
        
        p = b - a * a / 3
        q = 2 * a ** 3 / 27 - a * b / 3 + c
        steps.append(f"Sostituzione $x = t - \\frac{{a}}{{3}}$: $t^3 + {p:.6g} t + {q:.6g} = 0$")
        
        disc = (q / 2) ** 2 + (p / 3) ** 3
        roots_t = np.roots([1, 0, p, q])
        roots = [complex(rt) - a / 3 for rt in roots_t]
        
        steps.append(f"Discriminante cubico: $\\Delta = {disc:.6g}$")
        for i, r in enumerate(roots, 1):
            steps.append(f"$x_{{{i}}} = {_format_complex_latex(r)}$")
        
        return roots, "Cardano", steps
    
    def _solve_quartic(self, monic):
        steps = [
            f"Equazione quartica: $x^4 + {monic[1]:.6g} x^3 + {monic[2]:.6g} x^2 + {monic[3]:.6g} x + {monic[4]:.6g} = 0$",
            "Applico il metodo di Ferrari (o risoluzione numerica robusta)"
        ]
        roots = np.roots(monic).tolist()
        roots = [complex(r) for r in roots]
        for i, r in enumerate(roots, 1):
            steps.append(f"$x_{{{i}}} = {_format_complex_latex(r)}$")
        return roots, "Ferrari (numerico)", steps
    
    def _solve_general(self, monic):
        degree = self.degree
        steps = [f"Equazione di grado {degree}: risoluzione numerica"]
        
        rational_roots = self._try_rational_roots(monic)
        if rational_roots:
            steps.append(f"Trovate radici razionali: {[_format_complex_latex(r) for r in rational_roots]}")
            remaining = self._factor_out_roots(monic, rational_roots)
            if remaining and len(remaining) > 1:
                roots_rem = np.roots(remaining).tolist()
                roots = rational_roots + [complex(r) for r in roots_rem]
                return roots, f"Ruffini + numerico (grado {degree})", steps
            return rational_roots, "Ruffini", steps
        
        steps.append("Uso il metodo degli autovalori (companion matrix)")
        try:
            roots = np.roots(monic).tolist()
            roots = [complex(r) for r in roots]
        except Exception as e:
            steps.append(f"Errore numpy.roots: {e}")
            roots = []
        
        if len(roots) < degree:
            steps.append("Fallback: metodo di Aberth-Ehrlich")
            roots = self._aberth_ehrlich(monic, degree)
        
        steps.append(f"Trovate {len(roots)} radici")
        for i, r in enumerate(roots[:6], 1):
            steps.append(f"$x_{{{i}}} = {_format_complex_latex(r)}$")
        if len(roots) > 6:
            steps.append(f"... e altre {len(roots) - 6} radici")
        
        return roots, f"Numerico (grado {degree})", steps
    
    def _try_rational_roots(self, monic):
        coeffs_int = []
        for c in monic:
            if abs(c - round(c)) > 1e-9:
                return []
            coeffs_int.append(int(round(c)))
        
        a0 = coeffs_int[-1]
        if a0 == 0:
            return [complex(0, 0)]
        
        candidates = set()
        for d in range(1, int(abs(a0)) + 1):
            if a0 % d == 0:
                candidates.add(Fraction(d, 1))
                candidates.add(Fraction(-d, 1))
        
        found = []
        for cand in candidates:
            x = float(cand)
            val = 0.0
            for c in coeffs_int:
                val = val * x + c
            if abs(val) < 1e-6:
                found.append(complex(x, 0))
        
        return found
    
    def _factor_out_roots(self, monic, roots):
        poly = list(monic)
        for r in roots:
            if abs(r.imag) > 1e-9:
                continue
            x = r.real
            new_poly = [poly[0]]
            for i in range(1, len(poly)):
                new_poly.append(poly[i] + new_poly[-1] * x)
            if abs(new_poly[-1]) < 1e-6:
                poly = new_poly[:-1]
        return poly
    
    def _aberth_ehrlich(self, monic, degree, max_iter=200):
        n = degree
        radius = 1.0 + max(abs(c) for c in monic[:-1]) if len(monic) > 1 else 1.0
        roots = [radius * cmath.exp(2j * math.pi * k / n) for k in range(n)]
        
        def poly_val(x):
            v = 0
            for c in monic:
                v = v * x + c
            return v
        
        def poly_der(x):
            v = 0
            for c in monic[:-1]:
                v = v * x + c
            return v
        
        for _ in range(max_iter):
            new_roots = []
            for i, xi in enumerate(roots):
                s = 0
                for j, xj in enumerate(roots):
                    if i != j and abs(xi - xj) > 1e-12:
                        s += 1 / (xi - xj)
                try:
                    ratio = poly_val(xi) / poly_der(xi) if abs(poly_der(xi)) > 1e-15 else 0
                except Exception:
                    ratio = 0
                denom = 1 - ratio * s if abs(1 - ratio * s) > 1e-15 else 1
                new_roots.append(xi - ratio / denom)
            if max(abs(new_roots[i] - roots[i]) for i in range(n)) < 1e-12:
                roots = new_roots
                break
            roots = new_roots
        
        return roots
    
    def _refine_roots(self, roots, monic, max_iter=20, tol=1e-12):
        refined = []
        for r in roots:
            x = r
            for _ in range(max_iter):
                p = 0
                for c in monic:
                    p = p * x + c
                dp = 0
                for c in monic[:-1]:
                    dp = dp * x + c
                if abs(dp) < 1e-15:
                    break
                dx = p / dp
                x = x - dx
                if abs(dx) < tol:
                    break
            refined.append(_round_if_close(x))
        return refined
    
    def _deduplicate(self, roots, tol=1e-6):
        unique = []
        for r in roots:
            found = False
            for u in unique:
                if abs(r - u) < tol:
                    found = True
                    break
            if not found:
                unique.append(r)
        return unique
    
    def _sort_roots(self, roots):
        real = sorted([r for r in roots if abs(r.imag) < 1e-9], key=lambda z: z.real)
        compl = sorted([r for r in roots if abs(r.imag) >= 1e-9], key=lambda z: (z.real, z.imag))
        return real + compl


# =============================================================================
# NUOVO: SOLVER GENERALE PER EQUAZIONI ALGEBRICHE
# =============================================================================

class EquationSolver:
    """
    Risolve equazioni algebriche di varia natura.
    
    Classifica automaticamente l'equazione e usa la strategia opportuna.
    Richiede SymPy per le tipologie non polinomiali.
    """
    
    def __init__(self, expr_str: str, var: str = 'x'):
        """
        expr_str: stringa dell'equazione (può contenere '=' oppure essere già
                  portata a forma f(x) = 0)
        var: variabile (default 'x')
        """
        self.sp = _try_import_sympy()
        if self.sp is None:
            raise ImportError("SymPy è richiesto per EquationSolver")
        
        self.var_name = var
        self.var = self.sp.Symbol(var, real=True)
        self.expr_str = expr_str.strip()
        
        # Parse: se contiene '=', porta tutto a sinistra
        if '=' in self.expr_str and '==' not in self.expr_str:
            parts = self.expr_str.split('=', 1)
            left = self.sp.sympify(parts[0].strip(), locals={var: self.var})
            right = self.sp.sympify(parts[1].strip(), locals={var: self.var})
            self.expr = self.sp.simplify(left - right)
        else:
            self.expr = self.sp.sympify(self.expr_str, locals={var: self.var})
    
    # -------------------------------------------------------------------------
    # CLASSIFICAZIONE
    # -------------------------------------------------------------------------
    
    def classify(self) -> str:
        """Classifica il tipo di equazione."""
        sp = self.sp
        expr = self.expr
        x = self.var
        
        # Polinomiale?
        try:
            sp.Poly(expr, x)
            return 'polynomial'
        except sp.PolynomialError:
            pass
        
        # Razionale?
        num, den = sp.fraction(sp.together(expr))
        if den != 1 and not den.is_constant():
            if den.has(x):
                return 'rational'
        
        # Irrazionale (radici)?
        if expr.has(sp.sqrt) or expr.has(sp.root) or expr.has(sp.cbrt):
            return 'radical'
        
        # Valore assoluto?
        if expr.has(sp.Abs):
            return 'absolute'
        
        # Esponenziale?
        if expr.has(sp.exp) or self._has_symbolic_exponent(expr):
            return 'exponential'
        
        # Logaritmica?
        if expr.has(sp.log) or expr.has(sp.ln):
            return 'logarithmic'
        
        # Trigonometrica?
        trig_funcs = [sp.sin, sp.cos, sp.tan, sp.cot, sp.sec, sp.csc]
        if any(expr.has(f) for f in trig_funcs):
            return 'trigonometric'
        
        # Iperbolica?
        hyp_funcs = [sp.sinh, sp.cosh, sp.tanh, sp.coth, sp.sech, sp.csch]
        if any(expr.has(f) for f in hyp_funcs):
            return 'hyperbolic'
        
        return 'unknown'
    
    def _has_symbolic_exponent(self, expr) -> bool:
        """Verifica se ci sono basi elevate a esponenti contenenti la variabile."""
        sp = self.sp
        x = self.var
        for power in expr.atoms(sp.Pow):
            base, exp = power.args
            if exp.has(x) and not base.has(x):
                return True
            if base.has(x) and exp.has(x):
                return True
        return False
    
    # -------------------------------------------------------------------------
    # SOLVE PRINCIPALE
    # -------------------------------------------------------------------------
    
    def solve(self) -> Dict[str, Any]:
        """Risolve l'equazione classificandola."""
        sp = self.sp
        x = self.var
        
        kind = self.classify()
        
        try:
            if kind == 'polynomial':
                return self._solve_polynomial()
            elif kind == 'rational':
                return self._solve_rational()
            elif kind == 'radical':
                return self._solve_radical()
            elif kind == 'absolute':
                return self._solve_absolute()
            elif kind == 'exponential':
                return self._solve_exponential()
            elif kind == 'logarithmic':
                return self._solve_logarithmic()
            elif kind == 'trigonometric':
                return self._solve_trigonometric()
            elif kind == 'hyperbolic':
                return self._solve_hyperbolic()
            else:
                return self._solve_generic()
        except Exception as e:
            import traceback
            traceback.print_exc()
            return {
                'success': False,
                'error': f'Errore nella risoluzione ({kind}): {e}',
                'kind': kind
            }
    
    # -------------------------------------------------------------------------
    # POLINOMIALE (usa PolynomialSolver esistente)
    # -------------------------------------------------------------------------
    
    def _solve_polynomial(self) -> Dict[str, Any]:
        sp = self.sp
        x = self.var
        
        poly = sp.Poly(self.expr, x)
        coeffs = [float(c) for c in poly.all_coeffs()]
        
        result = solve_polynomial(coeffs)
        result['kind'] = 'polynomial'
        result['expression'] = str(self.expr)
        result['expression_latex'] = sp.latex(self.expr)
        return result
    
    # -------------------------------------------------------------------------
    # RAZIONALE
    # -------------------------------------------------------------------------
    
    def _solve_rational(self) -> Dict[str, Any]:
        """
        f(x) = P(x)/Q(x) = 0  ⟺  P(x) = 0  ∧  Q(x) ≠ 0
        """
        sp = self.sp
        x = self.var
        
        num, den = sp.fraction(sp.together(self.expr))
        num = sp.simplify(num)
        den = sp.simplify(den)
        
        steps = [
            f"Equazione razionale: $\\frac{{{sp.latex(num)}}}{{{sp.latex(den)}}} = 0$",
            f"Condizione: $Q(x) \\neq 0$, cioè ${sp.latex(den)} \\neq 0$"
        ]
        
        # Risolvi numeratore = 0
        num_roots = self._get_real_solutions(num)
        den_roots = self._get_real_solutions(den)
        
        # Filtra: escludi radici che annullano anche il denominatore
        valid_roots = []
        excluded = []
        for r in num_roots:
            try:
                den_val = complex(den.subs(x, r).evalf())
                if abs(den_val) < 1e-9:
                    excluded.append(r)
                else:
                    valid_roots.append(r)
            except Exception:
                valid_roots.append(r)
        
        steps.append(f"Zeri del numeratore: {[sp.latex(r) for r in num_roots]}")
        if den_roots:
            steps.append(f"Zeri del denominatore (esclusi): {[sp.latex(r) for r in den_roots]}")
        if excluded:
            steps.append(f"Radici escluse (annullano il denominatore): {[sp.latex(r) for r in excluded]}")
        
        roots_str = [str(r) for r in valid_roots]
        roots_latex = [sp.latex(r) for r in valid_roots]
        
        return {
            'success': True,
            'kind': 'rational',
            'expression': str(self.expr),
            'expression_latex': sp.latex(self.expr),
            'degree': None,
            'method': 'Numeratore = 0 con esclusione poli',
            'roots': [complex(r.evalf()) if hasattr(r, 'evalf') else complex(r) for r in valid_roots],
            'roots_str': roots_str,
            'roots_latex': roots_latex,
            'real_count': len(valid_roots),
            'complex_count': 0,
            'steps': steps,
            'excluded': [str(r) for r in excluded]
        }
    
    # -------------------------------------------------------------------------
    # IRRAZIONALE (radicali)
    # -------------------------------------------------------------------------
    
    def _solve_radical(self) -> Dict[str, Any]:
        """
        Isola il radicale, eleva a potenza, verifica le soluzioni.
        """
        sp = self.sp
        x = self.var
        
        steps = [
            f"Equazione irrazionale: ${sp.latex(self.expr)} = 0$",
            "Isolo la radice ed elevo a potenza, poi verifico le soluzioni"
        ]
        
        # SymPy risolve direttamente
        try:
            sols = sp.solve(sp.Eq(self.expr, 0), x)
        except Exception as e:
            return {
                'success': False,
                'error': f'Impossibile risolvere: {e}',
                'kind': 'radical'
            }
        
        # Verifica le soluzioni (per eliminare radici estranee)
        valid_roots = []
        for s in sols:
            try:
                val = complex(self.expr.subs(x, s).evalf())
                if abs(val) < 1e-6:
                    valid_roots.append(s)
                else:
                    steps.append(f"$x = {sp.latex(s)}$ → scartata (radice estranea)")
            except Exception:
                valid_roots.append(s)
        
        steps.append(f"Soluzioni valide: {[sp.latex(r) for r in valid_roots]}")
        
        roots_str = [str(r) for r in valid_roots]
        roots_latex = [sp.latex(r) for r in valid_roots]
        
        return {
            'success': True,
            'kind': 'radical',
            'expression': str(self.expr),
            'expression_latex': sp.latex(self.expr),
            'degree': None,
            'method': 'Isolamento radicale + verifica',
            'roots': [complex(r.evalf()) if hasattr(r, 'evalf') else complex(r) for r in valid_roots],
            'roots_str': roots_str,
            'roots_latex': roots_latex,
            'real_count': len(valid_roots),
            'complex_count': 0,
            'steps': steps
        }
    
    # -------------------------------------------------------------------------
    # VALORE ASSOLUTO
    # -------------------------------------------------------------------------
    
    def _solve_absolute(self) -> Dict[str, Any]:
        """
        |f(x)| = g(x)  ⟺  f(x) = g(x) ∧ f(x) ≥ 0   ∨   f(x) = -g(x) ∧ f(x) ≤ 0
        """
        sp = self.sp
        x = self.var
        
        steps = [
            f"Equazione con valore assoluto: ${sp.latex(self.expr)} = 0$",
            "Considero i due casi $f(x) \\geq 0$ e $f(x) \\leq 0$"
        ]
        
        # SymPy gestisce direttamente
        try:
            sols = sp.solve(sp.Eq(self.expr, 0), x)
        except Exception as e:
            return {
                'success': False,
                'error': f'Impossibile risolvere: {e}',
                'kind': 'absolute'
            }
        
        # Verifica
        valid_roots = []
        for s in sols:
            try:
                val = complex(self.expr.subs(x, s).evalf())
                if abs(val) < 1e-6:
                    valid_roots.append(s)
            except Exception:
                valid_roots.append(s)
        
        steps.append(f"Soluzioni: {[sp.latex(r) for r in valid_roots]}")
        
        roots_str = [str(r) for r in valid_roots]
        roots_latex = [sp.latex(r) for r in valid_roots]
        
        return {
            'success': True,
            'kind': 'absolute',
            'expression': str(self.expr),
            'expression_latex': sp.latex(self.expr),
            'degree': None,
            'method': 'Split in sotto-casi + verifica',
            'roots': [complex(r.evalf()) if hasattr(r, 'evalf') else complex(r) for r in valid_roots],
            'roots_str': roots_str,
            'roots_latex': roots_latex,
            'real_count': len(valid_roots),
            'complex_count': 0,
            'steps': steps
        }
    
    # -------------------------------------------------------------------------
    # ESPONENZIALE
    # -------------------------------------------------------------------------
    
    def _solve_exponential(self) -> Dict[str, Any]:
        """
        Equazioni con esponenziali. Es: 2^x = 8, e^x = 5, e^(2x) - 3e^x + 2 = 0.
        """
        sp = self.sp
        x = self.var
        
        steps = [
            f"Equazione esponenziale: ${sp.latex(self.expr)} = 0$",
            "Uso logaritmi per isolare la variabile"
        ]
        
        try:
            sols = sp.solve(sp.Eq(self.expr, 0), x)
        except Exception as e:
            return {
                'success': False,
                'error': f'Impossibile risolvere: {e}',
                'kind': 'exponential'
            }
        
        valid_roots = []
        for s in sols:
            try:
                val = complex(self.expr.subs(x, s).evalf())
                if abs(val) < 1e-6:
                    valid_roots.append(s)
            except Exception:
                valid_roots.append(s)
        
        steps.append(f"Soluzioni: {[sp.latex(r) for r in valid_roots]}")
        
        roots_str = [str(r) for r in valid_roots]
        roots_latex = [sp.latex(r) for r in valid_roots]
        
        # Radici numeriche
        numeric_roots = []
        for r in valid_roots:
            try:
                numeric_roots.append(complex(r.evalf()))
            except Exception:
                pass
        
        return {
            'success': True,
            'kind': 'exponential',
            'expression': str(self.expr),
            'expression_latex': sp.latex(self.expr),
            'degree': None,
            'method': 'Logaritmo + algebra',
            'roots': numeric_roots,
            'roots_str': roots_str,
            'roots_latex': roots_latex,
            'real_count': len(valid_roots),
            'complex_count': 0,
            'steps': steps
        }
    
    # -------------------------------------------------------------------------
    # LOGARITMICA
    # -------------------------------------------------------------------------
    
    def _solve_logarithmic(self) -> Dict[str, Any]:
        """
        Equazioni logaritmiche. Es: log(x) = 2, log(x) + log(x-1) = 1.
        """
        sp = self.sp
        x = self.var
        
        steps = [
            f"Equazione logaritmica: ${sp.latex(self.expr)} = 0$",
            "Imposto le condizioni di esistenza (argomenti > 0) e risolvo"
        ]
        
        try:
            sols = sp.solve(sp.Eq(self.expr, 0), x)
        except Exception as e:
            return {
                'success': False,
                'error': f'Impossibile risolvere: {e}',
                'kind': 'logarithmic'
            }
        
        # Verifica dominio (argomenti dei log > 0)
        valid_roots = []
        for s in sols:
            try:
                val = complex(self.expr.subs(x, s).evalf())
                if abs(val) < 1e-6:
                    # Verifica argomenti log > 0
                    ok = True
                    for log_expr in self.expr.atoms(sp.log):
                        try:
                            arg_val = complex(log_expr.args[0].subs(x, s).evalf())
                            if arg_val.real <= 0 or abs(arg_val.imag) > 1e-9:
                                ok = False
                                break
                        except Exception:
                            pass
                    if ok:
                        valid_roots.append(s)
                    else:
                        steps.append(f"$x = {sp.latex(s)}$ → scartata (fuori dominio)")
            except Exception:
                valid_roots.append(s)
        
        steps.append(f"Soluzioni valide: {[sp.latex(r) for r in valid_roots]}")
        
        roots_str = [str(r) for r in valid_roots]
        roots_latex = [sp.latex(r) for r in valid_roots]
        
        numeric_roots = []
        for r in valid_roots:
            try:
                numeric_roots.append(complex(r.evalf()))
            except Exception:
                pass
        
        return {
            'success': True,
            'kind': 'logarithmic',
            'expression': str(self.expr),
            'expression_latex': sp.latex(self.expr),
            'degree': None,
            'method': 'Condizioni di esistenza + algebra',
            'roots': numeric_roots,
            'roots_str': roots_str,
            'roots_latex': roots_latex,
            'real_count': len(valid_roots),
            'complex_count': 0,
            'steps': steps
        }
    
    # -------------------------------------------------------------------------
    # TRIGONOMETRICA (periodica)
    # -------------------------------------------------------------------------
    
    def _solve_trigonometric(self) -> Dict[str, Any]:
        """
        Equazioni trigonometriche. Soluzioni periodiche: x = x0 + kT.
        """
        sp = self.sp
        x = self.var
        
        steps = [
            f"Equazione trigonometrica: ${sp.latex(self.expr)} = 0$",
            "Le soluzioni sono periodiche: $x = x_0 + kT$, $k \\in \\mathbb{{Z}}$"
        ]
        
        try:
            sols = sp.solve(sp.Eq(self.expr, 0), x)
        except Exception as e:
            return {
                'success': False,
                'error': f'Impossibile risolvere: {e}',
                'kind': 'trigonometric'
            }
        
        # Le soluzioni di SymPy sono spesso già in forma periodica
        # es. asin(1/2) oppure ImageSet
        
        roots_str = []
        roots_latex = []
        periodic_solutions = []
        
        for s in sols:
            try:
                s_str = str(s)
                s_latex = sp.latex(s)
                roots_str.append(s_str)
                roots_latex.append(s_latex)
                
                # Prova a estrarre la forma periodica
                if isinstance(s, sp.ImageSet):
                    periodic_solutions.append({
                        'base': str(s.lamda(0)),
                        'period': str(s.lamda(1) - s.lamda(0)),
                        'latex': s_latex
                    })
                else:
                    # Soluzione singola su un periodo base
                    periodic_solutions.append({
                        'base': s_str,
                        'period': None,
                        'latex': s_latex
                    })
            except Exception:
                continue
        
        steps.append(f"Soluzioni: {roots_latex}")
        
        numeric_roots = []
        for r in sols:
            try:
                numeric_roots.append(complex(r.evalf()))
            except Exception:
                pass
        
        return {
            'success': True,
            'kind': 'trigonometric',
            'expression': str(self.expr),
            'expression_latex': sp.latex(self.expr),
            'degree': None,
            'method': 'Soluzioni periodiche (ImageSet)',
            'roots': numeric_roots,
            'roots_str': roots_str,
            'roots_latex': roots_latex,
            'real_count': len(sols),
            'complex_count': 0,
            'steps': steps,
            'periodic': True,
            'periodic_solutions': periodic_solutions
        }
    
    # -------------------------------------------------------------------------
    # IPERBOLICA
    # -------------------------------------------------------------------------
    
    def _solve_hyperbolic(self) -> Dict[str, Any]:
        """
        Equazioni iperboliche. Es: sinh(x) = 1, cosh(x) = 2.
        Spesso riconducibili a esponenziali.
        """
        sp = self.sp
        x = self.var
        
        steps = [
            f"Equazione iperbolica: ${sp.latex(self.expr)} = 0$",
            "Riconduco a esponenziali o uso SymPy"
        ]
        
        try:
            sols = sp.solve(sp.Eq(self.expr, 0), x)
        except Exception as e:
            return {
                'success': False,
                'error': f'Impossibile risolvere: {e}',
                'kind': 'hyperbolic'
            }
        
        roots_str = [str(s) for s in sols]
        roots_latex = [sp.latex(s) for s in sols]
        
        steps.append(f"Soluzioni: {roots_latex}")
        
        numeric_roots = []
        for r in sols:
            try:
                numeric_roots.append(complex(r.evalf()))
            except Exception:
                pass
        
        return {
            'success': True,
            'kind': 'hyperbolic',
            'expression': str(self.expr),
            'expression_latex': sp.latex(self.expr),
            'degree': None,
            'method': 'Riconduzione a esponenziali',
            'roots': numeric_roots,
            'roots_str': roots_str,
            'roots_latex': roots_latex,
            'real_count': len(sols),
            'complex_count': 0,
            'steps': steps
        }
    
    # -------------------------------------------------------------------------
    # GENERICO (fallback con SymPy)
    # -------------------------------------------------------------------------
    
    def _solve_generic(self) -> Dict[str, Any]:
        sp = self.sp
        x = self.var
        
        steps = [
            f"Equazione generica: ${sp.latex(self.expr)} = 0$",
            "Uso il risolutore simbolico di SymPy"
        ]
        
        try:
            sols = sp.solve(sp.Eq(self.expr, 0), x)
        except Exception as e:
            return {
                'success': False,
                'error': f'Impossibile risolvere: {e}',
                'kind': 'generic'
            }
        
        roots_str = [str(s) for s in sols]
        roots_latex = [sp.latex(s) for s in sols]
        
        numeric_roots = []
        for r in sols:
            try:
                numeric_roots.append(complex(r.evalf()))
            except Exception:
                pass
        
        steps.append(f"Soluzioni: {roots_latex}")
        
        return {
            'success': True,
            'kind': 'generic',
            'expression': str(self.expr),
            'expression_latex': sp.latex(self.expr),
            'degree': None,
            'method': 'SymPy solve',
            'roots': numeric_roots,
            'roots_str': roots_str,
            'roots_latex': roots_latex,
            'real_count': len(sols),
            'complex_count': 0,
            'steps': steps
        }
    
    # -------------------------------------------------------------------------
    # UTILITÀ
    # -------------------------------------------------------------------------
    
    def _get_real_solutions(self, expr) -> List[Any]:
        """Restituisce le soluzioni reali di expr = 0."""
        sp = self.sp
        x = self.var
        
        try:
            sols = sp.solve(sp.Eq(expr, 0), x)
        except Exception:
            return []
        
        real_sols = []
        for s in sols:
            try:
                if s.is_real:
                    real_sols.append(s)
                elif s.is_real is None:
                    sv = complex(s.evalf())
                    if abs(sv.imag) < 1e-9:
                        real_sols.append(sp.nsimplify(sv.real))
            except Exception:
                pass
        return real_sols


# =============================================================================
# API DI COMODO (unificata)
# =============================================================================

def solve_polynomial(coefficients: List[float]) -> Dict[str, Any]:
    """Risolve un'equazione polinomiale data la lista di coefficienti."""
    solver = PolynomialSolver(coefficients)
    return solver.solve()


def parse_polynomial_string(s: str) -> List[float]:
    """
    Parsa una stringa tipo "x^3 - 2x^2 + 5x - 1" e restituisce i coefficienti.
    """
    s = s.replace(' ', '').replace('-', '+-')
    if s.startswith('+'):
        s = s[1:]
    
    terms = s.split('+')
    max_deg = 0
    parsed = []
    for t in terms:
        if not t:
            continue
        if 'x^' in t:
            deg = int(t.split('x^')[1].split('*')[0])
            coef_str = t.split('x^')[0]
            coef = float(coef_str) if coef_str and coef_str not in ['+', '-'] else (1 if not coef_str.startswith('-') else -1)
            if coef_str == '-': coef = -1
            if coef_str == '+': coef = 1
        elif 'x' in t:
            deg = 1
            coef_str = t.split('x')[0]
            if coef_str == '' or coef_str == '+': coef = 1
            elif coef_str == '-': coef = -1
            else: coef = float(coef_str)
        else:
            deg = 0
            coef = float(t)
        parsed.append((deg, coef))
        max_deg = max(max_deg, deg)
    
    coeffs = [0.0] * (max_deg + 1)
    for deg, coef in parsed:
        coeffs[max_deg - deg] = coef
    
    return coeffs


def solve_equation(expr_str: str, var: str = 'x') -> Dict[str, Any]:
    """
    API unificata: risolve qualsiasi tipo di equazione algebrica.
    
    Esempi:
        solve_equation("x^2 - 3x + 2 = 0")
        solve_equation("(x^2 - 1)/(x - 2) = 0")
        solve_equation("sqrt(x + 1) = x - 1")
        solve_equation("abs(x - 2) = 3")
        solve_equation("2^x = 8")
        solve_equation("log(x) = 2")
        solve_equation("sin(x) = 1/2")
    """
    try:
        solver = EquationSolver(expr_str, var)
        return solver.solve()
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {
            'success': False,
            'error': f'Errore: {e}'
        }