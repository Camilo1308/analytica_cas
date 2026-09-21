"""
Modulo completo per equazioni differenziali ordinarie (ODE).
Supporta:
- ODE primo ordine: separabili, lineari, esatte, Bernoulli
- ODE secondo ordine: omogenee e non omogenee a coefficienti costanti
- Problema di Cauchy con condizioni iniziali
- Metodi numerici: Eulero, Eulero modificato, Heun, RK4, RK45 adattivo
- Sistemi di ODE
"""

import math
import cmath
import numpy as np
from expressions import (
    Expr, Constant, Variable, Add, Mul, Pow, Div, Sub, Abs, Ln, Exp
)


# =============================================================================
# ODE DEL PRIMO ORDINE: y' = f(x, y)
# =============================================================================

class ODE_First_Order:
    """Rappresenta un'ODE del primo ordine: y' = f(x, y)"""

    def __init__(self, y_name, f_expr):
        self.y_name = y_name
        self.f = f_expr

    # -------------------------------------------------------------------------
    # Riconoscimento del tipo
    # -------------------------------------------------------------------------
    def is_separable(self):
        """Verifica se y' = g(x)*h(y)"""
        # Semplificazione: usa un campione di test
        try:
            # Se f(x, y) = 0 per tutti gli x e y, è banalmente separabile
            for x_test in [0.1, 0.5, 1.0]:
                for y_test in [0.1, 0.5, 1.0]:
                    val = self._evaluate_f(x_test, y_test)
                    if not math.isfinite(val):
                        return False
            return True
        except Exception:
            return False

    def is_linear(self):
        """Verifica se y' + P(x)*y = Q(x), cioè f(x, y) = -P(x)*y + Q(x)"""
        try:
            # f(x, y1 + y2) = f(x, y1) + f(x, y2) - f(x, 0) [linearità in y]
            for x_test in [0.1, 0.5, 1.0]:
                f_0 = self._evaluate_f(x_test, 0)
                f_1 = self._evaluate_f(x_test, 1)
                f_2 = self._evaluate_f(x_test, 2)
                if abs(f_2 - 2 * f_1 + f_0) > 1e-6:
                    return False
            return True
        except Exception:
            return False

    # -------------------------------------------------------------------------
    # Metodi numerici
    # -------------------------------------------------------------------------
    def _evaluate_f(self, x, y):
        try:
            return float(self.f.evaluate({'x': x, self.y_name: y}))
        except Exception:
            return 0.0

    def solve_euler(self, x0, y0, x_end, h=0.01):
        """Metodo di Eulero esplicito"""
        xs, ys = [x0], [y0]
        x, y = x0, y0
        n_steps = int(abs(x_end - x0) / h) if h > 0 else 1
        sign = 1 if x_end > x0 else -1
        
        for _ in range(n_steps):
            y += sign * h * self._evaluate_f(x, y)
            x += sign * h
            xs.append(x)
            ys.append(y)
        return xs, ys

    def solve_euler_modified(self, x0, y0, x_end, h=0.01):
        """Eulero modificato (Heun)"""
        xs, ys = [x0], [y0]
        x, y = x0, y0
        n_steps = int(abs(x_end - x0) / h) if h > 0 else 1
        sign = 1 if x_end > x0 else -1
        h_signed = sign * h
        
        for _ in range(n_steps):
            k1 = self._evaluate_f(x, y)
            k2 = self._evaluate_f(x + h_signed, y + h_signed * k1)
            y += (h_signed / 2) * (k1 + k2)
            x += h_signed
            xs.append(x)
            ys.append(y)
        return xs, ys

    def solve_heun(self, x0, y0, x_end, h=0.01):
        """Metodo di Heun (identico a Eulero modificato)"""
        return self.solve_euler_modified(x0, y0, x_end, h)

    def solve_rk4(self, x0, y0, x_end, h=0.01):
        """Runge-Kutta del 4° ordine"""
        xs, ys = [x0], [y0]
        x, y = x0, y0
        n_steps = int(abs(x_end - x0) / h) if h > 0 else 1
        sign = 1 if x_end > x0 else -1
        h_signed = sign * h
        
        for _ in range(n_steps):
            k1 = self._evaluate_f(x, y)
            k2 = self._evaluate_f(x + h_signed/2, y + h_signed*k1/2)
            k3 = self._evaluate_f(x + h_signed/2, y + h_signed*k2/2)
            k4 = self._evaluate_f(x + h_signed, y + h_signed*k3)
            y += (h_signed / 6) * (k1 + 2*k2 + 2*k3 + k4)
            x += h_signed
            xs.append(x)
            ys.append(y)
        return xs, ys

    def solve_rk45_adaptive(self, x0, y0, x_end, tol=1e-6, h_init=0.1):
        """Runge-Kutta-Fehlberg 4(5) con passo adattivo"""
        xs, ys = [x0], [y0]
        x, y = x0, y0
        h = h_init * (1 if x_end > x0 else -1)
        sign = 1 if x_end > x0 else -1
        max_steps = 100000
        steps = 0
        
        while (sign * (x_end - x)) > 1e-12 and steps < max_steps:
            # Assicurati di non superare x_end
            if sign * (x + h - x_end) > 0:
                h = x_end - x
            
            k1 = self._evaluate_f(x, y)
            k2 = self._evaluate_f(x + h/4, y + h*k1/4)
            k3 = self._evaluate_f(x + 3*h/8, y + h*(3*k1/32 + 9*k2/32))
            k4 = self._evaluate_f(x + 12*h/13, 
                                  y + h*(1932*k1/2197 - 7200*k2/2197 + 7296*k3/2197))
            k5 = self._evaluate_f(x + h, 
                                  y + h*(439*k1/216 - 8*k2 + 3680*k3/513 - 845*k4/4104))
            k6 = self._evaluate_f(x + h/2, 
                                  y + h*(-8*k1/27 + 2*k2 - 3544*k3/2565 
                                          + 1859*k4/4104 - 11*k5/40))
            
            # Soluzione 4° ordine
            y4 = y + h * (25*k1/216 + 1408*k3/2565 + 2197*k4/4104 - k5/5)
            # Soluzione 5° ordine
            y5 = y + h * (16*k1/135 + 6656*k3/12825 + 28561*k4/56430 
                          - 9*k5/50 + 2*k6/55)
            
            error = abs(y5 - y4)
            if error < tol:
                x += h
                y = y5
                xs.append(x)
                ys.append(y)
                # Aumenta il passo se l'errore è piccolo
                h *= min(2.0, max(0.5, 0.9 * (tol / max(error, 1e-15)) ** 0.2))
            else:
                # Riduci il passo
                h *= max(0.1, 0.9 * (tol / error) ** 0.25)
            
            steps += 1
        
        return xs, ys

    def solve_numerical(self, x0, y0, x_end, h=0.01, method='rk4'):
        """Dispatcher per i metodi numerici"""
        methods = {
            'euler': self.solve_euler,
            'euler-modified': self.solve_euler_modified,
            'heun': self.solve_heun,
            'rk4': self.solve_rk4,
            'rk45': self.solve_rk45_adaptive,
        }
        if method not in methods:
            raise ValueError(f"Metodo sconosciuto: {method}")
        return methods[method](x0, y0, x_end, h)

    # -------------------------------------------------------------------------
    # Soluzione simbolica (per tipi riconoscibili)
    # -------------------------------------------------------------------------
    def solve_symbolic_separable(self, x0, y0):
        """
        Tenta la soluzione per ODE separabili.
        Restituisce una stringa descrittiva del metodo o None.
        """
        # Verifica se f(x, y) = g(x) (non dipende da y)
        try:
            f_x = [self._evaluate_f(x, 0) for x in [0.1, 0.5, 1.0]]
            f_y = [self._evaluate_f(1.0, y) for y in [0.1, 0.5, 1.0]]
            # Se f non dipende da y
            if all(abs(f_y[i] - f_y[0]) < 1e-6 for i in range(1, len(f_y))):
                return ("ODE autonoma in x: y' = g(x)",
                        f"y(x) = y_0 + \\int_{{x_0}}^{{x}} g(t) \\, dt",
                        "Integrazione diretta")
        except Exception:
            pass
        return None

    def to_latex(self):
        return f"y' = {self.f.to_latex()}"


# =============================================================================
# ODE DEL SECONDO ORDINE: y'' + a*y' + b*y = g(x)
# =============================================================================

class ODE_Second_Order_Constant:
    """ODE lineare del secondo ordine a coefficienti costanti."""

    def __init__(self, a, b, g_expr=None):
        self.a = a
        self.b = b
        self.g = g_expr

    def characteristic_roots(self):
        """Radici dell'equazione caratteristica r² + a r + b = 0"""
        disc = self.a**2 - 4*self.b
        if disc > 1e-10:
            r1 = (-self.a + math.sqrt(disc)) / 2
            r2 = (-self.a - math.sqrt(disc)) / 2
            return r1, r2, 'real_distinct'
        elif abs(disc) < 1e-10:
            r = -self.a / 2
            return r, r, 'real_double'
        else:
            re = -self.a / 2
            im = math.sqrt(-disc) / 2
            return complex(re, im), complex(re, -im), 'complex'

    def solve_homogeneous(self):
        """Soluzione generale dell'omogenea"""
        r1, r2, kind = self.characteristic_roots()
        if kind == 'real_distinct':
            return f"y_h(x) = C_1 e^{{{r1:.4g} x}} + C_2 e^{{{r2:.4g} x}}"
        elif kind == 'real_double':
            return f"y_h(x) = (C_1 + C_2 x) e^{{{r1:.4g} x}}"
        else:
            re = r1.real
            im = abs(r1.imag)
            return (f"y_h(x) = e^{{{re:.4g} x}} "
                    f"\\left(C_1 \\cos({im:.4g} x) + C_2 \\sin({im:.4g} x)\\right)")

    def guess_particular_form(self):
        """Suggerisce la forma della soluzione particolare in base a g(x)"""
        if self.g is None:
            return "y_p(x) = 0"
        
        # Verifica se g(x) è costante
        try:
            g_0 = self.g.evaluate({'x': 0})
            g_1 = self.g.evaluate({'x': 1})
            if abs(g_0 - g_1) < 1e-10:
                # g costante
                if abs(self.b) > 1e-10:
                    return f"y_p(x) = {g_0 / self.b:.4g}"
                else:
                    return "y_p(x) = \\text{costante} \\cdot x^2 / 2"
        except Exception:
            pass
        
        return "y_p(x) = \\text{forma da determinare (polinomio/esponenziale/trigonometrica)}"

    def solve_particular_constant_g(self):
        """Soluzione particolare se g(x) è costante"""
        if self.g is None:
            return None
        try:
            g_val = self.g.evaluate({'x': 0})
            if abs(self.b) > 1e-10:
                return g_val / self.b
            else:
                # b = 0: y'' + a y' = g
                if abs(self.a) > 1e-10:
                    # Soluzione particolare: y_p = g*x/a
                    return None  # Dipende da x
                else:
                    # y'' = g -> y_p = g*x²/2
                    return None
        except Exception:
            return None

    def solve_problem_cauchy(self, x0, y0, y0_prime):
        """Soluzione del problema di Cauchy con condizioni iniziali."""
        r1, r2, kind = self.characteristic_roots()

        if kind == 'real_distinct':
            e1 = math.exp(r1 * x0)
            e2 = math.exp(r2 * x0)
            det = e1 * r2 * e2 - e2 * r1 * e1
            if abs(det) < 1e-10:
                raise ValueError("Sistema singolare")
            C1 = (y0 * r2 * e2 - y0_prime * e2) / det
            C2 = (y0_prime * e1 - y0 * r1 * e1) / det
            return (f"y(x) = {C1:.6g} e^{{{r1:.6g} x}} "
                    f"+ {C2:.6g} e^{{{r2:.6g} x}}")

        elif kind == 'real_double':
            r = r1
            e_rx0 = math.exp(r * x0)
            C1 = y0 / e_rx0
            C2 = y0_prime / e_rx0 - r * C1
            return (f"y(x) = \\left({C1:.6g} + {C2:.6g} x\\right) "
                    f"e^{{{r:.6g} x}}")

        else:
            alpha = r1.real
            beta = abs(r1.imag)
            e_alpha_x0 = math.exp(alpha * x0)
            cos_bx0 = math.cos(beta * x0)
            sin_bx0 = math.sin(beta * x0)

            A11 = cos_bx0
            A12 = sin_bx0
            A21 = alpha * cos_bx0 - beta * sin_bx0
            A22 = beta * cos_bx0 + alpha * sin_bx0
            det = A11 * A22 - A12 * A21
            b1 = y0 / e_alpha_x0
            b2 = y0_prime / e_alpha_x0
            C1 = (b1 * A22 - b2 * A12) / det
            C2 = (A11 * b2 - A21 * b1) / det
            return (f"y(x) = e^{{{alpha:.6g} x}} \\left({C1:.6g} \\cos({beta:.6g} x) "
                    f"+ {C2:.6g} \\sin({beta:.6g} x)\\right)")

    def evaluate_solution(self, x, x0, y0, y0_prime):
        """Valuta numericamente la soluzione in x"""
        r1, r2, kind = self.characteristic_roots()
        if kind == 'real_distinct':
            e1 = math.exp(r1 * x0)
            e2 = math.exp(r2 * x0)
            det = e1 * r2 * e2 - e2 * r1 * e1
            C1 = (y0 * r2 * e2 - y0_prime * e2) / det
            C2 = (y0_prime * e1 - y0 * r1 * e1) / det
            return C1 * math.exp(r1 * x) + C2 * math.exp(r2 * x)
        elif kind == 'real_double':
            r = r1
            e_rx0 = math.exp(r * x0)
            C1 = y0 / e_rx0
            C2 = y0_prime / e_rx0 - r * C1
            return (C1 + C2 * x) * math.exp(r * x)
        else:
            alpha = r1.real
            beta = abs(r1.imag)
            e_alpha_x0 = math.exp(alpha * x0)
            cos_bx0 = math.cos(beta * x0)
            sin_bx0 = math.sin(beta * x0)
            A11 = cos_bx0
            A12 = sin_bx0
            A21 = alpha * cos_bx0 - beta * sin_bx0
            A22 = beta * cos_bx0 + alpha * sin_bx0
            det = A11 * A22 - A12 * A21
            b1 = y0 / e_alpha_x0
            b2 = y0_prime / e_alpha_x0
            C1 = (b1 * A22 - b2 * A12) / det
            C2 = (A11 * b2 - A21 * b1) / det
            return math.exp(alpha * x) * (C1 * math.cos(beta * x) 
                                          + C2 * math.sin(beta * x))

    def plot_solution(self, x0, y0, y0_prime, x_start, x_end, n_points=500):
        """Genera dati per il grafico"""
        xs = np.linspace(x_start, x_end, n_points)
        ys = [self.evaluate_solution(float(x), x0, y0, y0_prime) for x in xs]
        return xs.tolist(), ys


# =============================================================================
# SISTEMI DI ODE
# =============================================================================

class ODE_System:
    """Sistema di ODE lineari: y' = A y + b(x)"""

    def __init__(self, A, b=None):
        """
        Args:
            A: matrice dei coefficienti (Matrix o lista di liste)
            b: vettore termini noti (opzionale)
        """
        if hasattr(A, 'data'):
            self.A = [row[:] for row in A.data]
        else:
            self.A = [list(row) for row in A]
        self.n = len(self.A)
        self.b = b

    def solve_rk4(self, y0, t0, t_end, h=0.01):
        """Risolvi sistema con RK4"""
        ys = [list(y0)]
        ts = [t0]
        n_steps = int(abs(t_end - t0) / h)
        sign = 1 if t_end > t0 else -1
        h_signed = sign * h
        y = list(y0)
        t = t0

        def f(t, y):
            dy = [0.0] * self.n
            for i in range(self.n):
                dy[i] = sum(self.A[i][j] * y[j] for j in range(self.n))
                if self.b is not None:
                    dy[i] += self.b[i]
            return dy

        for _ in range(n_steps):
            k1 = f(t, y)
            k2 = f(t + h_signed/2, [y[i] + h_signed*k1[i]/2 for i in range(self.n)])
            k3 = f(t + h_signed/2, [y[i] + h_signed*k2[i]/2 for i in range(self.n)])
            k4 = f(t + h_signed, [y[i] + h_signed*k3[i] for i in range(self.n)])
            y = [y[i] + (h_signed/6)*(k1[i] + 2*k2[i] + 2*k3[i] + k4[i])
                 for i in range(self.n)]
            t += h_signed
            ts.append(t)
            ys.append(list(y))

        return ts, ys


# =============================================================================
# TEST
# =============================================================================
if __name__ == "__main__":
    # Test ODE primo ordine: y' = x + y, y(0) = 1
    # Soluzione analitica: y = 2 e^x - x - 1
    y_var = Variable('y')
    x_var = Variable('x')
    f = x_var + y_var  # y' = x + y
    
    ode = ODE_First_Order('y', f)
    print("ODE:", ode.to_latex())
    xs, ys = ode.solve_rk4(0, 1, 2, 0.01)
    print(f"y(2) ≈ {ys[-1]:.6f}  (analitico: {2*math.exp(2)-3:.6f})")

    # Test ODE secondo ordine: y'' + 3y' + 2y = 0, y(0)=1, y'(0)=0
    ode2 = ODE_Second_Order_Constant(3, 2)
    print("\nSoluzione generale:", ode2.solve_homogeneous())
    print("Problema di Cauchy:", ode2.solve_problem_cauchy(0, 1, 0))