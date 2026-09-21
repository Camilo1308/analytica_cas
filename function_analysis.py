"""
Analisi completa di funzione reale f(x).

Calcola:
- Dominio
- Simmetrie (pari/dispari)
- Intersezioni con gli assi
- Segno della funzione
- Limiti agli estremi e asintoti
- Derivata prima: monotonia e punti critici
- Derivata seconda: concavità e flessi
- Grafico complessivo
"""

import numpy as np
import traceback
from typing import Dict, Any, List, Optional, Tuple


def _try_import_sympy():
    try:
        import sympy as sp
        return sp
    except ImportError:
        return None


def _fmt(v, precision=6):
    """Formatta un numero/espressione."""
    try:
        if isinstance(v, (int, float)):
            if abs(v - round(v)) < 1e-9:
                return str(int(round(v)))
            return f"{v:.{precision}g}"
        return str(v)
    except:
        return str(v)


def _to_latex(v, sp):
    """Converte in LaTeX se possibile."""
    try:
        return sp.latex(v)
    except:
        return str(v)


def analyze_function(expr_str: str, var: str = 'x') -> Dict[str, Any]:
    """
    Analisi completa di f(x) = expr_str.
    """
    sp = _try_import_sympy()
    if sp is None:
        return {'success': False, 'error': 'sympy non installato'}
    
    try:
        x = sp.Symbol(var, real=True)
        
        # Parse
        f = sp.sympify(expr_str, locals={var: x})
        
        result = {
            'success': True,
            'expression': sp.latex(f),
            'sections': [],
            'plot_traces': []
        }
        
        # =====================================================================
        # 1. DOMINIO
        # =====================================================================
        try:
            # Trova punti di discontinuità / non definizione
            domain_info = _find_domain(f, x, sp)
            result['domain'] = domain_info
            result['sections'].append({
                'title': '1. Dominio',
                'content': domain_info['latex']
            })
        except Exception as e:
            result['domain'] = {'latex': '\\text{Non calcolabile}', 'intervals': []}
            result['sections'].append({
                'title': '1. Dominio',
                'content': f'\\text{{Errore: {e}}}'
            })
        
        # =====================================================================
        # 2. SIMMETRIE
        # =====================================================================
        try:
            symmetry = _check_symmetry(f, x, sp)
            result['symmetry'] = symmetry
            result['sections'].append({
                'title': '2. Simmetrie',
                'content': symmetry['latex']
            })
        except Exception as e:
            result['symmetry'] = {'latex': '\\text{Non calcolabile}', 'type': 'none'}
            result['sections'].append({
                'title': '2. Simmetrie',
                'content': f'\\text{{Errore: {e}}}'
            })
        
        # =====================================================================
        # 3. INTERSEZIONI CON GLI ASSI
        # =====================================================================
        try:
            intersections = _find_intersections(f, x, sp)
            result['intersections'] = intersections
            content = ""
            if intersections['y_axis']:
                content += f"\\text{{Asse y: }} (0, {_to_latex(intersections['y_axis'], sp)})"
            else:
                content += "\\text{Asse y: nessuna intersezione}"
            content += " \\\\[0.3em] "
            if intersections['x_axis']:
                x_ints = ", ".join([_to_latex(v, sp) for v in intersections['x_axis']])
                content += f"\\text{{Asse x: }} {x_ints}"
            else:
                content += "\\text{Asse x: nessuna intersezione reale}"
            result['sections'].append({
                'title': '3. Intersezioni con gli assi',
                'content': content
            })
        except Exception as e:
            result['sections'].append({
                'title': '3. Intersezioni con gli assi',
                'content': f'\\text{{Errore: {e}}}'
            })
        
        # =====================================================================
        # 4. SEGNO DELLA FUNZIONE
        # =====================================================================
        try:
            sign_info = _find_sign(f, x, sp)
            result['sign'] = sign_info
            result['sections'].append({
                'title': '4. Segno della funzione',
                'content': sign_info['latex']
            })
        except Exception as e:
            result['sections'].append({
                'title': '4. Segno della funzione',
                'content': f'\\text{{Errore: {e}}}'
            })
        
        # =====================================================================
        # 5. LIMITI E ASINTOTI
        # =====================================================================
        try:
            limits = _find_limits(f, x, sp)
            result['limits'] = limits
            result['sections'].append({
                'title': '5. Limiti e asintoti',
                'content': limits['latex']
            })
        except Exception as e:
            result['sections'].append({
                'title': '5. Limiti e asintoti',
                'content': f'\\text{{Errore: {e}}}'
            })
        
        # =====================================================================
        # 6. DERIVATA PRIMA
        # =====================================================================
        try:
            f1 = sp.diff(f, x)
            f1_simplified = sp.simplify(f1)
            result['first_derivative'] = sp.latex(f1_simplified)
            
            # Punti critici f'(x) = 0
            critical_points = _solve_real(sp, sp.Eq(f1, 0), x)
            
            # Studio del segno di f'
            monotonicity = _find_monotonicity(f1, x, sp, critical_points)
            
            content = f"f'({var}) = {sp.latex(f1_simplified)}"
            content += " \\\\[0.3em] "
            content += monotonicity['latex']
            
            result['sections'].append({
                'title': '6. Derivata prima - Monotonia',
                'content': content
            })
            result['critical_points'] = critical_points
            result['monotonicity'] = monotonicity
        except Exception as e:
            result['sections'].append({
                'title': '6. Derivata prima - Monotonia',
                'content': f'\\text{{Errore: {e}}}'
            })
        
        # =====================================================================
        # 7. DERIVATA SECONDA
        # =====================================================================
        try:
            f2 = sp.diff(f, x, 2)
            f2_simplified = sp.simplify(f2)
            result['second_derivative'] = sp.latex(f2_simplified)
            
            # Punti di flesso f''(x) = 0
            inflection_points = _solve_real(sp, sp.Eq(f2, 0), x)
            
            concavity = _find_concavity(f2, x, sp, inflection_points)
            
            content = f"f''({var}) = {sp.latex(f2_simplified)}"
            content += " \\\\[0.3em] "
            content += concavity['latex']
            
            result['sections'].append({
                'title': '7. Derivata seconda - Concavità e flessi',
                'content': content
            })
            result['inflection_points'] = inflection_points
            result['concavity'] = concavity
        except Exception as e:
            result['sections'].append({
                'title': '7. Derivata seconda - Concavità e flessi',
                'content': f'\\text{{Errore: {e}}}'
            })
        
        return result
    
    except Exception as e:
        traceback.print_exc()
        return {'success': False, 'error': f'Errore analisi: {e}'}


# =============================================================================
# HELPER: DOMINIO
# =============================================================================

def _find_domain(f, x, sp) -> Dict[str, Any]:
    """Trova il dominio di f(x)."""
    try:
        # Prova con continuous_domain
        domain = sp.calculus.util.continuous_domain(f, x, sp.S.Reals)
        latex = sp.latex(domain)
        # Converte in stringa leggibile
        readable = _domain_to_readable(domain, sp)
        return {
            'set': str(domain),
            'latex': f"D = {latex} \\;\\; ({readable})",
            'readable': readable
        }
    except:
        # Fallback: cerca punti problematici
        pass
    
    try:
        # Trova singolarità
        denom = sp.denom(f)
        if denom != 1:
            zeros = sp.solve(denom, x)
            if zeros:
                zeros_str = ", ".join([_to_latex(z, sp) for z in zeros])
                return {
                    'set': f'R \\ {{{zeros_str}}}',
                    'latex': f"D = \\mathbb{{R}} \\setminus \\left\\{{ {zeros_str} \\right\\}}",
                    'readable': f'Tutti i reali tranne {zeros_str}'
                }
    except:
        pass
    
    return {
        'set': 'R',
        'latex': "D = \\mathbb{R}",
        'readable': 'Tutti i numeri reali'
    }


def _domain_to_readable(domain, sp) -> str:
    """Converte un insieme sympy in stringa leggibile."""
    try:
        domain_str = str(domain)
        if domain_str == 'Reals':
            return 'Tutti i reali'
        if 'Union' in domain_str:
            return domain_str.replace('Union', '∪').replace('Interval', '')
        if 'Interval' in domain_str:
            return domain_str.replace('Interval', '').replace('(', '(').replace(')', ')')
        return domain_str
    except:
        return str(domain)


# =============================================================================
# HELPER: SIMMETRIE
# =============================================================================

def _check_symmetry(f, x, sp) -> Dict[str, Any]:
    """Verifica se f è pari, dispari o nessuna delle due."""
    try:
        f_neg = f.subs(x, -x)
        f_neg_simplified = sp.simplify(f_neg)
        f_simplified = sp.simplify(f)
        
        if sp.simplify(f_neg_simplified - f_simplified) == 0:
            return {
                'type': 'even',
                'latex': "f(-x) = f(x) \\;\\Rightarrow\\; \\text{funzione PARI (simmetrica rispetto all'asse y)}"
            }
        
        if sp.simplify(f_neg_simplified + f_simplified) == 0:
            return {
                'type': 'odd',
                'latex': "f(-x) = -f(x) \\;\\Rightarrow\\; \\text{funzione DISPARI (simmetrica rispetto all'origine)}"
            }
        
        return {
            'type': 'none',
            'latex': "\\text{Né pari né dispari}"
        }
    except:
        return {'type': 'none', 'latex': "\\text{Non determinabile}"}


# =============================================================================
# HELPER: INTERSEZIONI
# =============================================================================

def _find_intersections(f, x, sp) -> Dict[str, Any]:
    """Trova intersezioni con gli assi."""
    result = {'x_axis': [], 'y_axis': None}
    
    # Asse y: f(0)
    try:
        y_int = f.subs(x, 0)
        if y_int.is_real:
            result['y_axis'] = y_int
    except:
        pass
    
    # Asse x: f(x) = 0
    try:
        solutions = sp.solve(f, x)
        for sol in solutions:
            if sol.is_real:
                result['x_axis'].append(sol)
    except:
        pass
    
    return result


# =============================================================================
# HELPER: SEGNO
# =============================================================================

def _find_sign(f, x, sp) -> Dict[str, Any]:
    """Trova il segno di f(x)."""
    try:
        # Punti dove f = 0
        zeros = _solve_real(sp, sp.Eq(f, 0), x)
        
        if not zeros:
            # Segno costante
            test = f.subs(x, 0)
            if test.is_real:
                sign = "+" if test > 0 else "-"
                return {
                    'latex': f"f({x}) > 0 \\;\\forall x \\in D" if sign == "+"
                            else f"f({x}) < 0 \\;\\forall x \\in D"
                }
        
        # Segno a intervalli
        intervals = []
        if zeros:
            pts = sorted([float(z) for z in zeros])
            test_points = []
            if pts:
                test_points.append(pts[0] - 1)
                for i in range(len(pts) - 1):
                    test_points.append((pts[i] + pts[i+1]) / 2)
                test_points.append(pts[-1] + 1)
            
            for tp in test_points:
                try:
                    val = float(f.subs(x, tp))
                    intervals.append((tp, "+" if val > 0 else "-"))
                except:
                    intervals.append((tp, "?"))
        
        content = "\\text{Studio del segno:}"
        if intervals:
            for tp, sign in intervals:
                content += f" \\\\[0.2em] x = {tp:.4g} \\Rightarrow f = {sign}"
        
        return {'latex': content, 'zeros': zeros}
    except Exception as e:
        return {'latex': f"\\text{{Non calcolabile: {e}}}"}


# =============================================================================
# HELPER: LIMITI
# =============================================================================

def _find_limits(f, x, sp) -> Dict[str, Any]:
    """Trova limiti agli estremi e asintoti."""
    content = ""
    
    # Limiti a ±∞
    try:
        lim_inf = sp.limit(f, x, sp.oo)
        lim_minus_inf = sp.limit(f, x, -sp.oo)
        content += f"\\lim_{{x \\to +\\infty}} f(x) = {_to_latex(lim_inf, sp)}"
        content += " \\\\[0.3em] "
        content += f"\\lim_{{x \\to -\\infty}} f(x) = {_to_latex(lim_minus_inf, sp)}"
    except Exception as e:
        content += f"\\text{{Limiti a infinito non calcolabili}}"
    
    # Asintoti verticali (punti di discontinuità)
    try:
        denom = sp.denom(f)
        if denom != 1:
            zeros_denom = _solve_real(sp, sp.Eq(denom, 0), x)
            if zeros_denom:
                content += " \\\\[0.3em] \\text{Asintoti verticali: }"
                for z in zeros_denom:
                    content += f"\\; x = {_to_latex(z, sp)}"
    except:
        pass
    
    # Asintoti orizzontali
    try:
        lim_inf = sp.limit(f, x, sp.oo)
        if lim_inf.is_real and lim_inf.is_finite:
            content += f" \\\\[0.3em] \\text{{Asintoto orizzontale: }} y = {_to_latex(lim_inf, sp)}"
    except:
        pass
    
    return {'latex': content}


# =============================================================================
# HELPER: MONOTONIA
# =============================================================================

def _find_monotonicity(f1, x, sp, critical_points) -> Dict[str, Any]:
    """Trova intervalli di monotonia da f'(x)."""
    try:
        content = "\\text{Monotonia:}"
        
        if not critical_points:
            test = float(f1.subs(x, 0))
            if test > 0:
                content += " \\; f'(x) > 0 \\;\\forall x \\Rightarrow \\text{crescente}"
            else:
                content += " \\; f'(x) < 0 \\;\\forall x \\Rightarrow \\text{decrescente}"
            return {'latex': content}
        
        pts = sorted([float(p) for p in critical_points])
        
        for i, pt in enumerate(pts):
            content += f" \\\\[0.2em] \\text{{Punto critico: }} x = {pt:.4g}"
        
        return {'latex': content}
    except:
        return {'latex': "\\text{Monotonia non calcolabile}"}


# =============================================================================
# HELPER: CONCAVITÀ
# =============================================================================

def _find_concavity(f2, x, sp, inflection_points) -> Dict[str, Any]:
    """Trova intervalli di concavità da f''(x)."""
    try:
        content = "\\text{Concavità:}"
        
        if not inflection_points:
            test = float(f2.subs(x, 0))
            if test > 0:
                content += " \\; f''(x) > 0 \\Rightarrow \\text{concava verso l'alto (convessa)}"
            else:
                content += " \\; f''(x) < 0 \\Rightarrow \\text{concava verso il basso}"
            return {'latex': content}
        
        pts = sorted([float(p) for p in inflection_points])
        
        for pt in pts:
            content += f" \\\\[0.2em] \\text{{Punto di flesso: }} x = {pt:.4g}"
        
        return {'latex': content}
    except:
        return {'latex': "\\text{Concavità non calcolabile}"}


# =============================================================================
# HELPER: SOLUZIONI REALI
# =============================================================================

def _solve_real(sp, equation, symbol) -> List:
    """Trova solo soluzioni reali."""
    try:
        solutions = sp.solve(equation, symbol)
        real_solutions = []
        for sol in solutions:
            try:
                if sol.is_real:
                    real_solutions.append(sol)
                elif sol.is_complex and abs(sp.im(sol)) < 1e-9:
                    real_solutions.append(sp.re(sol))
            except:
                pass
        return real_solutions
    except:
        return []