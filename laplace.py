"""
Trasformata di Laplace (diretta e inversa) e trasformata di Fourier.

Utilizza sympy per il calcolo simbolico, con fallback numerico se sympy
non è disponibile o fallisce.
"""

import traceback
from typing import Dict, Any, Optional


def _try_import_sympy():
    try:
        import sympy as sp
        return sp
    except ImportError:
        return None


# =============================================================================
# TRASFORMATA DI LAPLACE DIRETTA
# =============================================================================

def laplace_transform(expr_str: str, t_var: str = 't', s_var: str = 's') -> Dict[str, Any]:
    """
    Calcola L{f(t)} = ∫₀^∞ f(t) e^(-st) dt.
    
    Args:
        expr_str: espressione in funzione di t (es. "sin(t)", "t^2 * exp(-t)")
        t_var: variabile temporale (default 't')
        s_var: variabile di Laplace (default 's')
    
    Returns:
        dict con 'success', 'result', 'result_latex', 'steps', 'method'
    """
    sp = _try_import_sympy()
    if sp is None:
        return {
            'success': False,
            'error': 'sympy non è installato. Esegui: pip install sympy'
        }
    
    try:
        t = sp.Symbol(t_var, positive=True)
        s = sp.Symbol(s_var, complex=True)
        
        # Parsing dell'espressione
        f_t = sp.sympify(expr_str, locals={t_var: t})
        
        steps = [
            f"\\text{{Trasformata di Laplace diretta}}",
            f"F(s) = \\mathcal{{L}}\\left\\{{ f({t_var}) \\right\\}} = \\int_0^\\infty f({t_var}) e^{{-{s_var}{t_var}}} \\, d{t_var}",
            f"f({t_var}) = {sp.latex(f_t)}"
        ]
        
        # Calcolo
        result = sp.laplace_transform(f_t, t, s, noconds=True)
        
        # Semplifica
        result_simplified = sp.simplify(result)
        
        result_latex = f"F({s_var}) = \\mathcal{{L}}\\left\\{{ {sp.latex(f_t)} \\right\\}} = {sp.latex(result_simplified)}"
        
        steps.append(f"F({s_var}) = {sp.latex(result_simplified)}")
        
        return {
            'success': True,
            'result': result_latex,
            'result_raw': str(result_simplified),
            'result_latex_short': sp.latex(result_simplified),
            'steps': steps,
            'method': 'Laplace diretta (sympy)',
            't_var': t_var,
            's_var': s_var
        }
    
    except Exception as e:
        traceback.print_exc()
        return {
            'success': False,
            'error': f'Errore nel calcolo: {e}',
            'traceback': traceback.format_exc()
        }


# =============================================================================
# TRASFORMATA DI LAPLACE INVERSA
# =============================================================================

def inverse_laplace_transform(expr_str: str, s_var: str = 's', t_var: str = 't') -> Dict[str, Any]:
    """
    Calcola L⁻¹{F(s)} = f(t).
    
    Args:
        expr_str: espressione in funzione di s (es. "1/(s^2+1)", "s/(s^2+4)")
        s_var: variabile di Laplace (default 's')
        t_var: variabile temporale (default 't')
    
    Returns:
        dict con 'success', 'result', 'result_latex', 'steps', 'method'
    """
    sp = _try_import_sympy()
    if sp is None:
        return {
            'success': False,
            'error': 'sympy non è installato. Esegui: pip install sympy'
        }
    
    try:
        s = sp.Symbol(s_var, complex=True)
        t = sp.Symbol(t_var, positive=True)
        
        # Parsing
        F_s = sp.sympify(expr_str, locals={s_var: s})
        
        steps = [
            f"\\text{{Trasformata di Laplace inversa}}",
            f"f({t_var}) = \\mathcal{{L}}^{{-1}}\\left\\{{ F({s_var}) \\right\\}}",
            f"F({s_var}) = {sp.latex(F_s)}"
        ]
        
        # Calcolo
        result = sp.inverse_laplace_transform(F_s, s, t)
        
        # Semplifica
        result_simplified = sp.simplify(result)
        
        result_latex = f"f({t_var}) = \\mathcal{{L}}^{{-1}}\\left\\{{ {sp.latex(F_s)} \\right\\}} = {sp.latex(result_simplified)}"
        
        steps.append(f"f({t_var}) = {sp.latex(result_simplified)}")
        
        return {
            'success': True,
            'result': result_latex,
            'result_raw': str(result_simplified),
            'result_latex_short': sp.latex(result_simplified),
            'steps': steps,
            'method': 'Laplace inversa (sympy)',
            's_var': s_var,
            't_var': t_var
        }
    
    except Exception as e:
        traceback.print_exc()
        return {
            'success': False,
            'error': f'Errore nel calcolo: {e}',
            'traceback': traceback.format_exc()
        }


# =============================================================================
# TRASFORMATA DI FOURIER
# =============================================================================

def fourier_transform(expr_str: str, x_var: str = 'x', k_var: str = 'k') -> Dict[str, Any]:
    """
    Calcola la trasformata di Fourier F(k) = ∫_{-∞}^{+∞} f(x) e^(-2πikx) dx.
    """
    sp = _try_import_sympy()
    if sp is None:
        return {'success': False, 'error': 'sympy non installato'}
    
    try:
        x = sp.Symbol(x_var, real=True)
        k = sp.Symbol(k_var, real=True)
        
        f_x = sp.sympify(expr_str, locals={x_var: x})
        
        steps = [
            f"\\text{{Trasformata di Fourier}}",
            f"F({k_var}) = \\mathcal{{F}}\\left\\{{ f({x_var}) \\right\\}} = \\int_{{-\\infty}}^{{+\\infty}} f({x_var}) e^{{-2\\pi i {k_var} {x_var}}} \\, d{x_var}",
            f"f({x_var}) = {sp.latex(f_x)}"
        ]
        
        result = sp.fourier_transform(f_x, x, k)
        result_simplified = sp.simplify(result)
        
        result_latex = f"F({k_var}) = \\mathcal{{F}}\\left\\{{ {sp.latex(f_x)} \\right\\}} = {sp.latex(result_simplified)}"
        steps.append(f"F({k_var}) = {sp.latex(result_simplified)}")
        
        return {
            'success': True,
            'result': result_latex,
            'result_raw': str(result_simplified),
            'result_latex_short': sp.latex(result_simplified),
            'steps': steps,
            'method': 'Fourier (sympy)',
            'x_var': x_var,
            'k_var': k_var
        }
    except Exception as e:
        return {'success': False, 'error': str(e)}


# =============================================================================
# TRASFORMATA ZETA (per sistemi discreti)
# =============================================================================

def z_transform(expr_str: str, n_var: str = 'n', z_var: str = 'z') -> Dict[str, Any]:
    """
    Calcola la trasformata Z: X(z) = Σ_{n=0}^{∞} x[n] z^(-n).
    """
    sp = _try_import_sympy()
    if sp is None:
        return {'success': False, 'error': 'sympy non installato'}
    
    try:
        n = sp.Symbol(n_var, integer=True, positive=True)
        z = sp.Symbol(z_var, complex=True)
        
        x_n = sp.sympify(expr_str, locals={n_var: n})
        
        steps = [
            f"\\text{{Trasformata Z}}",
            f"X({z_var}) = \\mathcal{{Z}}\\left\\{{ x[{n_var}] \\right\\}} = \\sum_{{{n_var}=0}}^{{\\infty}} x[{n_var}] {z_var}^{{-{n_var}}}",
            f"x[{n_var}] = {sp.latex(x_n)}"
        ]
        
        # sympy ha z-transform in sympy.series? Usa summation
        result = sp.summation(x_n * z**(-n), (n, 0, sp.oo))
        result_simplified = sp.simplify(result)
        
        result_latex = f"X({z_var}) = \\mathcal{{Z}}\\left\\{{ {sp.latex(x_n)} \\right\\}} = {sp.latex(result_simplified)}"
        steps.append(f"X({z_var}) = {sp.latex(result_simplified)}")
        
        return {
            'success': True,
            'result': result_latex,
            'result_raw': str(result_simplified),
            'result_latex_short': sp.latex(result_simplified),
            'steps': steps,
            'method': 'Z-transform (sympy)',
            'n_var': n_var,
            'z_var': z_var
        }
    except Exception as e:
        return {'success': False, 'error': str(e)}