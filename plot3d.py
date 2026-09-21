"""
Grafici 3D di superfici z = f(x, y) con Plotly.
Usa lambdify di sympy per calcoli veloci (vettorizzati).
"""

import numpy as np
import traceback
from typing import Dict, Any


def _try_import_sympy():
    try:
        import sympy as sp
        return sp
    except ImportError:
        return None


def generate_surface_3d(
    expr_str: str,
    x_range: tuple = (-5, 5),
    y_range: tuple = (-5, 5),
    resolution: int = 50,
    colorscale: str = 'Viridis',
    use_complex: bool = False
) -> Dict[str, Any]:
    """
    Genera i dati per una superficie 3D z = f(x, y).
    
    Args:
        expr_str: espressione in x, y (es. "x^2 + y^2", "sin(x)*cos(y)")
        x_range: (xmin, xmax)
        y_range: (ymin, ymax)
        resolution: numero di punti per lato (10-120)
        colorscale: nome della palette Plotly
        use_complex: se True, calcola |f| (modulo) invece di f
    
    Returns:
        dict con 'success', 'x', 'y', 'z', 'title', 'colorscale'
    """
    sp = _try_import_sympy()
    if sp is None:
        return {'success': False, 'error': 'sympy non installato'}
    
    try:
        resolution = max(10, min(int(resolution), 120))
        
        x_sym = sp.Symbol('x', real=True)
        y_sym = sp.Symbol('y', real=True)
        
        # Parsing
        expr = sp.sympify(expr_str, locals={'x': x_sym, 'y': y_sym})
        
        # Griglia
        x_vals = np.linspace(x_range[0], x_range[1], resolution)
        y_vals = np.linspace(y_range[0], y_range[1], resolution)
        X, Y = np.meshgrid(x_vals, y_vals)
        
        # VETTORIZZATO: usa lambdify per calcolare tutto in una volta
        try:
            if use_complex:
                # Calcola modulo
                f_real = sp.lambdify((x_sym, y_sym), sp.re(expr), modules=['numpy'])
                f_imag = sp.lambdify((x_sym, y_sym), sp.im(expr), modules=['numpy'])
                Z_real = f_real(X, Y)
                Z_imag = f_imag(X, Y)
                Z = np.sqrt(Z_real**2 + Z_imag**2)
            else:
                f = sp.lambdify((x_sym, y_sym), expr, modules=['numpy'])
                Z = f(X, Y)
            
            Z = np.asarray(Z, dtype=float)
            Z = np.where(np.isfinite(Z), Z, np.nan)
        except Exception as e_lamb:
            print(f"[plot3d] lambdify fallita: {e_lamb}")
            # Fallback lento
            Z = np.zeros_like(X)
            for i in range(resolution):
                for j in range(resolution):
                    try:
                        val = complex(expr.subs({x_sym: X[i, j], y_sym: Y[i, j]}))
                        Z[i, j] = abs(val) if use_complex else val.real
                    except:
                        Z[i, j] = np.nan
        
        # Converti NaN in None per JSON
        Z_list = [[float(v) if np.isfinite(v) else None for v in row] for row in Z]
        
        # Titolo
        title = f"z = {sp.latex(expr)}"
        if use_complex:
            title = f"|z| = |{sp.latex(expr)}|"
        
        return {
            'success': True,
            'x': x_vals.tolist(),
            'y': y_vals.tolist(),
            'z': Z_list,
            'title': title,
            'colorscale': colorscale,
            'x_range': list(x_range),
            'y_range': list(y_range),
            'resolution': resolution,
            'expression': sp.latex(expr),
            'is_3d': True
        }
    
    except Exception as e:
        traceback.print_exc()
        return {
            'success': False,
            'error': f'Errore nella generazione della superficie: {e}'
        }

def generate_parametric_surface_3d(
    expr_x: str,
    expr_y: str,
    expr_z: str,
    u_range: tuple = (0, 6.283185307),
    v_range: tuple = (0, 3.141592654),
    resolution: int = 40,
    colorscale: str = 'Viridis'
) -> Dict[str, Any]:
    """
    Genera una superficie parametrica 3D:
    x = X(u, v), y = Y(u, v), z = Z(u, v)
    
    Utile per superfici come:
        sfera: X=sin(u)cos(v), Y=sin(u)sin(v), Z=cos(u)
        toro:  X=(2+cos(u))cos(v), Y=(2+cos(u))sin(v), Z=sin(u)
    """
    sp = _try_import_sympy()
    if sp is None:
        return {'success': False, 'error': 'sympy non installato'}
    
    try:
        resolution = max(10, min(int(resolution), 100))
        
        u_sym = sp.Symbol('u', real=True)
        v_sym = sp.Symbol('v', real=True)
        
        X_expr = sp.sympify(expr_x, locals={'u': u_sym, 'v': v_sym})
        Y_expr = sp.sympify(expr_y, locals={'u': u_sym, 'v': v_sym})
        Z_expr = sp.sympify(expr_z, locals={'u': u_sym, 'v': v_sym})
        
        u_vals = np.linspace(u_range[0], u_range[1], resolution)
        v_vals = np.linspace(v_range[0], v_range[1], resolution)
        U, V = np.meshgrid(u_vals, v_vals)
        
        # VETTORIZZATO con lambdify
        try:
            fx = sp.lambdify((u_sym, v_sym), X_expr, modules=['numpy'])
            fy = sp.lambdify((u_sym, v_sym), Y_expr, modules=['numpy'])
            fz = sp.lambdify((u_sym, v_sym), Z_expr, modules=['numpy'])
            
            X = np.asarray(fx(U, V), dtype=float)
            Y = np.asarray(fy(U, V), dtype=float)
            Z = np.asarray(fz(U, V), dtype=float)
            
            X = np.where(np.isfinite(X), X, np.nan)
            Y = np.where(np.isfinite(Y), Y, np.nan)
            Z = np.where(np.isfinite(Z), Z, np.nan)
        except Exception as e_lamb:
            print(f"[plot3d] lambdify parametrica fallita: {e_lamb}")
            # Fallback lento
            X = np.zeros_like(U)
            Y = np.zeros_like(U)
            Z = np.zeros_like(U)
            for i in range(resolution):
                for j in range(resolution):
                    try:
                        X[i, j] = float(X_expr.subs({u_sym: U[i, j], v_sym: V[i, j]}))
                        Y[i, j] = float(Y_expr.subs({u_sym: U[i, j], v_sym: V[i, j]}))
                        Z[i, j] = float(Z_expr.subs({u_sym: U[i, j], v_sym: V[i, j]}))
                    except:
                        X[i, j] = Y[i, j] = Z[i, j] = np.nan
        
        # Converti NaN in None per JSON
        def clean(arr):
            return [[float(v) if np.isfinite(v) else None for v in row] for row in arr]
        
        title = f"x={sp.latex(X_expr)}, y={sp.latex(Y_expr)}, z={sp.latex(Z_expr)}"
        
        return {
            'success': True,
            'x': clean(X),
            'y': clean(Y),
            'z': clean(Z),
            'title': title,
            'colorscale': colorscale,
            'resolution': resolution,
            'is_3d': True,
            'is_parametric': True,
            'type': 'surface'
        }
    
    except Exception as e:
        traceback.print_exc()
        return {'success': False, 'error': str(e)}


def generate_parametric_curve_3d(
    expr_x: str,
    expr_y: str,
    expr_z: str,
    t_range: tuple = (0, 6.283185307),
    resolution: int = 300,
    color: str = '#8b5cf6'
) -> Dict[str, Any]:
    """
    Genera una curva parametrica 3D:
    x = X(t), y = Y(t), z = Z(t)
    
    Utile per curve come:
        elica: X=cos(t), Y=sin(t), Z=t/5
        nodo trifoglio: X=sin(t)+2sin(2t), Y=cos(t)-2cos(2t), Z=-sin(3t)
    """
    sp = _try_import_sympy()
    if sp is None:
        return {'success': False, 'error': 'sympy non installato'}
    
    try:
        resolution = max(50, min(int(resolution), 2000))
        
        t_sym = sp.Symbol('t', real=True)
        
        X_expr = sp.sympify(expr_x, locals={'t': t_sym})
        Y_expr = sp.sympify(expr_y, locals={'t': t_sym})
        Z_expr = sp.sympify(expr_z, locals={'t': t_sym})
        
        t_vals = np.linspace(t_range[0], t_range[1], resolution)
        
        # VETTORIZZATO con lambdify
        try:
            fx = sp.lambdify(t_sym, X_expr, modules=['numpy'])
            fy = sp.lambdify(t_sym, Y_expr, modules=['numpy'])
            fz = sp.lambdify(t_sym, Z_expr, modules=['numpy'])
            
            X = np.asarray(fx(t_vals), dtype=float)
            Y = np.asarray(fy(t_vals), dtype=float)
            Z = np.asarray(fz(t_vals), dtype=float)
            
            # Gestisci complessi (lambdify può restituire complessi)
            if np.iscomplexobj(X): X = X.real
            if np.iscomplexobj(Y): Y = Y.real
            if np.iscomplexobj(Z): Z = Z.real
            
            # Filtra punti non validi
            valid = np.isfinite(X) & np.isfinite(Y) & np.isfinite(Z)
            X = X[valid]
            Y = Y[valid]
            Z = Z[valid]
        except Exception as e_lamb:
            print(f"[plot3d] lambdify curva fallita: {e_lamb}")
            X, Y, Z = [], [], []
            for t in t_vals:
                try:
                    xv = complex(X_expr.subs(t_sym, t)).real
                    yv = complex(Y_expr.subs(t_sym, t)).real
                    zv = complex(Z_expr.subs(t_sym, t)).real
                    if all(np.isfinite(v) for v in [xv, yv, zv]):
                        X.append(float(xv))
                        Y.append(float(yv))
                        Z.append(float(zv))
                except:
                    pass
        
        title = f"x={sp.latex(X_expr)}, y={sp.latex(Y_expr)}, z={sp.latex(Z_expr)}"
        
        return {
            'success': True,
            'x': X.tolist() if isinstance(X, np.ndarray) else X,
            'y': Y.tolist() if isinstance(Y, np.ndarray) else Y,
            'z': Z.tolist() if isinstance(Z, np.ndarray) else Z,
            'title': title,
            'color': color,
            'resolution': resolution,
            'is_3d': True,
            'is_curve': True,
            'type': 'curve'
        }
    
    except Exception as e:
        traceback.print_exc()
        return {'success': False, 'error': str(e)}    