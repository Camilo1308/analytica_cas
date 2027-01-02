from flask import Flask, render_template, request, jsonify, redirect, url_for
from flask_login import LoginManager, login_required, current_user
import numpy as np
import math
import cmath
import traceback
import re
import sys
import base64
import io
import os
import atexit
import sympy as sp
from jobs import create_job, get_job, start_cleanup_thread
import time
import json
from dotenv import load_dotenv
load_dotenv()
from ai_backend import registra_ai
registra_ai(app, login_required)

# Imposta limite ricorsione più alto ma sicuro
sys.setrecursionlimit(2000)

# Importazione dei moduli custom
from expressions import Constant, Variable, Add, Mul, Pow, Div, Sub, Abs, Ln, Pi, Euler
from functions import *
from simplifier import deep_simplify
from solver import integrate_definite
from taylor import get_taylor_series
from limits import calculate_limit
from partial_diff import compute_derivative, format_derivative_latex
from trig_powers import *
from geogebra_cas import GeoExpr, interactive

# Import moduli avanzati
from matrix import (
    Matrix, solve_system, solve_gauss, solve_gauss_jordan,
    solve_cramer, solve_lu, solve_jacobi, solve_gauss_seidel
)
from odes import ODE_First_Order, ODE_Second_Order_Constant, ODE_System
from integration import Integrator, IntegrationResult
from fractals import generate_fractal, fractal_to_base64
from fractals3d import generate_fractal3d, fractal3d_stats, fractal3d_to_plotly_data

# Import risolutore equazioni
from equation_solver import (
    solve_polynomial,
    parse_polynomial_string,
    PolynomialSolver,
    solve_equation
)

# Import risolutore sistemi di equazioni
from equation_system_solver import solve_equation_system

# Import ODE simboliche
from symbolic_ode import solve_symbolic_ode

# Import PDE simboliche e numeriche
from symbolic_pde import solve_symbolic_pde
from numeric_pde import solve_pde_numeric

# Import bridge Wolfram Engine
from wolfram_bridge import (
    init_wolfram_session,
    close_wolfram_session,
    get_wolfram_status,
    solve_pde_with_wolfram,
)

# Import PDE 2D via Wolfram NDSolve
from wolfram_pde_2d import solve_pde_2d_wolfram

# Import trasformate (Laplace, Fourier, Z)
from laplace import (
    laplace_transform,
    inverse_laplace_transform,
    fourier_transform,
    z_transform
)

# Import risolutore disequazioni
from inequality_solver import (
    solve_inequality,
    solve_inequality_from_string,
    analyze_inequality
)

# Import coniche
from conics import (
    analyze_conic,
    parse_conic_equation,
    classify_conic
)

# Import grafici 3D
from plot3d import (
    generate_surface_3d,
    generate_parametric_surface_3d,
    generate_parametric_curve_3d
)
from function_analysis import analyze_function
from trig_integration import integrate_trig_power

# Import modelli e auth
from models import db, User, History, SavedExpression
from auth import auth_bp

# ← FASE 6: Error Reporter
from error_reporter import ErrorReporter, classify_exception, ErrorReport

# Istanza globale dell'integratore
integrator = Integrator()

app = Flask(__name__)
# ─── Fix serializzazione NaN/Infinity ───
app.config['JSON_SORT_KEYS'] = False

@app.after_request
def _sanitize_json(response):
    """Sostituisce NaN/Infinity con null prima di inviare al client."""
    if response.mimetype == 'application/json':
        try:
            # Ricodifica il body rimuovendo NaN/Infinity
            data = response.get_json(silent=True)
            if data is not None:
                def _clean(obj):
                    if isinstance(obj, float):
                        if obj != obj or obj in (float('inf'), float('-inf')):
                            return None
                        return obj
                    if isinstance(obj, dict):
                        return {k: _clean(v) for k, v in obj.items()}
                    if isinstance(obj, list):
                        return [_clean(v) for v in obj]
                    return obj
                
                cleaned = _clean(data)
                response.set_data(json.dumps(cleaned, ensure_ascii=False))
                response.headers['Content-Type'] = 'application/json; charset=utf-8'
        except Exception:
            pass
    return response
start_cleanup_thread()
app.config['JSON_AS_ASCII'] = False
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'dev-secret-key-change-in-production')
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///cas_users.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['SESSION_COOKIE_HTTPONLY'] = True
app.config['SESSION_COOKIE_SAMESITE'] = 'Lax'
app.config['REMEMBER_COOKIE_HTTPONLY'] = True
app.config['REMEMBER_COOKIE_DURATION'] = 60 * 60 * 24 * 30

# Init database
db.init_app(app)

# Init login manager
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'auth.login'
login_manager.login_message = 'Devi effettuare il login per accedere'
login_manager.login_message_category = 'warning'


@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))


# Registra blueprint auth
app.register_blueprint(auth_bp)

# Crea tabelle al primo avvio
with app.app_context():
    db.create_all()
    print("Database inizializzato")


# =============================================================================
# FUNZIONI DI UTILITÀ
# =============================================================================

def _format_latex_number(x, precision=6):
    if isinstance(x, complex):
        if abs(x.imag) < 1e-10:
            x = x.real
        else:
            sign = "+" if x.imag >= 0 else "-"
            return f"{x.real:.{precision}g} {sign} {abs(x.imag):.{precision}g}i"
    if abs(x - round(x)) < 1e-9:
        return str(int(round(x)))
    return f"{x:.{precision}g}"

def preprocess_geogebra_notation(expr_str):
    # Converte ^ in ** per Python
    expr_str = expr_str.replace('^', '**')
    
    # Gestisce funzioni elevate a potenza tipo sin(x)^2 -> (sin(x))**2
    pattern = r'(sin|cos|tan|sec|csc|cot|sinh|cosh|tanh|ln)\*\*(\d+)\s*\(([^)]+)\)'
    def replace_func_pow(match):
        func = match.group(1)
        power = match.group(2)
        arg = match.group(3)
        return f'({func}({arg}))**{power}'
    expr_str = re.sub(pattern, replace_func_pow, expr_str)
    
    # Gestisce funzioni elevate a potenza senza parentesi tipo sin^2(x) -> (sin(x))**2
    pattern2 = r'(sin|cos|tan|sec|csc|cot|sinh|cosh|tanh|ln)\*\*(\d+)\s+([a-zA-Z])'
    def replace_func_pow2(match):
        func = match.group(1)
        power = match.group(2)
        arg = match.group(3)
        return f'({func}({arg}))**{power}'
    expr_str = re.sub(pattern2, replace_func_pow2, expr_str)
    
    return expr_str

def parse_expression(expr_str, complex_mode=False):
    print(f"DEBUG PARSER - Input: {expr_str}")
    
       # 1. Preprocessing standard (^ → **)
    expr_str = preprocess_geogebra_notation(expr_str)
    
    # 2. Gestisci esplicitamente e^x → exp(x) DOPO il preprocessing
    # (così 'e**x' diventa 'exp(x)' e non 'expx')
    # Cattura e**(...) o e**termine
    expr_str = re.sub(r'(?<![a-zA-Z0-9_])e\*\*\(([^()]*(?:\([^()]*\)[^()]*)*)\)', 
                      lambda m: f'exp({m.group(1)})', expr_str)
    expr_str = re.sub(r'(?<![a-zA-Z0-9_])e\*\*([a-zA-Z_][a-zA-Z0-9_]*|\d+(?:\.\d+)?)', 
                      lambda m: f'exp({m.group(1)})', expr_str)
    expr_str = re.sub(r'(?<![a-zA-Z0-9_])e\*\*-([a-zA-Z_][a-zA-Z0-9_]*|\d+(?:\.\d+)?)', 
                      lambda m: f'exp(-{m.group(1)})', expr_str)
    
    clean_expr = expr_str.replace(' ', '')
    clean_expr = re.sub(r'cbrt\(([^)]+)\)', r'Pow(\1, 1/3)', clean_expr)
    clean_expr = re.sub(r'root\(([^,]+),\s*([^)]+)\)', r'Pow(\1, 1/\2)', clean_expr)

    if complex_mode:
        clean_expr = re.sub(r'(\d+(?:\.\d+)?)i', r'\1*1j', clean_expr)
        clean_expr = re.sub(r'(?<![a-zA-Z0-9])i(?![a-zA-Z])', '1j', clean_expr)
        
    print(f"DEBUG PARSER - Espressione finale: {clean_expr}")
    
    context = {
        'x': Variable('x'), 'y': Variable('y'), 'z': Variable('z'),
        '1j': complex(0, 1),
        're': lambda z: Constant(z.real if hasattr(z, 'real') else z),
        'im': lambda z: Constant(z.imag if hasattr(z, 'imag') else 0),
        'conj': lambda z: Constant(z.conjugate() if hasattr(z, 'conjugate') else z),
        'arg': lambda z: Constant(cmath.phase(z) if hasattr(z, 'real') else 0),
        'abs': Abs,
        'sin': Sin, 'cos': Cos, 'tan': Tan,
        'sec': Sec, 'csc': Csc, 'cot': Cot,
        'asin': Asin, 'acos': Acos, 'atan': Atan,
        'asec': Asec, 'acsc': Acsc, 'acot': Acot,
        'sinh': Sinh, 'cosh': Cosh, 'tanh': Tanh,
        'sech': Sech, 'csch': Csch, 'coth': Coth,
        'asinh': Asinh, 'acosh': Acosh, 'atanh': Atanh,
        'asech': Asech, 'acsch': Acsch, 'acoth': Acoth,
        'exp': Exp, 'ln': Ln, 'log': Log,
        'Exp': Exp,  # Aggiunto per sicurezza
        'sqrt': Sqrt, 'root': Root,
        'polygamma': Polygamma, 'gamma': Gamma, 'zeta': Zeta,
        'factorial': Factorial, 'lambertw': LambertW,
        'floor': Floor, 'ceil': Ceil, 'round': Round,
        'erf': Erf, 'erfc': Erfc, 'erfi': Erfi,
        'fresnels': FresnelS, 'fresnelc': FresnelC,
        'ei': Ei, 'si': Si, 'ci': Ci, 'li': Li,
        'sinc': Sinc,
        'beta': lambda a, b: Beta(a, b), 'loggamma': LogGamma,
        'sin_pow': sin_pow, 'cos_pow': cos_pow, 'tan_pow': tan_pow,
        'sec_pow': sec_pow, 'csc_pow': csc_pow, 'cot_pow': cot_pow,
        'asin_pow': asin_pow, 'acos_pow': acos_pow, 'atan_pow': atan_pow,
        'sinh_pow': sinh_pow, 'cosh_pow': cosh_pow, 'tanh_pow': tanh_pow,
        'Pow': Pow, 'Add': Add, 'Mul': Mul, 'Div': Div, 'Sub': Sub,
        'pi': Pi, 
        'e': Euler, 
        'E': Euler,
        'GeoExpr': GeoExpr
    }
    
    try:
        result = eval(clean_expr, {"__builtins__": {}}, context)
        print(f"DEBUG PARSER - Risultato: {result}")
        if isinstance(result, (int, float)):
            return Constant(result)
        if isinstance(result, complex):
            return Constant(result)
        return result
    except Exception as e:
        print(f"DEBUG PARSER - ERRORE: {e}")
        raise ValueError(f"Errore sintassi: {str(e)}")

def parse_complex_number(s):
    s = s.strip().replace(' ', '')
    if s == 'i':
        return complex(0, 1)
    if s == '-i':
        return complex(0, -1)
    if s.endswith('i') and not s.endswith('pi'):
        try:
            imag_part = float(s[:-1]) if s[:-1] else 1
            return complex(0, imag_part)
        except:
            pass
    match = re.match(r'^([+-]?\d*\.?\d*)?([+-]\d*\.?\d*i)?$', s)
    if match:
        real_part = 0
        imag_part = 0
        real_str = match.group(1)
        if real_str and real_str not in ['+', '-']:
            try:
                real_part = float(real_str)
            except:
                pass
        imag_str = match.group(2)
        if imag_str:
            imag_str = imag_str.replace('i', '')
            if imag_str in ['+', '-']:
                imag_part = float(imag_str + '1')
            else:
                try:
                    imag_part = float(imag_str)
                except:
                    pass
        return complex(real_part, imag_part)
    try:
        return complex(float(s))
    except:
        return None

def format_complex_result(val):
    if isinstance(val, complex):
        re = val.real
        im = val.imag
        if abs(im) < 1e-10:
            return f"{re:.6f}"
        if abs(re) < 1e-10:
            return f"{im:.6f}i"
        sign = "+" if im > 0 else "-"
        return f"{re:.6f} {sign} {abs(im):.6f}i"
    return str(val)


def get_variables_from_expr(expr):
    variables = set()

    def _extract(expr_obj):
        if isinstance(expr_obj, Variable):
            variables.add(expr_obj.name)
        elif hasattr(expr_obj, 'left') and hasattr(expr_obj, 'right'):
            _extract(expr_obj.left)
            _extract(expr_obj.right)
        elif hasattr(expr_obj, 'arg'):
            _extract(expr_obj.arg)
        elif hasattr(expr_obj, 'argument'):
            _extract(expr_obj.argument)
        elif hasattr(expr_obj, 'base'):
            _extract(expr_obj.base)
            _extract(expr_obj.exponent)

    try:
        _extract(expr)
    except:
        pass
    return list(variables) if variables else ['x']


def _eval_expr_grid(f_expr, x_sym, x_array):
    try:
        fl = sp.lambdify(x_sym, f_expr, modules=['numpy'])
        y = fl(x_array)
        y = np.asarray(y, dtype=float)
        return [float(v) if np.isfinite(v) else None for v in y]
    except Exception:
        result = []
        for xv in x_array:
            try:
                val = complex(f_expr.subs(x_sym, xv))
                if abs(val.imag) < 1e-9 and np.isfinite(val.real):
                    result.append(float(val.real))
                else:
                    result.append(None)
            except Exception:
                result.append(None)
        return result


def _real_critical_points(f_expr, x_sym, a=-1e6, b=1e6):
    cps = []
    try:
        sols = sp.solve(sp.Eq(f_expr, 0), x_sym)
    except Exception:
        sols = []
    for cp in sols:
        try:
            if cp.is_real:
                val = float(cp)
            elif cp.is_real is None:
                cpv = complex(cp.evalf())
                if abs(cpv.imag) < 1e-8:
                    val = cpv.real
                else:
                    continue
            else:
                continue
            if a <= val <= b:
                cps.append(val)
        except Exception:
            continue
    return sorted(set(cps))


def _save_history(action, expr_raw, result_latex):
    try:
        if not (current_user and current_user.is_authenticated):
            return
        expression = (expr_raw or '')[:500]
        result = (result_latex or '')[:1000]
        if not action or action.startswith('unknown'):
            return
        item = History(
            user_id=current_user.id,
            action=action[:50],
            expression=expression,
            result=result
        )
        db.session.add(item)
        current_user.total_calculations = (current_user.total_calculations or 0) + 1
        db.session.commit()
        excess = current_user.history.count() - 100
        if excess > 0:
            old_items = current_user.history.order_by(History.created_at.asc()).limit(excess).all()
            for old in old_items:
                db.session.delete(old)
            db.session.commit()
    except Exception as e:
        db.session.rollback()
        print(f"[history] impossibile salvare: {e}")


# =============================================================================
# FUNZIONE ESTRATTA PER PDE 2D (eseguibile in thread asincrono)
# =============================================================================

def _solve_pde_2d_wolfram_blocking(params, job_id=None):
    from jobs import update_job_progress

    def _progress(pct, msg=None):
        if job_id:
            update_job_progress(job_id, pct, msg)

    _progress(5, 'Verifica Wolfram Engine...')

    if not WOLFRAM_ENABLED:
        return {
            'success': False,
            'error': 'Wolfram Engine non disponibile. Verifica la licenza e riavvia il server.',
            'steps': [
                "\\text{Il bridge Wolfram non è stato inizializzato.}",
                "\\text{Verifica che Wolfram Engine sia installato e attivato:}",
                "\\text{wolframscript -code \"1+1\"}"
            ],
            'plot_data': {'is_3d': False},
        }

    try:
        pde_type = params.get('pde2d_type', 'heat')
        _progress(15, 'Costruzione script Wolfram...')

        wparams = {
            'Lx': float(params.get('pde2d_Lx', 1.0)),
            'Ly': float(params.get('pde2d_Ly', 1.0)),
            'T': float(params.get('pde2d_T', 1.0)),
            'nx': int(params.get('pde2d_nx', 40)),
            'ny': int(params.get('pde2d_ny', 40)),
            'nt': int(params.get('pde2d_nt', 30)),
            'u0': params.get('pde2d_u0', 'sin(pi*x/Lx) * sin(pi*y/Ly)'),
            'bc': params.get('pde2d_bc', '0'),
            'f': params.get('pde2d_f', '0'),
            'v0': params.get('pde2d_v0', '0'),
            'alpha': float(params.get('pde2d_alpha', 0.01)),
            'c': float(params.get('pde2d_c', 1.0)),
            'D_coef': float(params.get('pde2d_D', 0.01)),
            'reaction': params.get('pde2d_reaction', 'u * (1 - u)'),
        }

        _progress(25, 'Avvio Wolfram NDSolve...')
        result = solve_pde_2d_wolfram(pde_type, wparams)
        _progress(85, 'Elaborazione risultato...')

        if not result.get('success'):
            return {
                'success': False,
                'error': f"Errore Wolfram NDSolve: {result.get('error', '?')}",
                'steps': ([f"\\text{{Risposta Wolfram: {result['raw_wolfram'][:200]}}}"]
                          if result.get('raw_wolfram') else []),
                'plot_data': {'is_3d': False},
            }

        pde_labels = {
            'heat': 'Calore 2D', 'wave': 'Onde 2D', 'laplace': 'Laplace 2D',
            'poisson': 'Poisson 2D', 'reaction_diffusion': 'Reazione-Diffusione 2D',
        }

        result_latex = f"\\text{{\\textbf{{Wolfram NDSolve}} - {pde_labels.get(pde_type, pde_type)}}}"
        result_latex += f"\\\\[0.3em] \\text{{Dominio: }} [{wparams['Lx']}, {wparams['Ly']}]"
        result_latex += f"\\\\[0.3em] \\text{{Griglia: }} {wparams['nx']} \\times {wparams['ny']}"
        if pde_type in ('heat', 'wave', 'reaction_diffusion'):
            result_latex += f"\\\\[0.3em] \\text{{Tempo: }} t \\in [0, {wparams['T']}]"
        result_latex += f"\\\\[0.3em] \\text{{Metodo: NDSolve (adattivo)}}"

        plot_data = result.get('plot_data', {'is_3d': False})

        steps = [
            f"\\text{{PDE tipo: {pde_labels.get(pde_type, pde_type)}}}",
            f"\\text{{Metodo: Wolfram NDSolve}}",
            f"\\text{{Risoluzione spaziale: {wparams['nx']}×{wparams['ny']}}}",
        ]

        _progress(100, 'Completato')

        return {
            'success': True,
            'result': result_latex,
            'steps': steps,
            'plot_data': plot_data,
            'engine': 'wolfram',
            'pde_2d_type': pde_type,
        }

    except Exception as e:
        traceback.print_exc()
        return {
            'success': False,
            'error': f"Errore PDE 2D: {e}",
            'plot_data': {'is_3d': False},
        }


# =============================================================================
# ROUTE PRINCIPALI
# =============================================================================

@app.route('/')
@login_required
def index():
    return render_template('index.html', user=current_user.to_dict())


@app.route('/fractal', methods=['POST'])
@login_required
def fractal():
    data = request.get_json()
    fractal_type = data.get('fractal_type', 'mandelbrot')
    width = int(data.get('width', 500))
    height = int(data.get('height', 500))
    center_x = float(data.get('center_x', 0))
    center_y = float(data.get('center_y', 0))
    zoom = float(data.get('zoom', 1))
    max_iter = int(data.get('max_iter', 100))
    palette = data.get('palette', 'fire')
    julia_c_real = float(data.get('julia_c_real', -0.7))
    julia_c_imag = float(data.get('julia_c_imag', 0.27015))

    width = min(width, 800)
    height = min(height, 800)
    max_iter = min(max_iter, 500)
    zoom = max(0.01, min(zoom, 1e10))

    try:
        img, iterations = generate_fractal(
            fractal_type, width, height,
            center_x, center_y, zoom,
            max_iter, palette,
            julia_c_real, julia_c_imag
        )
        img_base64 = fractal_to_base64(img)
        if img_base64:
            return jsonify({
                'success': True,
                'image': f'data:image/png;base64,{img_base64}',
                'width': width, 'height': height,
                'center_x': center_x, 'center_y': center_y,
                'zoom': zoom, 'max_iter': max_iter,
                'fractal_type': fractal_type, 'palette': palette,
                'iterations_max': int(iterations.max())
            })
        else:
            return jsonify({
                'success': True,
                'image_array': img.tolist(),
                'width': width, 'height': height,
                'fractal_type': fractal_type
            })
    except Exception as e:
        traceback.print_exc()
        report = ErrorReporter.classify(e, context={'action': 'fractal'})
        return jsonify(report.to_dict())


@app.route('/fractal3d', methods=['POST'])
@login_required
def fractal3d():
    data = request.get_json()
    fractal_type = data.get('fractal_type', 'mandelbulb')
    grid_size = min(int(data.get('grid_size', 35)), 60)
    max_iter = min(int(data.get('max_iter', 8)), 12)

    kwargs = {}
    if fractal_type == 'mandelbulb':
        kwargs['power'] = int(data.get('power', 8))
        kwargs['extent'] = float(data.get('extent', 1.5))
    elif fractal_type == 'mandelbox':
        kwargs['scale'] = float(data.get('scale', -1.5))
        kwargs['extent'] = float(data.get('extent', 3.0))
    elif fractal_type == 'julia3d':
        kwargs['c'] = (
            float(data.get('c_w', 0.0)),
            float(data.get('c_x', 0.5)),
            float(data.get('c_y', -0.5)),
            float(data.get('c_z', 0.5))
        )
        kwargs['extent'] = float(data.get('extent', 1.5))
    elif fractal_type == 'sierpinski':
        kwargs['extent'] = float(data.get('extent', 1.2))
    elif fractal_type == 'menger':
        kwargs['extent'] = float(data.get('extent', 1.0))
        kwargs['level'] = int(data.get('level', 3))

    try:
        X, Y, Z, V = generate_fractal3d(fractal_type, grid_size, max_iter, **kwargs)
        stats = fractal3d_stats(V)
        x_vals, y_vals, z_vals, v_vals = fractal3d_to_plotly_data(X, Y, Z, V)
        return jsonify({
            'success': True,
            'x': x_vals, 'y': y_vals, 'z': z_vals, 'value': v_vals,
            'fractal_type': fractal_type,
            'grid_size': grid_size,
            'max_iter': max_iter,
            'stats': stats
        })
    except Exception as e:
        traceback.print_exc()
        report = ErrorReporter.classify(e, context={'action': 'fractal3d'})
        return jsonify(report.to_dict())


@app.route('/calculate', methods=['POST'])
@login_required
def calculate():
    """Endpoint principale per i calcoli"""
    data = request.get_json()

    expr_raw = data.get('expression', '0')
    action = data.get('action', 'derivative')
    var_target = data.get('variable', 'x').strip().lower()
    order_val = int(data.get('order', 1))
    a = float(data.get('a', -10))
    b = float(data.get('b', 10))
    complex_mode = data.get('complex_mode', False)

    print(f"\n{'='*60}")
    print(f"RICHIESTA: action={action}, expr={expr_raw}, a={a}, b={b}, user={current_user.username}")
    print(f"{'='*60}")

        # --- parsing x0 ---
    x0_raw = data.get('x0', 0)

    def _parse_numeric_input(val):
        """Parsa x0 come numero, inf, -inf, pi, e, oppure espressione tipo 'pi/2'."""
        if val is None or val == '':
            return 0.0
        if isinstance(val, (int, float)):
            return float(val)
        if not isinstance(val, str):
            return 0.0

        s = val.strip().lower()

        # valori speciali
        if s in ('inf', '+inf', 'oo', 'infinity', '+infinity'):
            return math.inf
        if s in ('-inf', '-oo', '-infinity'):
            return -math.inf
        if s == 'pi':
            return math.pi
        if s == 'e':
            return math.e

        # prova come numero
        try:
            return float(s)
        except ValueError:
            pass

        # prova come espressione con sympy (es. 'pi/2', '2*pi', 'e^2')
        try:
            import sympy as sp
            expr = sp.sympify(s, locals={'pi': sp.pi, 'e': sp.E})
            if expr.is_number:
                return float(expr.evalf())
        except Exception:
            pass

        return 0.0  # fallback

    x0_val = _parse_numeric_input(x0_raw)
    if complex_mode and isinstance(x0_raw, str) and 'i' in x0_raw:
        x0_val = parse_complex_number(x0_raw)
        if x0_val is None:
            x0_val = 0

    response_extras = {}

    try:
        result_latex = ""
        steps_didattici = []
        plot_data = {"is_3d": False}

        # =====================================================================
        # MATRICI
        # =====================================================================
        if action == 'matrix_det':
            try:
                matrix_data = data.get('matrix', [])
                if not matrix_data:
                    raise ValueError("Matrice vuota")
                A = Matrix(matrix_data)
                det = A.determinant()
                result_latex = f"\\det {A.to_latex()} = {det:.6g}"
            except Exception as e:
                report = ErrorReporter.classify(e, context={'action': 'matrix_det'})
                result_latex = f"\\text{{{report.reason}}}"
                response_extras['error_hint'] = report.hint
                response_extras['error_suggestion'] = report.suggestion

        elif action == 'matrix_inverse':
            try:
                matrix_data = data.get('matrix', [])
                A = Matrix(matrix_data)
                A_inv = A.inverse()
                result_latex = f"{A.to_latex()}^{{-1}} = {A_inv.to_latex()}"
            except Exception as e:
                report = ErrorReporter.classify(e, context={'action': 'matrix_inverse'})
                result_latex = f"\\text{{{report.reason}}}"
                response_extras['error_hint'] = report.hint
                response_extras['error_suggestion'] = report.suggestion

        elif action == 'matrix_rank':
            try:
                matrix_data = data.get('matrix', [])
                A = Matrix(matrix_data)
                result_latex = f"\\text{{Rango}}({A.to_latex()}) = {A.rank()}"
            except Exception as e:
                report = ErrorReporter.classify(e, context={'action': 'matrix_rank'})
                result_latex = f"\\text{{{report.reason}}}"
                response_extras['error_hint'] = report.hint
                response_extras['error_suggestion'] = report.suggestion

        elif action == 'matrix_trace':
            try:
                matrix_data = data.get('matrix', [])
                A = Matrix(matrix_data)
                result_latex = f"\\text{{Traccia}}({A.to_latex()}) = {A.trace():.6g}"
            except Exception as e:
                report = ErrorReporter.classify(e, context={'action': 'matrix_trace'})
                result_latex = f"\\text{{{report.reason}}}"
                response_extras['error_hint'] = report.hint
                response_extras['error_suggestion'] = report.suggestion

        elif action == 'matrix_eigen':
            try:
                matrix_data = data.get('matrix', [])
                A = Matrix(matrix_data)
                vals = A.eigenvalues()
                vals_str = ", ".join(
                    f"{v:.6g}" if not isinstance(v, complex)
                    else f"{v.real:.4g} {v.imag:+.4g}i"
                    for v in vals
                )
                result_latex = (f"\\text{{Autovalori di }} {A.to_latex()} = "
                                f"\\left\\{{{vals_str}\\right\\}}")
            except Exception as e:
                report = ErrorReporter.classify(e, context={'action': 'matrix_eigen'})
                result_latex = f"\\text{{{report.reason}}}"
                response_extras['error_hint'] = report.hint
                response_extras['error_suggestion'] = report.suggestion

        elif action == 'matrix_solve':
            try:
                matrix_data = data.get('matrix', [])
                vector_data = data.get('vector', [])
                method = data.get('method', 'gauss')
                A = Matrix(matrix_data)
                b_vec = vector_data
                x = solve_system(A, b_vec, method=method)
                x_str = ", \\quad ".join(
                    f"x_{{{i+1}}} = {xi:.6g}" for i, xi in enumerate(x)
                )
                method_name = {
                    'gauss': 'Gauss', 'gauss-jordan': 'Gauss-Jordan',
                    'cramer': 'Cramer', 'lu': 'LU',
                    'jacobi': 'Jacobi', 'gauss-seidel': 'Gauss-Seidel'
                }.get(method, method)
                result_latex = (f"\\text{{Metodo {method_name}: }} "
                                f"\\left\\{{{x_str}\\right\\}}")
            except Exception as e:
                report = ErrorReporter.classify(e, context={'action': 'matrix_solve'})
                result_latex = f"\\text{{{report.reason}}}"
                response_extras['error_hint'] = report.hint
                response_extras['error_suggestion'] = report.suggestion

        # =====================================================================
        # SISTEMI DI EQUAZIONI
        # =====================================================================
        elif action == 'solve_equation_system':
            try:
                eqs_raw = data.get('system_equations', [])
                vars_raw = data.get('system_variables', 'x, y')
                use_wolfram = bool(data.get('system_use_wolfram', False))
                ic_raw = data.get('system_initial_conditions', '')
                allow_complex_sol = data.get('allow_complex_solutions', True)

                if isinstance(eqs_raw, str):
                    equations_list = [
                        line.strip() for line in eqs_raw.split('\n')
                        if line.strip()
                    ]
                else:
                    equations_list = [
                        str(e).strip() for e in eqs_raw if str(e).strip()
                    ]

                if isinstance(vars_raw, str):
                    variables_list = [
                        v.strip() for v in re.split(r'[,\s]+', vars_raw)
                        if v.strip()
                    ]
                else:
                    variables_list = [
                        str(v).strip() for v in vars_raw if str(v).strip()
                    ]

                initial_conditions = {}
                if ic_raw and ic_raw.strip():
                    ic_parts = re.split(r'[,\n]+', ic_raw.strip())
                    for ic_part in ic_parts:
                        ic_part = ic_part.strip()
                        if not ic_part:
                            continue
                        m_ic = re.match(
                            r"([a-zA-Z_][a-zA-Z0-9_]*)\s*(?:\'*)?\s*"
                            r"\(\s*[^)]+\s*\)\s*=\s*(.+)",
                            ic_part
                        )
                        if m_ic:
                            func_name = m_ic.group(1)
                            value = m_ic.group(2).strip()
                            initial_conditions[func_name] = value

                print(f"[system] IC parsate: {initial_conditions}")

                if not equations_list:
                    report = ErrorReporter.from_message("Nessuna equazione inserita",
                                                       context={'action': 'solve_equation_system'})
                    result_latex = f"\\text{{{report.reason}}}"
                    response_extras['error_hint'] = report.hint
                    response_extras['error_suggestion'] = report.suggestion
                elif not variables_list:
                    report = ErrorReporter.from_message("Nessuna variabile specificata",
                                                       context={'action': 'solve_equation_system'})
                    result_latex = f"\\text{{{report.reason}}}"
                    response_extras['error_hint'] = report.hint
                    response_extras['error_suggestion'] = report.suggestion
                else:
                    result = solve_equation_system(
                        equations_list,
                        variables_list,
                        use_wolfram,
                        allow_complex=allow_complex_sol,
                        initial_conditions=initial_conditions if initial_conditions else None,
                    )

                    if not result.get('success'):
                        report = ErrorReporter.from_message(
                            result.get('error', '?'),
                            context={'action': 'solve_equation_system'}
                        )
                        result_latex = f"\\text{{{report.reason}}}"
                        response_extras['error_hint'] = report.hint
                        response_extras['error_suggestion'] = report.suggestion
                        if result.get('steps'):
                            steps_didattici = result['steps']
                    else:
                        steps_didattici = result.get('steps', [])

                        if result.get('is_linear'):
                            tipo = 'Lineare'
                        else:
                            tipo = 'Non lineare'

                        system_type = result.get('system_type', '')
                        if system_type == 'differential':
                            tipo = 'Differenziale'

                        result_latex = f"\\text{{Sistema {tipo}}}"

                        if result.get('n_equations') and result.get('n_variables'):
                            result_latex += (
                                f"\\\\[0.3em] \\text{{{result['n_equations']} equazioni, "
                                f"{result['n_variables']} incognite}}"
                            )

                        if result.get('has_none'):
                            result_latex += (
                                " \\\\[0.5em] "
                                "\\boxed{\\text{Impossibile (nessuna soluzione)}}"
                            )
                            response_extras = {
                                'system_linear': result.get('is_linear', False),
                                'system_none': True,
                                'method': result.get('method', ''),
                            }
                        elif result.get('has_infinite'):
                            result_latex += (
                                " \\\\[0.5em] "
                                "\\text{(infinite soluzioni, parametriche)}"
                            )
                            sols_latex = result.get('solutions_latex', [])
                            if sols_latex:
                                result_latex += " \\\\[0.5em]"
                                for sol in sols_latex:
                                    result_latex += f"\\\\[0.3em] {sol}"
                            response_extras = {
                                'system_linear': result.get('is_linear', False),
                                'system_infinite': True,
                                'method': result.get('method', ''),
                            }
                        else:
                            sols_latex = result.get('solutions_latex', [])
                            if sols_latex:
                                result_latex += " \\\\[0.5em]"
                                for i, sol in enumerate(sols_latex, 1):
                                    if len(sols_latex) > 1:
                                        result_latex += (
                                            f"\\\\[0.3em] "
                                            f"\\text{{Soluzione {i}: }} {sol}"
                                        )
                                    else:
                                        result_latex += (
                                            f"\\\\[0.3em] \\boxed{{ {sol} }}"
                                        )
                            response_extras = {
                                'system_linear': result.get('is_linear', False),
                                'system_none': False,
                                'method': result.get('method', ''),
                            }

                        conditions = result.get('conditions', [])
                        if conditions:
                            response_extras['conditions'] = conditions

                        if result.get('warnings'):
                            response_extras['warnings'] = result['warnings']

                        if result.get('engine') == 'wolfram':
                            result_latex += " \\\\[0.3em] \\text{(Wolfram Engine)}"
                            response_extras['engine'] = 'wolfram'
                        else:
                            response_extras['engine'] = 'sympy'

                        if result.get('plot_data'):
                            plot_data = result['plot_data']
                        else:
                            # ─── Genera grafico per sistemi algebrici ───
                            try:
                                import numpy as _np
                                
                                if len(variables_list) >= 2 and result.get('solutions'):
                                    var_x = variables_list[0]
                                    var_y = variables_list[1]
                                    x_sym = sp.Symbol(var_x, real=True)
                                    y_sym = sp.Symbol(var_y, real=True)
                                    
                                    # Converti equazioni in f_i(x,y) = 0
                                    exprs = []
                                    for eq_str in equations_list:
                                        try:
                                            if '=' in eq_str:
                                                left_str, right_str = eq_str.split('=', 1)
                                                left = sp.sympify(left_str.strip(),
                                                                  locals={var_x: x_sym, var_y: y_sym})
                                                right = sp.sympify(right_str.strip(),
                                                                   locals={var_x: x_sym, var_y: y_sym})
                                                exprs.append(sp.simplify(left - right))
                                            else:
                                                exprs.append(sp.sympify(eq_str.strip(),
                                                                        locals={var_x: x_sym, var_y: y_sym}))
                                        except Exception as e_eq:
                                            print(f"[system-plot] skip eq '{eq_str}': {e_eq}")
                                    
                                    if exprs:
                                        # Estrai soluzioni reali
                                        sols = result.get('solutions', [])
                                        all_x, all_y = [], []
                                        for sol in sols:
                                            try:
                                                if isinstance(sol, dict):
                                                    xv = sol.get(var_x)
                                                    yv = sol.get(var_y)
                                                    if xv is not None and yv is not None:
                                                        xv_c = complex(xv) if hasattr(xv, 'real') else float(xv)
                                                        yv_c = complex(yv) if hasattr(yv, 'real') else float(yv)
                                                        if abs(xv_c.imag) < 1e-9 and abs(yv_c.imag) < 1e-9:
                                                            all_x.append(xv_c.real)
                                                            all_y.append(yv_c.real)
                                            except Exception:
                                                pass
                                        
                                        # Range automatico
                                        if all_x and all_y:
                                            span_x = max(all_x) - min(all_x)
                                            span_y = max(all_y) - min(all_y)
                                            margin = max(2.0,
                                                         span_x * 0.7 if span_x > 0 else 2,
                                                         span_y * 0.7 if span_y > 0 else 2)
                                            x_min = min(all_x) - margin
                                            x_max = max(all_x) + margin
                                            y_min = min(all_y) - margin
                                            y_max = max(all_y) + margin
                                        else:
                                            x_min = a if a != -10 else -10
                                            x_max = b if b != 10 else 10
                                            y_min, y_max = x_min, x_max
                                        
                                        # Griglia
                                        n_points = 300
                                        xs = _np.linspace(x_min, x_max, n_points)
                                        ys = _np.linspace(y_min, y_max, n_points)
                                        X, Y = _np.meshgrid(xs, ys)
                                        
                                        traces = []
                                        colors = ['#3498db', '#e74c3c', '#27ae60', '#f39c12', '#9b59b6']
                                        
                                        for idx, expr in enumerate(exprs):
                                            try:
                                                f_num = sp.lambdify((x_sym, y_sym), expr, modules=['numpy'])
                                                try:
                                                    Z = f_num(X, Y)
                                                    Z = _np.asarray(Z, dtype=float)
                                                except Exception:
                                                    Z = _np.zeros_like(X)
                                                    for i in range(n_points):
                                                        for j in range(n_points):
                                                            try:
                                                                val = complex(expr.subs({x_sym: xs[j], y_sym: ys[i]}))
                                                                Z[i, j] = val.real if abs(val.imag) < 1e-6 else _np.nan
                                                            except Exception:
                                                                Z[i, j] = _np.nan
                                                
                                                traces.append({
                                                    "x": xs.tolist(),
                                                    "y": ys.tolist(),
                                                    "z": Z.tolist(),
                                                    "type": "contour",
                                                    "contours": {
                                                        "showlines": True,
                                                        "showlabels": False,
                                                        "coloring": "none",
                                                        "start": 0, "end": 0, "size": 1
                                                    },
                                                    "line": {"color": colors[idx % len(colors)], "width": 3},
                                                    "name": f"Eq {idx+1}: {sp.latex(expr)} = 0",
                                                    "showscale": False,
                                                    "hoverinfo": "skip"
                                                })
                                            except Exception as e_c:
                                                print(f"[system-plot] contour eq {idx+1}: {e_c}")
                                        
                                        # Punti soluzione
                                        if all_x and all_y:
                                            traces.append({
                                                "x": all_x, "y": all_y,
                                                "type": "scatter", "mode": "markers+text",
                                                "name": "Soluzioni",
                                                "marker": {
                                                    "color": "#e74c3c", "size": 14,
                                                    "symbol": "circle",
                                                    "line": {"color": "white", "width": 2}
                                                },
                                                "text": [f"({x:.3g}, {y:.3g})" for x, y in zip(all_x, all_y)],
                                                "textposition": "top center",
                                                "textfont": {"color": "#e74c3c", "size": 11}
                                            })
                                        
                                        plot_data = {
                                            "is_3d": False,
                                            "multi_trace": True,
                                            "traces": traces,
                                            "title": f"Sistema: {'; '.join(equations_list)}",
                                            "show_legend": True,
                                            "equal_aspect": True
                                        }
                                        print(f"[system-plot] OK: {len(traces)} tracce, {len(all_x)} soluzioni")
                            except Exception as e_plot_sys:
                                print(f"[system-plot] errore: {e_plot_sys}")
                                traceback.print_exc()
            except Exception as e_sys:
                traceback.print_exc()
                report = ErrorReporter.classify(e_sys, context={'action': 'solve_equation_system'})
                result_latex = f"\\text{{{report.reason}}}"
                response_extras['error_hint'] = report.hint
                response_extras['error_suggestion'] = report.suggestion

        # =====================================================================
        # ODE NUMERICHE
        # =====================================================================
        elif action == 'ode_first_order':
            try:
                ode_data = data.get('ode', {})
                f_str = ode_data.get('f', '0')
                y_name = ode_data.get('y_name', 'y')
                f_expr = parse_expression(f_str, complex_mode)
                x0 = float(ode_data.get('x0', 0))
                y0 = float(ode_data.get('y0', 1))
                x_end = float(ode_data.get('x_end', 5))
                h = float(ode_data.get('h', 0.05))
                method = ode_data.get('method', 'rk4')
                ode = ODE_First_Order(y_name, f_expr)
                xs, ys = ode.solve_numerical(x0, y0, x_end, h, method)
                method_name = {
                    'euler': 'Eulero', 'euler-modified': 'Eulero modificato',
                    'heun': 'Heun', 'rk4': 'Runge-Kutta 4', 'rk45': 'RK45 adattivo'
                }.get(method, method)
                result_latex = (
                    f"y' = {f_expr.to_latex()}, \\quad y({x0:g}) = {y0:g} "
                    f"\\\\[0.5em] \\text{{Metodo: {method_name}, {len(xs)} punti}}"
                )
                plot_data = {
                    "is_3d": False, "x": xs, "y_orig": ys,
                    "title": f"$y' = {f_expr.to_latex()}$, y({x0:g}) = {y0:g}"
                }
            except Exception as e:
                traceback.print_exc()
                report = ErrorReporter.classify(e, context={'action': 'ode_first_order'})
                result_latex = f"\\text{{{report.reason}}}"
                response_extras['error_hint'] = report.hint
                response_extras['error_suggestion'] = report.suggestion

        elif action == 'ode_second_order':
            try:
                ode_data = data.get('ode', {})
                a_coef = float(ode_data.get('a', 0))
                b_coef = float(ode_data.get('b', 0))
                x0 = float(ode_data.get('x0', 0))
                y0 = float(ode_data.get('y0', 1))
                y0_prime = float(ode_data.get('y0_prime', 0))
                xmin = float(ode_data.get('xmin', 0))
                xmax = float(ode_data.get('xmax', 5))
                g_str = ode_data.get('g', None)
                g_expr = parse_expression(g_str, complex_mode) if g_str else None
                ode = ODE_Second_Order_Constant(a_coef, b_coef, g_expr)
                sol_general = ode.solve_homogeneous()
                sol_cauchy = ode.solve_problem_cauchy(x0, y0, y0_prime)
                result_latex = (
                    f"y'' + {a_coef:g} y' + {b_coef:g} y = 0 "
                    f"\\\\[0.5em] \\text{{Sol. generale: }} {sol_general} "
                    f"\\\\[0.5em] \\text{{Sol. Cauchy: }} {sol_cauchy}"
                )
                xs, ys = ode.plot_solution(x0, y0, y0_prime, xmin, xmax, 500)
                plot_data = {
                    "is_3d": False, "x": xs, "y_orig": ys,
                    "title": f"$y'' + {a_coef:g}y' + {b_coef:g}y = 0$"
                }
            except Exception as e:
                traceback.print_exc()
                report = ErrorReporter.classify(e, context={'action': 'ode_second_order'})
                result_latex = f"\\text{{{report.reason}}}"
                response_extras['error_hint'] = report.hint
                response_extras['error_suggestion'] = report.suggestion

        # =====================================================================
        # ODE SIMBOLICHE
        # =====================================================================
        elif action == 'solve_ode_symbolic':
            try:
                ode_str = data.get('ode_expression', expr_raw)
                y_name = data.get('ode_y', 'y').strip() or 'y'
                x_name = data.get('ode_x', 'x').strip() or 'x'
                ics_raw = data.get('ode_ics', {})
                ics_clean = {k: v for k, v in ics_raw.items() if k and v}
                result = solve_symbolic_ode(ode_str, y_name, x_name, ics_clean if ics_clean else None)

                if not result.get('success'):
                    report = ErrorReporter.from_message(
                        result.get('error', 'sconosciuto'),
                        context={'action': 'solve_ode_symbolic'}
                    )
                    result_latex = f"\\text{{{report.reason}}}"
                    response_extras['error_hint'] = report.hint
                    response_extras['error_suggestion'] = report.suggestion
                else:
                    steps_didattici = result.get('steps', [])
                    order = result.get('order', '?')
                    classification = result.get('classification', {})
                    kind = classification.get('type', 'ODE')
                    result_latex = f"\\text{{Tipo: {kind} (ordine {order})}}"
                    if result.get('homogeneous'):
                        result_latex += " \\\\[0.3em] \\text{(omogenea)}"
                    result_latex += f"\\\\[0.5em] \\boxed{{ {result['solution_latex']} }}"
                    verification = result.get('verification')
                    if verification and verification.get('success') is True:
                        result_latex += " \\\\[0.3em] \\text{Verificata per sostituzione ✓}"
                    elif verification and verification.get('success') is False:
                        result_latex += f" \\\\[0.3em] \\text{{Verifica parziale}}"
                    if result.get('plot_data'):
                        plot_data = result['plot_data']
                    response_extras = {
                        'ode_order': order,
                        'ode_kind': kind,
                        'ode_homogeneous': result.get('homogeneous', False),
                        'ode_verified': bool(verification and verification.get('success') is True),
                    }
            except Exception as e_ode:
                traceback.print_exc()
                report = ErrorReporter.classify(e_ode, context={'action': 'solve_ode_symbolic'})
                result_latex = f"\\text{{{report.reason}}}"
                response_extras['error_hint'] = report.hint
                response_extras['error_suggestion'] = report.suggestion

        # =====================================================================
        # PDE SIMBOLICHE (SymPy)
        # =====================================================================
        elif action == 'solve_pde_symbolic':
            try:
                pde_str = data.get('pde_expression', expr_raw)
                u_name = data.get('pde_u', 'u').strip() or 'u'
                x_name = data.get('pde_x', 'x').strip() or 'x'
                y_name = data.get('pde_y', 'y').strip() or 'y'
                hint = data.get('pde_hint', None) or None
                result = solve_symbolic_pde(pde_str, u_name, x_name, y_name, hint=hint)

                if not result.get('success'):
                    error_msg = result.get('error', 'sconosciuto')
                    pde_str_lower = pde_str.lower()
                    is_classical = any(kw in pde_str_lower for kw in [
                        'laplace', 'u_xx + u_yy', 'u_tt', 'u_t',
                        'wave', 'heat', 'calore'
                    ])
                    report = ErrorReporter.from_message(error_msg, context={'action': 'solve_pde_symbolic'})
                    result_latex = f"\\text{{PDE non risolvibile simbolicamente}}"
                    result_latex += f"\\\\[0.5em] \\text{{Motivo: {report.reason}}}"
                    if is_classical or 'xx' in pde_str_lower or 'yy' in pde_str_lower or 'tt' in pde_str_lower:
                        result_latex += f"\\\\[1em] \\text{{\\textbf{{Suggerimento:}}}}"
                        result_latex += f"\\\\[0.3em] \\text{{Usa \\textbf{{PDE Numeriche}} o \\textbf{{Wolfram Engine}}}}"
                    response_extras['error_hint'] = report.hint
                    response_extras['error_suggestion'] = report.suggestion
                    if result.get('steps'):
                        steps_didattici = result['steps']
                else:
                    steps_didattici = result.get('steps', [])
                    order = result.get('order', '?')
                    classification = result.get('classification', {})
                    kind = classification.get('type', 'PDE')
                    result_latex = f"\\text{{Tipo: {kind} (ordine {order})}}"
                    if result.get('linear'):
                        result_latex += " \\\\[0.3em] \\text{(lineare)}"
                    if result.get('homogeneous'):
                        result_latex += " \\\\[0.3em] \\text{(omogenea)}"
                    if result.get('separable'):
                        result_latex += " \\\\[0.3em] \\text{(separabile)}"
                    result_latex += f"\\\\[0.5em] \\boxed{{ {result['solution_latex']} }}"
                    verification = result.get('verification')
                    if verification and verification.get('success') is True:
                        result_latex += " \\\\[0.3em] \\text{Verificata per sostituzione ✓}"
                    response_extras = {
                        'pde_order': order,
                        'pde_kind': kind,
                        'pde_linear': result.get('linear', False),
                        'pde_homogeneous': result.get('homogeneous', False),
                        'pde_verified': bool(verification and verification.get('success') is True),
                    }
            except Exception as e_pde:
                traceback.print_exc()
                report = ErrorReporter.classify(e_pde, context={'action': 'solve_pde_symbolic'})
                result_latex = f"\\text{{{report.reason}}}"
                response_extras['error_hint'] = report.hint
                response_extras['error_suggestion'] = report.suggestion

        # =====================================================================
        # PDE SIMBOLICHE VIA WOLFRAM ENGINE
        # =====================================================================
        elif action == 'solve_pde_wolfram':
            try:
                if not WOLFRAM_ENABLED:
                    result_latex = (
                        "\\text{Wolfram Engine non disponibile.} \\\\[0.5em] "
                        "\\text{Installa Wolfram Engine e wolframclient, poi riavvia il server.}"
                    )
                    steps_didattici = [
                        "\\text{Il bridge Wolfram non è stato inizializzato.}",
                        "\\text{Verifica che Wolfram Engine sia installato e attivato.}"
                    ]
                else:
                    pde_str = data.get('pde_expression', expr_raw)
                    u_name = data.get('pde_u', 'u').strip() or 'u'
                    x_name = data.get('pde_x', 'x').strip() or 'x'
                    y_name = data.get('pde_y', 'y').strip() or 'y'
                    result = solve_pde_with_wolfram(pde_str, u_name, x_name, y_name)
                    if not result.get('success'):
                        error_msg = result.get('error', '?')
                        report = ErrorReporter.from_message(error_msg, context={'action': 'solve_pde_wolfram'})
                        result_latex = f"\\text{{Errore Wolfram: {report.reason}}}"
                        response_extras['error_hint'] = report.hint
                        response_extras['error_suggestion'] = report.suggestion
                        if result.get('steps'):
                            steps_didattici = result['steps']
                    else:
                        steps_didattici = result.get('steps', [])
                        result_latex = f"\\text{{\\textbf{{Wolfram Engine}} (DSolve)}}"
                        result_latex += f"\\\\[0.5em] \\boxed{{ {result['solution_latex']} }}"
                        response_extras = {
                            'engine': 'wolfram',
                            'method': result.get('method', 'Wolfram Engine'),
                            'pde_verified': True,
                        }
            except Exception as e_wolfram:
                traceback.print_exc()
                report = ErrorReporter.classify(e_wolfram, context={'action': 'solve_pde_wolfram'})
                result_latex = f"\\text{{{report.reason}}}"
                response_extras['error_hint'] = report.hint
                response_extras['error_suggestion'] = report.suggestion

        # =====================================================================
        # PDE NUMERICHE
        # =====================================================================
        elif action == 'solve_pde_numeric':
            try:
                pde_type = data.get('pde_type', 'heat_1d')
                params = {
                    'L': float(data.get('pde_L', 1.0)),
                    'T': float(data.get('pde_T', 0.5)),
                    'nx': int(data.get('pde_nx', 50)),
                    'nt': int(data.get('pde_nt', 200)),
                    'u0': data.get('pde_u0', 'sin(pi*x/L)'),
                    'u_left': data.get('pde_u_left', '0'),
                    'u_right': data.get('pde_u_right', '0'),
                }
                if pde_type == 'heat_1d':
                    params['alpha'] = float(data.get('pde_alpha', 0.01))
                elif pde_type == 'wave_1d':
                    params['c'] = float(data.get('pde_c', 1.0))
                    params['v0'] = data.get('pde_v0', '0')
                elif pde_type == 'laplace_2d':
                    params.update({
                        'Lx': float(data.get('pde_Lx', 1.0)),
                        'Ly': float(data.get('pde_Ly', 1.0)),
                        'ny': int(data.get('pde_ny', 50)),
                        'bc_top': data.get('pde_bc_top', 'sin(pi*x/Lx)'),
                        'bc_bottom': data.get('pde_bc_bottom', '0'),
                        'bc_left': data.get('pde_bc_left', '0'),
                        'bc_right': data.get('pde_bc_right', '0'),
                        'omega': float(data.get('pde_omega', 1.5)),
                        'max_iter': int(data.get('pde_max_iter', 5000)),
                    })
                elif pde_type == 'heat_2d':
                    params.update({
                        'Lx': float(data.get('pde_Lx', 1.0)),
                        'Ly': float(data.get('pde_Ly', 1.0)),
                        'ny': int(data.get('pde_ny', 40)),
                        'alpha': float(data.get('pde_alpha', 0.1)),
                        'u0': data.get('pde_u0', 'sin(pi*x/Lx)*sin(pi*y/Ly)'),
                    })
                elif pde_type == 'transport_1d':
                    params['c'] = float(data.get('pde_c', 1.0))
                    params['u0'] = data.get('pde_u0', 'exp(-100*(x-0.3)^2)')
                result = solve_pde_numeric(pde_type, params)
                if not result.get('success'):
                    report = ErrorReporter.from_message(
                        result.get('error', 'sconosciuto'),
                        context={'action': 'solve_pde_numeric'}
                    )
                    result_latex = f"\\text{{{report.reason}}}"
                    response_extras['error_hint'] = report.hint
                    response_extras['error_suggestion'] = report.suggestion
                else:
                    method = result.get('method', '?')
                    pde_labels = {
                        'heat_1d': 'Calore 1D', 'wave_1d': 'Onde 1D',
                        'laplace_2d': 'Laplace 2D', 'heat_2d': 'Calore 2D',
                        'transport_1d': 'Trasporto 1D',
                    }
                    result_latex = f"\\text{{{pde_labels.get(pde_type, pde_type)}}}"
                    result_latex += f"\\\\[0.3em] \\text{{Metodo: {method}}}"
                    if result.get('dx'):
                        result_latex += f"\\\\[0.3em] \\Delta x = {result['dx']:.4g}"
                    if result.get('dt'):
                        result_latex += f", \\; \\Delta t = {result['dt']:.4g}"
                    if result.get('stability'):
                        result_latex += f"\\\\[0.3em] \\text{{{result['stability']}}}"
                    if result.get('converged') is not None:
                        result_latex += f"\\\\[0.3em] \\text{{Convergenza: {result['converged']} in {result['iterations']} iterazioni}}"
                    if result.get('plot_data'):
                        plot_data = result['plot_data']
                    steps_didattici = [
                        f"\\text{{Tipo PDE: {pde_labels.get(pde_type, pde_type)}}}",
                        f"\\text{{Metodo numerico: {method}}}",
                    ]
                    if result.get('stability'):
                        steps_didattici.append(f"\\text{{Stabilità: {result['stability']}}}")
            except Exception as e_pde:
                traceback.print_exc()
                report = ErrorReporter.classify(e_pde, context={'action': 'solve_pde_numeric'})
                result_latex = f"\\text{{{report.reason}}}"
                response_extras['error_hint'] = report.hint
                response_extras['error_suggestion'] = report.suggestion

        # =====================================================================
        # PDE 2D VIA WOLFRAM NDSOLVE
        # =====================================================================
        elif action == 'solve_pde_2d_wolfram':
            return jsonify({
                'success': False,
                'error': 'Endpoint deprecato. Usa /api/pde2d/start per la PDE 2D.'
            }),410
        # =====================================================================
        # INTEGRALI INDEFINITI
        # =====================================================================
        elif action == 'integrate_symbolic':
            try:
                expr_obj = parse_expression(expr_raw, complex_mode)
                result = integrator.integrate(expr_obj, var_target)

                if result.result is not None:
                    result_latex = (f"\\int {expr_obj.to_latex()} \\, d{var_target} = "
                                    f"{result.result.to_latex()} + C")
                else:
                    result_latex = (f"\\int {expr_obj.to_latex()} \\, d{var_target} = "
                                    f"{result.value} + C")

                steps_didattici = [f"\\text{{Tecnica: {result.technique}}}"] + result.steps

                try:
                    if result.result is not None:
                        x_plot = np.linspace(a, b, 400)
                        y_plot = []
                        for xv in x_plot:
                            try:
                                v = result.result.evaluate({'x': float(xv)})
                                if isinstance(v, complex):
                                    v = v.real
                                y_plot.append(float(v) if np.isfinite(v) else None)
                            except:
                                y_plot.append(None)
                        plot_data = {
                            "is_3d": False,
                            "x": x_plot.tolist(),
                            "y_orig": y_plot,
                            "title": f"$F(x) = \\int {expr_obj.to_latex()} \\, dx$"
                        }
                except:
                    pass
            except Exception as e:
                traceback.print_exc()
                report = ErrorReporter.classify(e, context={'action': 'integrate_symbolic'})
                result_latex = f"\\text{{{report.reason}}}"
                response_extras['error_hint'] = report.hint
                response_extras['error_suggestion'] = report.suggestion

        # =====================================================================
        # INTEGRALI DEFINITI
        # =====================================================================
        elif action == 'integrate_definite':
            try:
                expr_obj = parse_expression(expr_raw, complex_mode)
                a_val = float(data.get('a', 0))
                b_val = float(data.get('b', 1))
                result = integrator.integrate_definite(expr_obj, var_target, a_val, b_val)

                if result.result is not None:
                    result_latex = (
                        f"\\int_{{{a_val}}}^{{{b_val}}} {expr_obj.to_latex()} \\, d{var_target} "
                        f"= \\left[ {result.result.to_latex()} \\right]_{{{a_val}}}^{{{b_val}}} "
                        f"= {result.value:.6f}"
                    )
                else:
                    result_latex = (
                        f"\\int_{{{a_val}}}^{{{b_val}}} {expr_obj.to_latex()} \\, d{var_target} "
                        f"\\approx {result.value:.6f}"
                    )

                steps_didattici = [f"\\text{{Tecnica: {result.technique}}}"] + result.steps

                try:
                    x_plot = np.linspace(a_val, b_val, 400)
                    y_plot = []
                    for xv in x_plot:
                        try:
                            v = expr_obj.evaluate({'x': float(xv)})
                            if isinstance(v, complex):
                                v = v.real
                            y_plot.append(float(v) if np.isfinite(v) else None)
                        except:
                            y_plot.append(None)
                    plot_data = {
                        "is_3d": False,
                        "x": x_plot.tolist(),
                        "y_orig": y_plot,
                        "title": (f"$\\int_{{{a_val}}}^{{{b_val}}} {expr_obj.to_latex()} \\, dx "
                                  f"= {result.value:.4f}$")
                    }
                except:
                    pass
            except Exception as e:
                traceback.print_exc()
                report = ErrorReporter.classify(e, context={'action': 'integrate_definite'})
                result_latex = f"\\text{{{report.reason}}}"
                response_extras['error_hint'] = report.hint
                response_extras['error_suggestion'] = report.suggestion

        # =====================================================================
        # DERIVATE
        # =====================================================================
        elif action in ['derivative', 'derivative_n']:
            try:
                expr_obj = parse_expression(expr_raw, complex_mode)
                var_input = var_target
                order = min(order_val, 5)

                if order > 5:
                    result_latex = "\\text{Ordine massimo consentito: 5}"
                else:
                    res_obj = expr_obj
                    for i in range(order):
                        res_obj = res_obj.diff(var_input)
                        steps_didattici.append(f"Derivata {i+1}° ordine rispetto a {var_input}")
                    try:
                        res_obj_simplified = deep_simplify(res_obj)
                    except RecursionError:
                        res_obj_simplified = res_obj

                    if order == 1:
                        result_latex = "\\frac{d}{d" + var_input + "} " + expr_obj.to_latex() + " = " + res_obj_simplified.to_latex()
                    else:
                        result_latex = "\\frac{d^{" + str(order) + "}}{d" + var_input + "^{" + str(order) + "}} " + expr_obj.to_latex() + " = " + res_obj_simplified.to_latex()

                    try:
                        x_plot = np.linspace(a, b, 400)
                        y_plot = []
                        for xv in x_plot:
                            try:
                                v = res_obj_simplified.evaluate({'x': float(xv)})
                                if isinstance(v, complex):
                                    v = v.real
                                y_plot.append(float(v) if np.isfinite(v) else None)
                            except:
                                y_plot.append(None)
                        plot_data = {
                            "is_3d": False,
                            "x": x_plot.tolist(),
                            "y_orig": y_plot,
                            "title": f"$f'({var_input}) = {res_obj_simplified.to_latex()}$"
                        }
                    except:
                        pass
            except Exception as e:
                traceback.print_exc()
                report = ErrorReporter.classify(e, context={'action': 'derivative'})
                result_latex = f"\\text{{{report.reason}}}"
                response_extras['error_hint'] = report.hint
                response_extras['error_suggestion'] = report.suggestion

    
        # =====================================================================
        # LIMITI
        # =====================================================================
        elif action == 'limit':
            try:
                expr_obj = parse_expression(expr_raw, complex_mode)
                side = (data.get('limit_side') or 'both').strip().lower()
                if side not in ('both', 'left', 'right'):
                    side = 'both'

                limit_res = calculate_limit(expr_obj, var_target, x0_val, side=side)
                # gestione stringhe speciali: "inf", "-inf", "pi", "e"
                if isinstance(x0_raw, str):
                    s = x0_raw.strip().lower()
                    if s in ('inf', '+inf', 'oo', 'infinity', '+infinity'):
                        x0_val = math.inf
                    elif s in ('-inf', '-oo', '-infinity'):
                        x0_val = -math.inf
                    elif s == 'pi':
                        x0_val = math.pi
                    elif s == 'e':
                        x0_val = math.e
                    else:
                        try:
                            x0_val = float(s)
                        except ValueError:
                            raise ValueError(f"Punto non valido: {x0_raw}")
                else:
                    x0_val = float(x0_raw) if x0_raw not in (None, '') else 0.0

                # --- lato ---
                side = data.get('limit_side', 'both').strip().lower()
                if side not in ('both', 'left', 'right'):
                    side = 'both'

                # --- calcolo ---
                limit_res = calculate_limit(expr_obj, var_target, x0_val, side=side)

                # --- formattazione LaTeX ---
                # notazione del limite
                side_suffix = ''
                if side == 'left':
                    side_suffix = '^-'
                elif side == 'right':
                    side_suffix = '^+'

                # punto in LaTeX
                if math.isinf(x0_val):
                    point_latex = r'+\infty' if x0_val > 0 else r'-\infty'
                elif x0_val == math.pi:
                    point_latex = r'\pi'
                elif x0_val == math.e:
                    point_latex = 'e'
                else:
                    point_latex = f"{x0_val:g}"

                # valore del limite
                if isinstance(limit_res, (int, float)):
                    # numero
                    if abs(limit_res - round(limit_res)) < 1e-9:
                        res_latex = str(int(round(limit_res)))
                    else:
                        res_latex = f"{limit_res:.6g}"
                    result_latex = (
                        f"\\lim_{{{var_target} \\to {point_latex}{side_suffix}}} "
                        f"{expr_obj.to_latex()} = {res_latex}"
                    )
                else:
                    # stringa simbolica
                    str_res = str(limit_res)
                    if str_res == '∞':
                        result_latex = (
                            f"\\lim_{{{var_target} \\to {point_latex}{side_suffix}}} "
                            f"{expr_obj.to_latex()} = +\\infty"
                        )
                    elif str_res == '-∞':
                        result_latex = (
                            f"\\lim_{{{var_target} \\to {point_latex}{side_suffix}}} "
                            f"{expr_obj.to_latex()} = -\\infty"
                        )
                    elif 'Indefinito' in str_res:
                        result_latex = (
                            f"\\lim_{{{var_target} \\to {point_latex}}} "
                            f"{expr_obj.to_latex()} = \\text{{Non esiste (asintoto verticale)}}"
                        )
                    elif 'Non esistente' in str_res:
                        result_latex = (
                            f"\\lim_{{{var_target} \\to {point_latex}}} "
                            f"{expr_obj.to_latex()} = \\text{{Non esiste}}"
                        )
                    elif 'Errore' in str_res:
                        result_latex = (
                            f"\\lim_{{{var_target} \\to {point_latex}}} "
                            f"{expr_obj.to_latex()} = \\text{{Errore nel calcolo}}"
                        )
                    else:
                        result_latex = (
                            f"\\lim_{{{var_target} \\to {point_latex}{side_suffix}}} "
                            f"{expr_obj.to_latex()} = \\text{{{str_res}}}"
                        )

                # steps didattici
                steps_didattici = [
                    f"\\text{{Limite per }} {var_target} \\to {point_latex}"
                    + (f" \\text{{ dal lato {'sinistro' if side == 'left' else 'destro'}}}"
                       if side != 'both' else ""),
                    f"\\text{{Espressione: }} {expr_obj.to_latex()}",
                ]
                if isinstance(limit_res, (int, float)):
                    steps_didattici.append(
                        f"\\text{{Risultato numerico: }} {limit_res:.10g}"
                    )
                else:
                    steps_didattici.append(
                        f"\\text{{Risultato simbolico: }} {str(limit_res)}"
                    )

                # opzionalmente: grafico intorno a x0 (se finito)
                try:
                    if math.isfinite(x0_val):
                        # range adattivo intorno a x0
                        span = max(2.0, abs(x0_val) * 0.5 if x0_val != 0 else 2.0)
                        x_plot = np.linspace(x0_val - span, x0_val + span, 600)
                        y_plot = []
                        for xv in x_plot:
                            try:
                                v = expr_obj.evaluate({'x': float(xv)})
                                if isinstance(v, complex):
                                    v = v.real
                                if np.isfinite(v) and abs(v) < 1e8:
                                    y_plot.append(float(v))
                                else:
                                    y_plot.append(None)
                            except Exception:
                                y_plot.append(None)

                        traces = [{
                            "x": x_plot.tolist(),
                            "y": y_plot,
                            "type": "scatter",
                            "mode": "lines",
                            "name": f"f({var_target})",
                            "line": {"color": "#3498db", "width": 2.5}
                        }]

                        # linea verticale x = x0
                        traces.append({
                            "x": [x0_val, x0_val],
                            "y": [-1e6, 1e6],
                            "type": "scatter",
                            "mode": "lines",
                            "name": f"x = {x0_val:g}",
                            "line": {"color": "#94a3b8", "width": 1, "dash": "dash"}
                        })

                        # punto del limite (se finito)
                        if isinstance(limit_res, (int, float)) and np.isfinite(limit_res):
                            traces.append({
                                "x": [x0_val],
                                "y": [limit_res],
                                "type": "scatter",
                                "mode": "markers+text",
                                "name": "Limite",
                                "marker": {"color": "#e74c3c", "size": 12, "symbol": "circle"},
                                "text": [f"({x0_val:g}, {limit_res:g})"],
                                "textposition": "top center"
                            })

                        plot_data = {
                            "is_3d": False,
                            "x": x_plot.tolist(),
                            "y_orig": y_plot,
                            "title": f"$\\lim_{{{var_target} \\to {point_latex}}} {expr_obj.to_latex()}$",
                            "traces": traces,
                            "multi_trace": True,
                            "show_legend": True,
                            "equal_aspect": False
                        }
                except Exception as e_plot:
                    print(f"[limit] errore plot: {e_plot}")

            except Exception as e:
                traceback.print_exc()
                report = ErrorReporter.classify(e, context={'action': 'limit'})
                result_latex = f"\\text{{{report.reason}}}"
                response_extras['error_hint'] = report.hint
                response_extras['error_suggestion'] = report.suggestion

        # =====================================================================
        # SEMPLIFICAZIONE
        # =====================================================================
        elif action == 'simplify':
            try:
                expr_obj = parse_expression(expr_raw, complex_mode)
                simplified = deep_simplify(expr_obj)
                result_latex = "f(" + var_target + ") = " + simplified.to_latex()

                x_plot = np.linspace(a, b, 500)
                y_plot = []
                for xv in x_plot:
                    try:
                        v = simplified.evaluate({'x': float(xv)})
                        if isinstance(v, complex):
                            v = v.real
                        y_plot.append(float(v) if np.isfinite(v) else None)
                    except:
                        y_plot.append(None)

                plot_data = {
                    "is_3d": False,
                    "x": x_plot.tolist(),
                    "y_orig": y_plot,
                    "title": f"$f({var_target}) = {simplified.to_latex()}$"
                }
            except Exception as e:
                traceback.print_exc()
                report = ErrorReporter.classify(e, context={'action': 'simplify'})
                result_latex = f"\\text{{{report.reason}}}"
                response_extras['error_hint'] = report.hint
                response_extras['error_suggestion'] = report.suggestion

        # =====================================================================
        # VALUTAZIONE NUMERICA
        # =====================================================================
        elif action == 'evaluate':
            try:
                expr_obj = parse_expression(expr_raw, complex_mode)
                x_val = data.get('x_val', 0)
                if complex_mode and isinstance(x_val, str) and 'i' in x_val:
                    x_val = parse_complex_number(x_val)
                if not isinstance(x_val, complex):
                    x_val = _parse_numeric_input(x_val)
                
                result_num = expr_obj.evaluate({'x': x_val})
                
                if isinstance(result_num, complex):
                    result_latex = "f(" + format_complex_result(x_val) + ") = " + format_complex_result(result_num)
                else:
                    result_latex = "f(" + str(x_val) + ") = " + f"{result_num:.6f}"
                
                # ── GRAFICO ──
                try:
                    # Range automatico attorno a x_val
                    span = max(4.0, abs(x_val) * 2.0 if x_val != 0 else 4.0)
                    x_min = x_val - span
                    x_max = x_val + span
                    
                    # Se ci sono range personalizzati, usali
                    if a is not None and b is not None and a != -10 and b != 10:
                        x_min, x_max = a, b
                    
                    x_plot = np.linspace(x_min, x_max, 400)
                    y_plot = []
                    for xv in x_plot:
                        try:
                            v = expr_obj.evaluate({'x': float(xv)})
                            if isinstance(v, complex):
                                v = v.real
                            if np.isfinite(v) and abs(v) < 1e6:
                                y_plot.append(float(v))
                            else:
                                y_plot.append(None)
                        except Exception:
                            y_plot.append(None)
                    
                    traces = [{
                        "x": x_plot.tolist(),
                        "y": y_plot,
                        "type": "scatter",
                        "mode": "lines",
                        "name": f"f({var_target})",
                        "line": {"color": "#3498db", "width": 2.5}
                    }]
                    
                    # Punto di valutazione
                    y_val = result_num.real if isinstance(result_num, complex) else result_num
                    if np.isfinite(y_val):
                        traces.append({
                            "x": [x_val],
                            "y": [y_val],
                            "type": "scatter",
                            "mode": "markers+text",
                            "name": f"f({x_val:g})",
                            "marker": {"color": "#e74c3c", "size": 12, "symbol": "circle"},
                            "text": [f"({x_val:g}, {y_val:.4g})"],
                            "textposition": "top center"
                        })
                    
                    plot_data = {
                        "is_3d": False,
                        "x": x_plot.tolist(),
                        "y_orig": y_plot,
                        "title": f"$f({var_target}) = {expr_obj.to_latex()}$",
                        "traces": traces,
                        "multi_trace": True,
                        "show_legend": True,
                        "equal_aspect": data.get('equal_aspect', False)
                    }
                except Exception as e_plot:
                    print(f"[evaluate] errore plot: {e_plot}")
                    plot_data = {"is_3d": False}
                    
            except Exception as e:
                traceback.print_exc()
                report = ErrorReporter.classify(e, context={'action': 'evaluate'})
                result_latex = f"\\text{{{report.reason}}}"
                response_extras['error_hint'] = report.hint
                response_extras['error_suggestion'] = report.suggestion

        # =====================================================================
        # RISOLUTORE EQUAZIONI
        # =====================================================================
        elif action == 'solve_equation':
            try:
                var_name = data.get('eq_var', var_target or 'x').strip() or 'x'
                use_general_solver = (
                    '=' in expr_raw
                    or any(kw in expr_raw for kw in [
                        'sqrt', 'abs', 'exp', 'log', 'ln(',
                        'sin', 'cos', 'tan', 'sec', 'csc', 'cot',
                        'sinh', 'cosh', 'tanh',
                        'cbrt', 'root('
                    ])
                )

                if use_general_solver:
                    result = solve_equation(expr_raw, var_name)
                    if not result.get('success'):
                        report = ErrorReporter.from_message(
                            result.get('error', 'sconosciuto'),
                            context={'action': 'solve_equation'}
                        )
                        result_latex = f"\\text{{{report.reason}}}"
                        response_extras['error_hint'] = report.hint
                        response_extras['error_suggestion'] = report.suggestion
                    else:
                        kind = result.get('kind', 'unknown')
                        kind_labels = {
                            'polynomial': 'Polinomiale',
                            'rational': 'Razionale fratta',
                            'radical': 'Irrazionale',
                            'absolute': 'Valore assoluto',
                            'exponential': 'Esponenziale',
                            'logarithmic': 'Logaritmica',
                            'trigonometric': 'Trigonometrica',
                            'hyperbolic': 'Iperbolica',
                            'generic': 'Generica'
                        }
                        kind_label = kind_labels.get(kind, kind.capitalize())
                        result_latex = f"\\text{{Tipo: {kind_label}}}"
                        result_latex += f"\\\\[0.5em] \\text{{Metodo: {result.get('method', '?')}}}"
                        roots_latex = result.get('roots_latex', [])
                        if roots_latex:
                            result_latex += f"\\\\[0.5em]"
                            for i, r in enumerate(roots_latex, 1):
                                result_latex += f"x_{{{i}}} = {r}"
                                if i < len(roots_latex):
                                    result_latex += " \\quad "
                        else:
                            result_latex += f"\\\\[0.5em] \\text{{Nessuna soluzione reale}}"
                        is_periodic = result.get('periodic', False)
                        if is_periodic:
                            result_latex += f"\\\\[0.5em] \\text{{(soluzioni periodiche, }} k \\in \\mathbb{{Z}}\\text{{)}}"
                            response_extras['periodic'] = True
                        steps_didattici = result.get('steps', [])
                        excluded = result.get('excluded', [])
                        if excluded:
                            steps_didattici.append(
                                f"\\text{{Radici escluse (dominio): {', '.join(excluded)}}}"
                            )
                        try:
                            x_sym = sp.Symbol(var_name, real=True)
                            if '=' in expr_raw:
                                parts = expr_raw.split('=', 1)
                                left = sp.sympify(parts[0].strip(), locals={var_name: x_sym})
                                right = sp.sympify(parts[1].strip(), locals={var_name: x_sym})
                                f_expr = sp.simplify(left - right)
                            else:
                                f_expr = sp.sympify(expr_raw, locals={var_name: x_sym})
                            x_plot = np.linspace(a, b, 800)
                            y_plot = _eval_expr_grid(f_expr, x_sym, x_plot)
                            traces = [{
                                "x": x_plot.tolist(),
                                "y": y_plot,
                                "type": "scatter",
                                "mode": "lines",
                                "name": f"f({var_name})",
                                "line": {"color": "#3498db", "width": 2.5}
                            }]
                            traces.append({
                                "x": [float(x_plot[0]), float(x_plot[-1])],
                                "y": [0, 0],
                                "type": "scatter",
                                "mode": "lines",
                                "name": "y = 0",
                                "line": {"color": "#94a3b8", "width": 1, "dash": "dash"}
                            })
                            root_x = []
                            for r in result.get('roots', []):
                                try:
                                    rv = complex(r)
                                    if abs(rv.imag) < 1e-9 and a <= rv.real <= b:
                                        root_x.append(rv.real)
                                except Exception:
                                    pass
                            if root_x:
                                traces.append({
                                    "x": root_x,
                                    "y": [0] * len(root_x),
                                    "type": "scatter",
                                    "mode": "markers+text",
                                    "name": "Radici",
                                    "marker": {"color": "#e74c3c", "size": 12, "symbol": "x"},
                                    "text": [f"x={r:.3g}" for r in root_x],
                                    "textposition": "top center"
                                })
                            plot_data = {
                                "is_3d": False,
                                "x": x_plot.tolist(),
                                "y_orig": y_plot,
                                "title": f"$f({var_name}) = {sp.latex(f_expr)}$",
                                "traces": traces,
                                "multi_trace": True,
                                "show_legend": True,
                                "equal_aspect": True
                            }
                        except Exception as e_plot:
                            print(f"Errore plot equazione: {e_plot}")
                else:
                    coeffs = data.get('coefficients', None)
                    if not coeffs:
                        expr_clean = expr_raw.replace(' ', '').replace('=0', '').replace('= 0', '')
                        coeffs = parse_polynomial_string(expr_clean)
                    if not coeffs or len(coeffs) < 2:
                        raise ValueError("Polinomio non valido: servono almeno 2 coefficienti")
                    result = solve_polynomial(coeffs)
                    degree = result['degree']
                    roots = result['roots']
                    roots_latex = result['roots_latex']
                    eq_terms = []
                    for i, c in enumerate(coeffs):
                        deg = len(coeffs) - 1 - i
                        if abs(c) < 1e-15:
                            continue
                        if deg == 0:
                            eq_terms.append(f"{c:.6g}")
                        elif deg == 1:
                            if abs(c - 1) < 1e-15:
                                eq_terms.append("x")
                            elif abs(c + 1) < 1e-15:
                                eq_terms.append("-x")
                            else:
                                eq_terms.append(f"{c:.6g}x")
                        else:
                            if abs(c - 1) < 1e-15:
                                eq_terms.append(f"x^{{{deg}}}")
                            elif abs(c + 1) < 1e-15:
                                eq_terms.append(f"-x^{{{deg}}}")
                            else:
                                eq_terms.append(f"{c:.6g}x^{{{deg}}}")
                    eq_str = " + ".join(eq_terms).replace("+ -", "- ")
                    result_latex = f"\\text{{Equazione di grado {degree}: }} {eq_str} = 0"
                    result_latex += f"\\\\[0.5em] \\text{{Metodo: {result['method']}}}"
                    result_latex += f"\\\\[0.5em] \\text{{Radici reali: {result['real_count']}, complesse: {result['complex_count']}}}"
                    result_latex += "\\\\[0.5em]"
                    for i, r_latex in enumerate(roots_latex, 1):
                        result_latex += f"x_{{{i}}} = {r_latex}"
                        if i < len(roots_latex):
                            result_latex += " \\quad "
                    steps_didattici = result.get('steps', [])
                    try:
                        x_plot = np.linspace(a, b, 800)
                        y_plot = []
                        for xv in x_plot:
                            val = 0.0
                            for c in coeffs:
                                val = val * xv + c
                            y_plot.append(float(val) if np.isfinite(val) else None)
                        real_roots = [r for r in roots if abs(r.imag) < 1e-9]
                        root_traces = []
                        if real_roots:
                            root_traces.append({
                                "x": [r.real for r in real_roots],
                                "y": [0.0 for _ in real_roots],
                                "type": "scatter",
                                "mode": "markers",
                                "name": "Radici reali",
                                "marker": {"color": "#e74c3c", "size": 12, "symbol": "x"}
                            })
                        traces = [{
                            "x": x_plot.tolist(),
                            "y": y_plot,
                            "type": "scatter",
                            "mode": "lines",
                            "name": f"P(x)",
                            "line": {"color": "#3498db", "width": 2.5}
                        }] + root_traces
                        plot_data = {
                            "is_3d": False,
                            "x": x_plot.tolist(),
                            "y_orig": y_plot,
                            "title": f"$P(x) = {eq_str}$",
                            "traces": traces,
                            "multi_trace": True,
                            "show_legend": True,
                            "equal_aspect": True
                        }
                    except Exception as e_plot:
                        print(f"Errore plot equazione: {e_plot}")
            except Exception as e_eq:
                traceback.print_exc()
                report = ErrorReporter.classify(e_eq, context={'action': 'solve_equation'})
                result_latex = f"\\text{{{report.reason}}}"
                response_extras['error_hint'] = report.hint
                response_extras['error_suggestion'] = report.suggestion

        # =====================================================================
        # DISEQUAZIONI
        # =====================================================================
        elif action == 'solve_inequality':
            try:
                ineq_kind = data.get('ineq_kind', 'lt')
                ineq_var = data.get('ineq_var', 'x').strip() or 'x'
                if ineq_kind == 'auto':
                    result = solve_inequality_from_string(expr_raw, ineq_var)
                else:
                    result = solve_inequality(expr_raw, ineq_var, ineq_kind)
                if not result.get('success'):
                    report = ErrorReporter.from_message(
                        result.get('error', 'sconosciuto'),
                        context={'action': 'solve_inequality'}
                    )
                    result_latex = f"\\text{{{report.reason}}}"
                    response_extras['error_hint'] = report.hint
                    response_extras['error_suggestion'] = report.suggestion
                else:
                    result_latex = result['result']
                    steps_didattici = result.get('steps', [])
                    response_extras = {
                        'periodic': result.get('periodic', False),
                        'method': result.get('method', ''),
                        'intervals_text': result.get('intervals_text', '')
                    }
                    try:
                        x_sym = sp.Symbol(ineq_var, real=True)
                        f_expr = sp.sympify(expr_raw, locals={ineq_var: x_sym})
                        x_plot = np.linspace(a, b, 800)
                        y_list = _eval_expr_grid(f_expr, x_sym, x_plot)
                        y_arr = np.array([v if v is not None else np.nan for v in y_list], dtype=float)
                        op_map = {
                            'lt': lambda v: v < 0, 'le': lambda v: v <= 0,
                            'gt': lambda v: v > 0, 'ge': lambda v: v >= 0,
                            'ne': lambda v: v != 0, 'eq': lambda v: v == 0,
                        }
                        mask_func = op_map.get(ineq_kind, lambda v: v < 0)
                        with np.errstate(invalid='ignore'):
                            mask = mask_func(y_arr)
                        mask = np.where(np.isfinite(y_arr), mask, False)
                        traces = [{
                            "x": x_plot.tolist(),
                            "y": y_list,
                            "type": "scatter",
                            "mode": "lines",
                            "name": f"f({ineq_var})",
                            "line": {"color": "#ec4899", "width": 2.5}
                        }]
                        sol_x = x_plot[mask].tolist()
                        sol_y = y_arr[mask].tolist()
                        if sol_x:
                            traces.append({
                                "x": sol_x,
                                "y": [float(v) for v in sol_y],
                                "type": "scatter",
                                "mode": "markers",
                                "name": "Soluzione",
                                "marker": {
                                    "color": "rgba(34, 197, 94, 0.5)",
                                    "size": 6,
                                    "symbol": "square"
                                }
                            })
                        traces.append({
                            "x": [float(x_plot[0]), float(x_plot[-1])],
                            "y": [0, 0],
                            "type": "scatter",
                            "mode": "lines",
                            "name": "y = 0",
                            "line": {"color": "#94a3b8", "width": 1, "dash": "dash"}
                        })
                        cp_real = _real_critical_points(f_expr, x_sym, a, b)
                        if cp_real:
                            cp_y = []
                            for cp in cp_real:
                                try:
                                    cp_y.append(float(f_expr.subs(x_sym, cp)))
                                except Exception:
                                    cp_y.append(0)
                            traces.append({
                                "x": cp_real,
                                "y": cp_y,
                                "type": "scatter",
                                "mode": "markers+text",
                                "name": "Zeri",
                                "marker": {"color": "#ef4444", "size": 10, "symbol": "x"},
                                "text": [f"x={c:.3g}" for c in cp_real],
                                "textposition": "top center",
                                "textfont": {"size": 10, "color": "#ef4444"}
                            })
                        plot_data = {
                            "is_3d": False,
                            "x": x_plot.tolist(),
                            "y_orig": y_list,
                            "title": f"$f({ineq_var}) = {sp.latex(f_expr)}$",
                            "traces": traces,
                            "multi_trace": True,
                            "show_legend": True,
                            "equal_aspect": True
                        }
                    except Exception as e_plot:
                        print(f"Errore plot disequazione: {e_plot}")
                        traceback.print_exc()
            except Exception as e_ineq:
                traceback.print_exc()
                report = ErrorReporter.classify(e_ineq, context={'action': 'solve_inequality'})
                result_latex = f"\\text{{{report.reason}}}"
                response_extras['error_hint'] = report.hint
                response_extras['error_suggestion'] = report.suggestion

        # =====================================================================
        # ANALISI COMPLETA DI DISEQUAZIONE
        # =====================================================================
        elif action == 'analyze_inequality':
            try:
                ineq_var = data.get('ineq_var', 'x').strip() or 'x'
                result = analyze_inequality(expr_raw, ineq_var)
                if not result.get('success'):
                    report = ErrorReporter.from_message(
                        result.get('error', 'sconosciuto'),
                        context={'action': 'analyze_inequality'}
                    )
                    result_latex = f"\\text{{{report.reason}}}"
                    response_extras['error_hint'] = report.hint
                    response_extras['error_suggestion'] = report.suggestion
                else:
                    x_sym = sp.Symbol(ineq_var, real=True)
                    try:
                        f_expr = sp.sympify(expr_raw, locals={ineq_var: x_sym})
                        f_latex = sp.latex(f_expr)
                    except Exception:
                        f_latex = expr_raw
                    rows = []
                    any_periodic = False
                    for kind in ['lt', 'le', 'gt', 'ge']:
                        r = result['results'].get(kind, {})
                        symbol = {'lt': '<', 'le': '\\leq', 'gt': '>', 'ge': '\\geq'}[kind]
                        if r.get('success'):
                            if r.get('periodic'):
                                any_periodic = True
                                badge = " \\;\\text{(periodica, } k \\in \\mathbb{Z}\\text{)}"
                            else:
                                badge = ""
                            rows.append(
                                f"f({ineq_var}) {symbol} 0 "
                                f"\\;\\Rightarrow\\; {ineq_var} \\in {r['intervals_latex']}{badge}"
                            )
                        else:
                            rows.append(
                                f"f({ineq_var}) {symbol} 0 "
                                f"\\;\\Rightarrow\\; \\text{{non risolvibile}}"
                            )
                    result_latex = f"\\text{{Studio del segno di }} f({ineq_var}) = {f_latex}"
                    result_latex += "\\\\[0.5em]"
                    for row in rows:
                        result_latex += row + " \\\\[0.3em] "
                    steps_didattici = [f"\\text{{Studio del segno di }} f({ineq_var})"]
                    for kind in ['lt', 'le', 'gt', 'ge']:
                        r = result['results'].get(kind, {})
                        if r.get('success'):
                            symbol = {'lt': '<', 'le': '≤', 'gt': '>', 'ge': '≥'}[kind]
                            steps_didattici.append(f"\\textbf{{Caso }} f {symbol} 0")
                            steps_didattici.extend(r.get('steps', []))
                    response_extras = {
                        'periodic': any_periodic,
                        'method': 'analisi_multipla'
                    }
                    try:
                        x_plot = np.linspace(a, b, 800)
                        y_list = _eval_expr_grid(f_expr, x_sym, x_plot)
                        traces = [{
                            "x": x_plot.tolist(),
                            "y": y_list,
                            "type": "scatter",
                            "mode": "lines",
                            "name": f"f({ineq_var})",
                            "line": {"color": "#8b5cf6", "width": 2.5}
                        }]
                        traces.append({
                            "x": [float(x_plot[0]), float(x_plot[-1])],
                            "y": [0, 0],
                            "type": "scatter",
                            "mode": "lines",
                            "name": "y = 0",
                            "line": {"color": "#94a3b8", "width": 1, "dash": "dash"}
                        })
                        cp_real = _real_critical_points(f_expr, x_sym, a, b)
                        if cp_real:
                            cp_y = []
                            for cp in cp_real:
                                try:
                                    cp_y.append(float(f_expr.subs(x_sym, cp)))
                                except Exception:
                                    cp_y.append(0)
                            traces.append({
                                "x": cp_real,
                                "y": cp_y,
                                "type": "scatter",
                                "mode": "markers+text",
                                "name": "Zeri",
                                "marker": {"color": "#ef4444", "size": 10, "symbol": "x"},
                                "text": [f"x={c:.3g}" for c in cp_real],
                                "textposition": "top center"
                            })
                        plot_data = {
                            "is_3d": False,
                            "x": x_plot.tolist(),
                            "y_orig": y_list,
                            "title": f"$f({ineq_var}) = {f_latex}$",
                            "traces": traces,
                            "multi_trace": True,
                            "show_legend": True,
                            "equal_aspect": False
                        }
                    except Exception as e_plot:
                        print(f"Errore plot analisi disequazione: {e_plot}")
                        traceback.print_exc()
            except Exception as e_ai:
                traceback.print_exc()
                report = ErrorReporter.classify(e_ai, context={'action': 'analyze_inequality'})
                result_latex = f"\\text{{{report.reason}}}"
                response_extras['error_hint'] = report.hint
                response_extras['error_suggestion'] = report.suggestion

        # =====================================================================
        # TRASFORMATA DI LAPLACE
        # =====================================================================
        elif action == 'laplace':
            try:
                t_var = data.get('laplace_t_var', 't')
                s_var = data.get('laplace_s_var', 's')
                mode = data.get('laplace_mode', 'forward')
                if mode == 'inverse':
                    result = inverse_laplace_transform(expr_raw, s_var, t_var)
                else:
                    result = laplace_transform(expr_raw, t_var, s_var)
                if result.get('success'):
                    result_latex = result['result']
                    steps_didattici = result.get('steps', [])
                    try:
                        s_sym = sp.Symbol(s_var, complex=True)
                        t_sym = sp.Symbol(t_var, positive=True)
                        if mode == 'inverse':
                            f_expr = sp.sympify(result['result_raw'], locals={t_var: t_sym})
                            x_plot = np.linspace(0.001, b if b > 0 else 10, 400)
                            y_plot = _eval_expr_grid(f_expr, t_sym, x_plot)
                            plot_data = {
                                "is_3d": False,
                                "x": x_plot.tolist(),
                                "y_orig": y_plot,
                                "title": f"$f({t_var}) = {result['result_latex_short']}$"
                            }
                        else:
                            F_expr = sp.sympify(result['result_raw'], locals={s_var: s_sym})
                            s_plot = np.linspace(-10, 10, 400)
                            y_plot = _eval_expr_grid(F_expr, s_sym, s_plot)
                            plot_data = {
                                "is_3d": False,
                                "x": s_plot.tolist(),
                                "y_orig": y_plot,
                                "title": f"$F({s_var}) = {result['result_latex_short']}$"
                            }
                    except Exception as e_plot:
                        print(f"Errore plot Laplace: {e_plot}")
                else:
                    report = ErrorReporter.from_message(
                        result.get('error', 'sconosciuto'),
                        context={'action': 'laplace'}
                    )
                    result_latex = f"\\text{{{report.reason}}}"
                    response_extras['error_hint'] = report.hint
                    response_extras['error_suggestion'] = report.suggestion
            except Exception as e_lap:
                traceback.print_exc()
                report = ErrorReporter.classify(e_lap, context={'action': 'laplace'})
                result_latex = f"\\text{{{report.reason}}}"
                response_extras['error_hint'] = report.hint
                response_extras['error_suggestion'] = report.suggestion

        # =====================================================================
        # TRASFORMATA DI FOURIER
        # =====================================================================
        elif action == 'fourier':
            try:
                x_var = data.get('fourier_x_var', 'x')
                k_var = data.get('fourier_k_var', 'k')
                result = fourier_transform(expr_raw, x_var, k_var)
                if result.get('success'):
                    result_latex = result['result']
                    steps_didattici = result.get('steps', [])
                else:
                    report = ErrorReporter.from_message(
                        result.get('error', 'sconosciuto'),
                        context={'action': 'fourier'}
                    )
                    result_latex = f"\\text{{{report.reason}}}"
                    response_extras['error_hint'] = report.hint
                    response_extras['error_suggestion'] = report.suggestion
            except Exception as e_f:
                traceback.print_exc()
                report = ErrorReporter.classify(e_f, context={'action': 'fourier'})
                result_latex = f"\\text{{{report.reason}}}"
                response_extras['error_hint'] = report.hint
                response_extras['error_suggestion'] = report.suggestion

        # =====================================================================
        # TRASFORMATA Z
        # =====================================================================
        elif action == 'z_transform':
            try:
                n_var = data.get('z_n_var', 'n')
                z_var = data.get('z_z_var', 'z')
                result = z_transform(expr_raw, n_var, z_var)
                if result.get('success'):
                    result_latex = result['result']
                    steps_didattici = result.get('steps', [])
                else:
                    report = ErrorReporter.from_message(
                        result.get('error', 'sconosciuto'),
                        context={'action': 'z_transform'}
                    )
                    result_latex = f"\\text{{{report.reason}}}"
                    response_extras['error_hint'] = report.hint
                    response_extras['error_suggestion'] = report.suggestion
            except Exception as e_z:
                traceback.print_exc()
                report = ErrorReporter.classify(e_z, context={'action': 'z_transform'})
                result_latex = f"\\text{{{report.reason}}}"
                response_extras['error_hint'] = report.hint
                response_extras['error_suggestion'] = report.suggestion

        # =====================================================================
        # CONICHE
        # =====================================================================
        elif action == 'analyze_conic':
            try:
                result = analyze_conic(expr_raw)
                result_latex = ""
                steps_didattici = []
                plot_data = {"is_3d": False}
                if result.get('success'):
                    conic_type = result.get('type', 'sconosciuta')

                    def fmt(v):
                        try:
                            if isinstance(v, (int, float)):
                                if abs(v - round(v)) < 1e-9:
                                    return str(int(round(v)))
                                return f"{v:.4g}"
                            return str(v)
                        except:
                            return str(v)

                    result_latex = f"\\text{{Tipo: {conic_type.capitalize()}}}"
                    if conic_type == 'circonferenza':
                        cx, cy = result.get('center', (0, 0))
                        r = result.get('radius', 0)
                        result_latex += f"\\\\[0.5em] \\text{{Centro: }} C = ({fmt(cx)}, {fmt(cy)})"
                        result_latex += f"\\\\[0.3em] \\text{{Raggio: }} r = {fmt(r)}"
                        result_latex += f"\\\\[0.3em] \\text{{Equazione: }} {result.get('canonical', '')}"
                    elif conic_type == 'ellisse':
                        cx, cy = result.get('center', (0, 0))
                        a_val = result.get('a', 0)
                        b_val = result.get('b', 0)
                        e = result.get('eccentricity', 0)
                        foci = result.get('foci', [(0, 0), (0, 0)])
                        f1, f2 = foci[0], foci[1] if len(foci) > 1 else (0, 0)
                        result_latex += f"\\\\[0.5em] \\text{{Centro: }} C = ({fmt(cx)}, {fmt(cy)})"
                        result_latex += f"\\\\[0.3em] \\text{{Semiassi: }} a = {fmt(a_val)}, b = {fmt(b_val)}"
                        result_latex += f"\\\\[0.3em] \\text{{Eccentricità: }} e = {fmt(e)}"
                        result_latex += f"\\\\[0.3em] \\text{{Fuochi: }} F_1 = ({fmt(f1[0])}, {fmt(f1[1])}), F_2 = ({fmt(f2[0])}, {fmt(f2[1])})"
                        result_latex += f"\\\\[0.3em] \\text{{Equazione: }} {result.get('canonical', '')}"
                    elif conic_type == 'iperbole':
                        cx, cy = result.get('center', (0, 0))
                        a_val = result.get('a', 0)
                        b_val = result.get('b', 0)
                        e = result.get('eccentricity', 0)
                        foci = result.get('foci', [(0, 0), (0, 0)])
                        f1, f2 = foci[0], foci[1] if len(foci) > 1 else (0, 0)
                        asymptotes = result.get('asymptotes', ['', ''])
                        result_latex += f"\\\\[0.5em] \\text{{Centro: }} C = ({fmt(cx)}, {fmt(cy)})"
                        result_latex += f"\\\\[0.3em] \\text{{Semiassi: }} a = {fmt(a_val)}, b = {fmt(b_val)}"
                        result_latex += f"\\\\[0.3em] \\text{{Eccentricità: }} e = {fmt(e)}"
                        result_latex += f"\\\\[0.3em] \\text{{Fuochi: }} F_1 = ({fmt(f1[0])}, {fmt(f1[1])}), F_2 = ({fmt(f2[0])}, {fmt(f2[1])})"
                        if asymptotes and len(asymptotes) >= 2:
                            result_latex += f"\\\\[0.3em] \\text{{Asintoti: }} {asymptotes[0]} \\text{{ e }} {asymptotes[1]}"
                        result_latex += f"\\\\[0.3em] \\text{{Equazione: }} {result.get('canonical', '')}"
                    elif conic_type == 'parabola':
                        vertex = result.get('vertex', (0, 0))
                        focus = result.get('focus', (0, 0))
                        result_latex += f"\\\\[0.5em] \\text{{Vertice: }} V = ({fmt(vertex[0])}, {fmt(vertex[1])})"
                        result_latex += f"\\\\[0.3em] \\text{{Fuoco: }} F = ({fmt(focus[0])}, {fmt(focus[1])})"
                        result_latex += f"\\\\[0.3em] \\text{{Direttrice: }} {result.get('directrix', '')}"
                        result_latex += f"\\\\[0.3em] \\text{{Asse: }} {result.get('axis', '')}"
                        result_latex += f"\\\\[0.3em] \\text{{Apertura: }} {result.get('opening', '')}"
                        result_latex += f"\\\\[0.3em] \\text{{Equazione: }} {result.get('canonical', '')}"
                    steps_didattici = result.get('steps', [])
                    try:
                        pd = result.get('plot_data')
                        if pd and isinstance(pd, dict):
                            plot_data = {
                                "is_3d": False,
                                "multi_trace": pd.get('multi_trace', False),
                                "traces": pd.get('traces', []),
                                "title": pd.get('title', ''),
                                "show_legend": pd.get('show_legend', False),
                                "equal_aspect": bool(data.get('equal_aspect', True)),
                            }
                    except Exception as e_pd:
                        print(f"[conics] errore plot_data: {e_pd}")
                        plot_data = {"is_3d": False}
                else:
                    report = ErrorReporter.from_message(
                        result.get('error', 'sconosciuto'),
                        context={'action': 'analyze_conic'}
                    )
                    result_latex = f"\\text{{{report.reason}}}"
                    response_extras['error_hint'] = report.hint
                    response_extras['error_suggestion'] = report.suggestion
            except Exception as e_conic:
                traceback.print_exc()
                report = ErrorReporter.classify(e_conic, context={'action': 'analyze_conic'})
                result_latex = f"\\text{{{report.reason}}}"
                response_extras['error_hint'] = report.hint
                response_extras['error_suggestion'] = report.suggestion

        # =====================================================================
        # GRAFICI 3D - SUPERFICIE z = f(x, y)
        # =====================================================================
        elif action == 'plot_3d_surface':
            try:
                xmin = float(data.get('x_range_min', -5))
                xmax = float(data.get('x_range_max', 5))
                ymin = float(data.get('y_range_min', -5))
                ymax = float(data.get('y_range_max', 5))
                resolution = int(data.get('resolution', 50))
                colorscale = data.get('colorscale', 'Viridis')
                use_complex = bool(data.get('use_complex', False))
                result = generate_surface_3d(
                    expr_raw,
                    x_range=(xmin, xmax),
                    y_range=(ymin, ymax),
                    resolution=resolution,
                    colorscale=colorscale,
                    use_complex=use_complex
                )
                if result.get('success'):
                    result_latex = f"z = {result['expression']}"
                    if use_complex:
                        result_latex = f"|z| = |{result['expression']}|"
                    plot_data = {
                        "is_3d": True,
                        "x": result['x'], "y": result['y'], "z": result['z'],
                        "title": result['title'],
                        "colorscale": result['colorscale'],
                        "surface_type": "surface"
                    }
                    steps_didattici.append(f"\\text{{Griglia: }} {result['resolution']} \\times {result['resolution']}")
                    steps_didattici.append(f"\\text{{Range x: }} [{xmin}, {xmax}]")
                    steps_didattici.append(f"\\text{{Range y: }} [{ymin}, {ymax}]")
                else:
                    report = ErrorReporter.from_message(
                        result.get('error', 'sconosciuto'),
                        context={'action': 'plot_3d_surface'}
                    )
                    result_latex = f"\\text{{{report.reason}}}"
                    response_extras['error_hint'] = report.hint
                    response_extras['error_suggestion'] = report.suggestion
            except Exception as e_3d:
                traceback.print_exc()
                report = ErrorReporter.classify(e_3d, context={'action': 'plot_3d_surface'})
                result_latex = f"\\text{{{report.reason}}}"
                response_extras['error_hint'] = report.hint
                response_extras['error_suggestion'] = report.suggestion

        # =====================================================================
        # GRAFICI 3D - SUPERFICIE PARAMETRICA
        # =====================================================================
        elif action == 'plot_3d_parametric_surface':
            try:
                expr_x = data.get('expr_x', 'cos(u)*sin(v)')
                expr_y = data.get('expr_y', 'sin(u)*sin(v)')
                expr_z = data.get('expr_z', 'cos(v)')
                u_min = float(data.get('u_min', 0))
                u_max = float(data.get('u_max', 6.283185307))
                v_min = float(data.get('v_min', 0))
                v_max = float(data.get('v_max', 3.141592654))
                resolution = int(data.get('resolution', 40))
                colorscale = data.get('colorscale', 'Viridis')
                result = generate_parametric_surface_3d(
                    expr_x, expr_y, expr_z,
                    u_range=(u_min, u_max),
                    v_range=(v_min, v_max),
                    resolution=resolution,
                    colorscale=colorscale
                )
                if result.get('success'):
                    result_latex = f"\\text{{Superficie parametrica}}"
                    result_latex += f"\\\\[0.3em] x = {expr_x}"
                    result_latex += f"\\\\[0.3em] y = {expr_y}"
                    result_latex += f"\\\\[0.3em] z = {expr_z}"
                    plot_data = {
                        "is_3d": True, "is_parametric": True,
                        "x": result['x'], "y": result['y'], "z": result['z'],
                        "title": result['title'],
                        "colorscale": result['colorscale']
                    }
                    steps_didattici.append(f"\\text{{Griglia: }} {resolution} \\times {resolution}")
                    steps_didattici.append(f"\\text{{u ∈ }} [{u_min}, {u_max}]")
                    steps_didattici.append(f"\\text{{v ∈ }} [{v_min}, {v_max}]")
                else:
                    report = ErrorReporter.from_message(
                        result.get('error', 'sconosciuto'),
                        context={'action': 'plot_3d_parametric_surface'}
                    )
                    result_latex = f"\\text{{{report.reason}}}"
                    response_extras['error_hint'] = report.hint
                    response_extras['error_suggestion'] = report.suggestion
            except Exception as e_par:
                traceback.print_exc()
                report = ErrorReporter.classify(e_par, context={'action': 'plot_3d_parametric_surface'})
                result_latex = f"\\text{{{report.reason}}}"
                response_extras['error_hint'] = report.hint
                response_extras['error_suggestion'] = report.suggestion

        # =====================================================================
        # GRAFICI 3D - CURVA PARAMETRICA
        # =====================================================================
        elif action == 'plot_3d_parametric_curve':
            try:
                expr_x = data.get('expr_x', 'cos(t)')
                expr_y = data.get('expr_y', 'sin(t)')
                expr_z = data.get('expr_z', 't/5')
                t_min = float(data.get('t_min', 0))
                t_max = float(data.get('t_max', 12.566370614))
                resolution = int(data.get('resolution', 500))
                color = data.get('color', '#8b5cf6')
                result = generate_parametric_curve_3d(
                    expr_x, expr_y, expr_z,
                    t_range=(t_min, t_max),
                    resolution=resolution,
                    color=color
                )
                if result.get('success'):
                    result_latex = f"\\text{{Curva parametrica 3D}}"
                    result_latex += f"\\\\[0.3em] x = {expr_x}"
                    result_latex += f"\\\\[0.3em] y = {expr_y}"
                    result_latex += f"\\\\[0.3em] z = {expr_z}"
                    result_latex += f"\\\\[0.3em] \\text{{t ∈ }} [{t_min}, {t_max}]"
                    plot_data = {
                        "is_3d": True, "is_curve": True,
                        "x": result['x'], "y": result['y'], "z": result['z'],
                        "title": result['title'],
                        "color": result.get('color', '#8b5cf6')
                    }
                    steps_didattici.append(f"\\text{{Punti: }} {len(result['x'])}")
                else:
                    report = ErrorReporter.from_message(
                        result.get('error', 'sconosciuto'),
                        context={'action': 'plot_3d_parametric_curve'}
                    )
                    result_latex = f"\\text{{{report.reason}}}"
                    response_extras['error_hint'] = report.hint
                    response_extras['error_suggestion'] = report.suggestion
            except Exception as e_cur:
                traceback.print_exc()
                report = ErrorReporter.classify(e_cur, context={'action': 'plot_3d_parametric_curve'})
                result_latex = f"\\text{{{report.reason}}}"
                response_extras['error_hint'] = report.hint
                response_extras['error_suggestion'] = report.suggestion

        # =====================================================================
        # INTEGRAZIONE POTENZE TRIGONOMETRICHE/IPERBOLICHE
        # =====================================================================
        elif action == 'integrate_trig_power':
            try:
                result = integrate_trig_power(expr_raw, var_target)
                if result.get('success'):
                    result_latex = result['result_latex']
                    steps_didattici = result.get('steps', [])
                    try:
                        x_sym = sp.Symbol(var_target, real=True)
                        F_expr = result['result']
                        x_plot = np.linspace(a, b, 400)
                        y_plot = _eval_expr_grid(F_expr, x_sym, x_plot)
                        plot_data = {
                            "is_3d": False,
                            "x": x_plot.tolist(),
                            "y_orig": y_plot,
                            "title": f"$F({var_target}) = {sp.latex(F_expr)} + C$"
                        }
                    except Exception as e_plot:
                        print(f"Errore plot trig: {e_plot}")
                else:
                    report = ErrorReporter.from_message(
                        result.get('error', 'sconosciuto'),
                        context={'action': 'integrate_trig_power'}
                    )
                    result_latex = f"\\text{{{report.reason}}}"
                    response_extras['error_hint'] = report.hint
                    response_extras['error_suggestion'] = report.suggestion
            except Exception as e_tp:
                traceback.print_exc()
                report = ErrorReporter.classify(e_tp, context={'action': 'integrate_trig_power'})
                result_latex = f"\\text{{{report.reason}}}"
                response_extras['error_hint'] = report.hint
                response_extras['error_suggestion'] = report.suggestion

        # =====================================================================
        # ANALISI COMPLETA DI FUNZIONE
        # =====================================================================
        elif action == 'function_analysis':
            try:
                result = analyze_function(expr_raw, var_target)
                if result.get('success'):
                    result_latex = f"\\text{{Analisi di }} f({var_target}) = {result['expression']}"
                    for section in result.get('sections', []):
                        steps_didattici.append(
                            f"\\textbf{{{section['title']}}}\\\\[0.2em] {section['content']}"
                        )
                    if 'symmetry' in result:
                        sym_type = result['symmetry'].get('type', 'none')
                        if sym_type == 'even':
                            result_latex += " \\\\[0.3em] \\text{(funzione pari)}"
                        elif sym_type == 'odd':
                            result_latex += " \\\\[0.3em] \\text{(funzione dispari)}"
                    try:
                        x_sym = sp.Symbol(var_target, real=True)
                        f = sp.sympify(expr_raw, locals={var_target: x_sym})
                        f1 = sp.diff(f, x_sym)
                        f2 = sp.diff(f, x_sym, 2)
                        x_plot = np.linspace(a, b, 800)
                        y_f = _eval_expr_grid(f, x_sym, x_plot)
                        y_f1 = _eval_expr_grid(f1, x_sym, x_plot)
                        y_f2 = _eval_expr_grid(f2, x_sym, x_plot)
                        traces = [
                            {
                                "x": x_plot.tolist(), "y": y_f,
                                "type": "scatter", "mode": "lines",
                                "name": f"f({var_target})",
                                "line": {"color": "#3498db", "width": 3}
                            },
                            {
                                "x": x_plot.tolist(), "y": y_f1,
                                "type": "scatter", "mode": "lines",
                                "name": f"f'({var_target})",
                                "line": {"color": "#e74c3c", "width": 2, "dash": "dash"}
                            },
                            {
                                "x": x_plot.tolist(), "y": y_f2,
                                "type": "scatter", "mode": "lines",
                                "name": f"f''({var_target})",
                                "line": {"color": "#27ae60", "width": 2, "dash": "dot"}
                            }
                        ]
                        if result.get('critical_points'):
                            cp_x = []
                            cp_y = []
                            for cp in result['critical_points']:
                                try:
                                    cxv = float(cp)
                                    cyv = float(f.subs(x_sym, cxv))
                                    cp_x.append(cxv)
                                    cp_y.append(cyv)
                                except:
                                    pass
                            if cp_x:
                                traces.append({
                                    "x": cp_x, "y": cp_y,
                                    "type": "scatter", "mode": "markers",
                                    "name": "Punti critici",
                                    "marker": {"color": "#f39c12", "size": 12, "symbol": "circle"}
                                })
                        if result.get('inflection_points'):
                            ip_x = []
                            ip_y = []
                            for ip in result['inflection_points']:
                                try:
                                    ixv = float(ip)
                                    iyv = float(f.subs(x_sym, ixv))
                                    ip_x.append(ixv)
                                    ip_y.append(iyv)
                                except:
                                    pass
                            if ip_x:
                                traces.append({
                                    "x": ip_x, "y": ip_y,
                                    "type": "scatter", "mode": "markers",
                                    "name": "Flessi",
                                    "marker": {"color": "#8e44ad", "size": 12, "symbol": "diamond"}
                                })
                        plot_data = {
                            "is_3d": False,
                            "x": x_plot.tolist(),
                            "y_orig": y_f,
                            "title": f"$f({var_target}) = {sp.latex(f)}$",
                            "traces": traces,
                            "multi_trace": True,
                            "show_legend": True,
                            "equal_aspect": True
                        }
                    except Exception as e_plot:
                        print(f"Errore plot analisi: {e_plot}")
                        traceback.print_exc()
                else:
                    report = ErrorReporter.from_message(
                        result.get('error', 'sconosciuto'),
                        context={'action': 'function_analysis'}
                    )
                    result_latex = f"\\text{{{report.reason}}}"
                    response_extras['error_hint'] = report.hint
                    response_extras['error_suggestion'] = report.suggestion
            except Exception as e_fa:
                traceback.print_exc()
                report = ErrorReporter.classify(e_fa, context={'action': 'function_analysis'})
                result_latex = f"\\text{{{report.reason}}}"
                response_extras['error_hint'] = report.hint
                response_extras['error_suggestion'] = report.suggestion

        # =====================================================================
        # SERIE DI TAYLOR
        # =====================================================================
        elif action == 'taylor':
            try:
                expr_obj = parse_expression(expr_raw, complex_mode)
                taylor_poly = get_taylor_series(expr_obj, var_target, x0_val, order_val)
                result_latex = "T_{" + str(order_val) + "}(" + var_target + ") = " + taylor_poly.to_latex()
                try:
                    x_center = float(x0_val)
                    x_range = 2 * math.pi if abs(x_center) < 0.1 else max(5.0, abs(x_center) * 2 + 3)
                    x_min = x_center - x_range
                    x_max = x_center + x_range
                    x_plot = np.linspace(x_min, x_max, 500)
                    y_original = []
                    y_taylor = []
                    for xv in x_plot:
                        try:
                            v_orig = expr_obj.evaluate({var_target: float(xv)})
                            if isinstance(v_orig, complex):
                                v_orig = v_orig.real
                            y_orig_val = float(v_orig) if np.isfinite(v_orig) else None
                        except:
                            y_orig_val = None
                        try:
                            v_taylor = taylor_poly.evaluate({var_target: float(xv)})
                            if isinstance(v_taylor, complex):
                                v_taylor = v_taylor.real
                            y_taylor_val = float(v_taylor) if np.isfinite(v_taylor) else None
                        except:
                            y_taylor_val = None
                        y_original.append(y_orig_val)
                        y_taylor.append(y_taylor_val)
                    taylor_orders = {}
                    max_compare_order = min(order_val + 3, 8)
                    for n in range(0, max_compare_order + 1):
                        if n == order_val:
                            continue
                        try:
                            poly_n = get_taylor_series(expr_obj, var_target, x0_val, n)
                            y_poly_n = []
                            for xv in x_plot:
                                try:
                                    v = poly_n.evaluate({var_target: float(xv)})
                                    if isinstance(v, complex):
                                        v = v.real
                                    y_poly_n.append(float(v) if np.isfinite(v) else None)
                                except:
                                    y_poly_n.append(None)
                            taylor_orders[n] = y_poly_n
                        except:
                            pass
                    traces = []
                    traces.append({
                        "x": x_plot.tolist(), "y": y_original,
                        "type": "scatter", "mode": "lines",
                        "name": f"f({var_target})",
                        "line": {"color": "#3498db", "width": 3}
                    })
                    traces.append({
                        "x": x_plot.tolist(), "y": y_taylor,
                        "type": "scatter", "mode": "lines",
                        "name": f"T_{order_val}({var_target})",
                        "line": {"color": "#e74c3c", "width": 2.5}
                    })
                    colors = ['#27ae60', '#f39c12', '#9b59b6', '#16a085', '#e67e22', '#34495e', '#c0392b']
                    for i, (n, y_poly) in enumerate(sorted(taylor_orders.items())):
                        traces.append({
                            "x": x_plot.tolist(), "y": y_poly,
                            "type": "scatter", "mode": "lines",
                            "name": f"T_{n}",
                            "line": {"color": colors[i % len(colors)], "width": 1, "dash": "dot"},
                            "opacity": 0.5
                        })
                    try:
                        y_at_x0 = expr_obj.evaluate({var_target: x_center})
                        if isinstance(y_at_x0, complex):
                            y_at_x0 = y_at_x0.real
                        traces.append({
                            "x": [x_center], "y": [float(y_at_x0)],
                            "type": "scatter", "mode": "markers",
                            "name": f"x₀ = {x_center}",
                            "marker": {"color": "#e74c3c", "size": 12, "symbol": "x"}
                        })
                    except:
                        pass
                    plot_data = {
                        "is_3d": False,
                        "x": x_plot.tolist(),
                        "y_orig": y_original,
                        "title": f"$f({var_target}) = {expr_obj.to_latex()}$ vs $T_{{{order_val}}}$ (x₀={x_center})",
                        "traces": traces,
                        "multi_trace": True,
                        "show_legend": True
                    }
                    steps_didattici.append(f"\\text{{Sviluppo centrato in }} x_0 = {x_center}")
                    steps_didattici.append(
                        f"\\text{{Confronto con ordini: }} "
                        + ", ".join(str(n) for n in sorted(taylor_orders.keys()))
                    )
                except Exception as e:
                    print(f"Errore grafico Taylor: {e}")
                    traceback.print_exc()
            except Exception as e:
                traceback.print_exc()
                report = ErrorReporter.classify(e, context={'action': 'taylor'})
                result_latex = f"\\text{{{report.reason}}}"
                response_extras['error_hint'] = report.hint
                response_extras['error_suggestion'] = report.suggestion
        # =====================================================================
        # SISTEMI DI DISEQUAZIONI (2 VARIABILI)
        # =====================================================================
        elif action == 'solve_inequality_system':
            try:
                import numpy as _np
                
                lines = data.get('inequality_system', [])
                if isinstance(lines, str):
                    lines = [l.strip() for l in lines.split('\n') if l.strip()]
                
                if len(lines) < 2:
                    report = ErrorReporter.from_message(
                        "Servono almeno 2 disequazioni per un sistema",
                        context={'action': 'solve_inequality_system'}
                    )
                    result_latex = f"\\text{{{report.reason}}}"
                    response_extras['error_hint'] = report.hint
                    response_extras['error_suggestion'] = report.suggestion
                else:
                    x_sym = sp.Symbol('x', real=True)
                    y_sym = sp.Symbol('y', real=True)
                    
                    op_re = re.compile(r'^\s*(.+?)\s*(<=|>=|<|>|≤|≥)\s*(.+?)\s*$')
                    
                    parsed_ineqs = []
                    for i, line in enumerate(lines, 1):
                        m = op_re.match(line)
                        if not m:
                            raise ValueError(f"Riga {i} non valida: '{line}'. Usa: expr OP 0")
                        lhs_str, op, rhs_str = m.groups()
                        op = op.replace('≤', '<=').replace('≥', '>=')
                        
                        lhs = sp.sympify(lhs_str, locals={'x': x_sym, 'y': y_sym})
                        rhs = sp.sympify(rhs_str, locals={'x': x_sym, 'y': y_sym})
                        expr_diff = sp.simplify(lhs - rhs)
                        
                        parsed_ineqs.append({
                            'lhs': lhs, 'op': op, 'rhs': rhs,
                            'expr': expr_diff, 'raw': line
                        })
                    
                    a_val = float(data.get('a', -10))
                    b_val = float(data.get('b', 10))
                    if a_val >= b_val:
                        a_val, b_val = -10, 10
                    
                    n_points = 300
                    xs = _np.linspace(a_val, b_val, n_points)
                    ys = _np.linspace(a_val, b_val, n_points)
                    X, Y = _np.meshgrid(xs, ys)
                    
                    mask_total = _np.ones_like(X, dtype=bool)
                    traces = []
                    colors = ['#3498db', '#e74c3c', '#27ae60', '#f39c12', '#9b59b6']
                    
                    for idx, ineq in enumerate(parsed_ineqs):
                        expr = ineq['expr']
                        op = ineq['op']
                        
                        try:
                            f_num = sp.lambdify((x_sym, y_sym), expr, modules=['numpy'])
                            Z = f_num(X, Y)
                            Z = _np.asarray(Z, dtype=float)
                        except Exception:
                            Z = _np.zeros_like(X)
                            for i in range(n_points):
                                for j in range(n_points):
                                    try:
                                        val = complex(expr.subs({x_sym: xs[j], y_sym: ys[i]}))
                                        Z[i, j] = val.real if abs(val.imag) < 1e-6 else _np.nan
                                    except Exception:
                                        Z[i, j] = _np.nan
                        
                        with _np.errstate(invalid='ignore'):
                            if op == '<':
                                m = Z < 0
                            elif op == '<=':
                                m = Z <= 0
                            elif op == '>':
                                m = Z > 0
                            elif op == '>=':
                                m = Z >= 0
                            else:
                                m = _np.zeros_like(Z, dtype=bool)
                        m = _np.where(_np.isfinite(Z), m, False)
                        mask_total &= m
                        
                        traces.append({
                            "x": xs.tolist(),
                            "y": ys.tolist(),
                            "z": Z.tolist(),
                            "type": "contour",
                            "contours": {
                                "showlines": True,
                                "showlabels": False,
                                "coloring": "none",
                                "start": 0, "end": 0, "size": 1
                            },
                            "line": {"color": colors[idx % len(colors)], "width": 2.5},
                            "name": f"Eq {idx+1}: {sp.latex(expr)} {op} 0",
                            "showscale": False,
                            "hoverinfo": "skip"
                        })
                    
                    Z_solution = _np.where(mask_total, 1.0, _np.nan)
                    traces.append({
                        "x": xs.tolist(),
                        "y": ys.tolist(),
                        "z": Z_solution.tolist(),
                        "type": "heatmap",
                        "colorscale": [
                            [0, 'rgba(34, 197, 94, 0.40)'],
                            [1, 'rgba(34, 197, 94, 0.40)']
                        ],
                        "showscale": False,
                        "name": "Soluzione",
                        "hoverinfo": "skip",
                        "opacity": 0.5
                    })
                    
                    solution_pct = (mask_total.sum() / mask_total.size) * 100
                    
                    lines_latex = []
                    for ineq in parsed_ineqs:
                        op_latex = {'<': '<', '<=': '\\leq', '>': '>', '>=': '\\geq'}[ineq['op']]
                        lines_latex.append(
                            f"{sp.latex(ineq['lhs'])} {op_latex} {sp.latex(ineq['rhs'])}"
                        )
                    
                    result_latex = "\\text{\\textbf{Sistema di disequazioni}}"
                    result_latex += "\\\\[0.3em] \\begin{cases}"
                    for i, l in enumerate(lines_latex):
                        result_latex += f" {l}"
                        if i < len(lines_latex) - 1:
                            result_latex += " \\\\ "
                    result_latex += " \\end{cases}"
                    result_latex += f"\\\\[0.5em] \\text{{Intersezione delle regioni}}"
                    result_latex += f"\\\\[0.3em] \\text{{Area soluzione: }} {solution_pct:.1f}\\% \\text{{ del range}}"
                    
                    if solution_pct < 0.1:
                        result_latex += "\\\\[0.3em] \\text{(nessuna soluzione visibile nel range)}"
                    
                    plot_data = {
                        "is_3d": False,
                        "multi_trace": True,
                        "traces": traces,
                        "title": f"Sistema di {len(lines)} disequazioni",
                        "show_legend": True,
                        "equal_aspect": False
                    }
                    
                    steps_didattici = [
                        f"\\text{{Sistema di {len(lines)} disequazioni in 2 variabili}}",
                        f"\\text{{Range: }} [{a_val}, {b_val}]",
                        f"\\text{{Griglia: }} {n_points} \\times {n_points}",
                        f"\\text{{Area soluzione: }} {solution_pct:.1f}\\%"
                    ]
                    response_extras = {
                        'method': 'intersezione_regioni',
                        'solution_percent': float(solution_pct)
                    }
            except Exception as e_ineqsys:
                traceback.print_exc()
                report = ErrorReporter.classify(e_ineqsys, context={'action': 'solve_inequality_system'})
                result_latex = f"\\text{{{report.reason}}}"
                response_extras['error_hint'] = report.hint
                response_extras['error_suggestion'] = report.suggestion
        # =====================================================================
        # SISTEMI DI DISEQUAZIONI (1 VARIABILE)
        # =====================================================================
        elif action == 'solve_inequality_system_1d':
            try:
                import numpy as _np
                
                lines = data.get('inequality_system', [])
                if isinstance(lines, str):
                    lines = [l.strip() for l in lines.split('\n') if l.strip()]
                
                var_1d = data.get('ineq_var_1d', 'x').strip() or 'x'
                
                if len(lines) < 1:
                    report = ErrorReporter.from_message(
                        "Inserisci almeno una disequazione",
                        context={'action': 'solve_inequality_system_1d'}
                    )
                    result_latex = f"\\text{{{report.reason}}}"
                    response_extras['error_hint'] = report.hint
                    response_extras['error_suggestion'] = report.suggestion
                else:
                    from inequality_solver import solve_inequality_from_string
                    
                    x_sym_1d = sp.Symbol(var_1d, real=True)
                    
                    # ─── 1. Risolvi ogni disequazione ───
                    all_solutions = []  # lista di sympy Set
                    detailed_results = []
                    errors = []
                    
                    for line in lines:
                        r = solve_inequality_from_string(line, var_1d)
                        if not r.get('success'):
                            errors.append(f"'{line}': {r.get('error', '?')}")
                            continue
                        
                        # Ricostruisci il sympy Set dal solution_set
                        try:
                            sol_set = sp.sympify(r['solution_set'], locals={var_1d: x_sym_1d})
                        except Exception:
                            # Fallback: usa l'output testuale
                            sol_set = None
                        
                        if sol_set is not None:
                            all_solutions.append(sol_set)
                            detailed_results.append({
                                'line': line,
                                'result': r,
                                'set': sol_set
                            })
                    
                    if errors:
                        result_latex = "\\text{\\textbf{Errori nel sistema:}}"
                        for err in errors:
                            result_latex += f"\\\\[0.3em] \\text{{{err}}}"
                    elif not all_solutions:
                        result_latex = "\\text{Nessuna disequazione risolvibile}"
                    else:
                        # ─── 2. Intersezione dei set ───
                        intersection_set = all_solutions[0]
                        for s in all_solutions[1:]:
                            try:
                                intersection_set = sp.Intersection(intersection_set, s)
                                # Semplifica per renderlo leggibile
                                intersection_set = sp.simplify(intersection_set)
                            except Exception as e_int:
                                print(f"[ineq1d] errore intersezione: {e_int}")
                        
                        # ─── 3. Formatta il risultato ───
                        try:
                            # Usa il formatter del tuo inequality_solver
                            from inequality_solver import _set_to_intervals_latex
                            intervals_latex, intervals_text = _set_to_intervals_latex(
                                intersection_set, x_sym_1d, sp
                            )
                        except Exception:
                            intervals_latex = sp.latex(intersection_set)
                            intervals_text = str(intersection_set)
                        
                        # ─── 4. Costruisci LaTeX ───
                        result_latex = "\\text{\\textbf{Sistema di disequazioni (1 variabile)}}"
                        result_latex += "\\\\[0.3em] \\begin{cases}"
                        for i, d in enumerate(detailed_results):
                            # Riusa l'output LaTeX originale che ha "f(x) op 0"
                            line_latex = d['result'].get('expression', d['line'])
                            # Prendi solo la parte sinistra dell'operatore
                            op_match = re.search(r'[<>≤≥]', d['line'])
                            if op_match:
                                op = op_match.group(0)
                                op_latex = {'<': '<', '<=': '\\leq', '>': '>', '>=': '\\geq',
                                           '≤': '\\leq', '≥': '\\geq'}.get(op, op)
                                result_latex += f" {line_latex} {op_latex} 0"
                            else:
                                result_latex += f" {line_latex}"
                            if i < len(detailed_results) - 1:
                                result_latex += " \\\\ "
                        result_latex += " \\end{cases}"
                        
                        # Soluzione finale
                        is_empty = intersection_set == sp.S.EmptySet
                        if is_empty:
                            result_latex += "\\\\[0.5em] \\boxed{\\text{Nessuna soluzione (insieme vuoto)}}"
                        else:
                            result_latex += f"\\\\[0.5em] \\boxed{{ {var_1d} \\in {intervals_latex} }}"
                        
                        # ─── 5. Grafico 1D ───
                        a_val_1d = float(data.get('a', -10))
                        b_val_1d = float(data.get('b', 10))
                        if a_val_1d >= b_val_1d:
                            a_val_1d, b_val_1d = -10, 10
                        
                        n_points = 600
                        xs = _np.linspace(a_val_1d, b_val_1d, n_points)
                        
                        traces = []
                        colors = ['#3498db', '#e74c3c', '#27ae60', '#f39c12', '#9b59b6']
                        
                        for idx, d in enumerate(detailed_results):
                            try:
                                # Estrai l'espressione (lato sinistro dell'operatore)
                                line_str = d['line']
                                # Trova il primo operatore
                                op_pos = -1
                                for op_candidate in ['<=', '>=', '<', '>', '≤', '≥']:
                                    p = line_str.find(op_candidate)
                                    if p > 0:
                                        op_pos = p
                                        break
                                
                                if op_pos > 0:
                                    lhs_str = line_str[:op_pos].strip()
                                else:
                                    lhs_str = line_str.strip()
                                
                                expr_obj = sp.sympify(lhs_str, locals={var_1d: x_sym_1d})
                                f_num = sp.lambdify(x_sym_1d, expr_obj, modules=['numpy'])
                                Z = f_num(xs)
                                Z = _np.asarray(Z, dtype=float)
                                Z_list = [float(v) if _np.isfinite(v) else None for v in Z]
                            except Exception:
                                Z_list = [None] * len(xs)
                            
                            traces.append({
                                "x": xs.tolist(),
                                "y": Z_list,
                                "type": "scatter",
                                "mode": "lines",
                                "name": f"Eq {idx+1}: {lhs_str}",
                                "line": {"color": colors[idx % len(colors)], "width": 2.5}
                            })
                            
                            traces.append({
                                "x": xs.tolist(),
                                "y": Z_list,
                                "type": "scatter",
                                "mode": "lines",
                                "name": f"Eq {idx+1}",
                                "line": {"color": colors[idx % len(colors)], "width": 2.5}
                            })
                        
                        # Linea y = 0
                        traces.append({
                            "x": [a_val_1d, b_val_1d],
                            "y": [0, 0],
                            "type": "scatter",
                            "mode": "lines",
                            "name": "y = 0",
                            "line": {"color": "#94a3b8", "width": 1, "dash": "dash"}
                        })
                        
                        # ─── 6. Barre verdi per intervalli soluzione ───
                        shapes = []
                        if not is_empty:
                            try:
                                # Estrai intervalli dal set
                                from sympy import Interval, Union, FiniteSet
                                intervals_list = []
                                if isinstance(intersection_set, Interval):
                                    intervals_list = [(intersection_set.start, intersection_set.end)]
                                elif isinstance(intersection_set, Union):
                                    for arg in intersection_set.args:
                                        if isinstance(arg, Interval):
                                            intervals_list.append((arg.start, arg.end))
                                
                                for (a_iv, b_iv) in intervals_list:
                                    # Clamp al range visibile
                                    a_clamp = max(a_val_1d, float(a_iv) if a_iv != -sp.oo else a_val_1d)
                                    b_clamp = min(b_val_1d, float(b_iv) if b_iv != sp.oo else b_val_1d)
                                    
                                    if a_clamp < b_clamp:
                                        shapes.append({
                                            "type": "rect",
                                            "xref": "x", "yref": "paper",
                                            "x0": a_clamp, "x1": b_clamp,
                                            "y0": 0, "y1": 0.05,
                                            "fillcolor": "rgba(34, 197, 94, 0.5)",
                                            "line": {"width": 0},
                                            "layer": "below"
                                        })
                            except Exception as e_shapes:
                                print(f"[ineq1d] errore shapes: {e_shapes}")
                        
                        plot_data = {
                            "is_3d": False,
                            "multi_trace": True,
                            "traces": traces,
                            "title": f"Sistema di {len(detailed_results)} disequazioni (1 var)",
                            "show_legend": True,
                            "equal_aspect": False,
                            "shapes": shapes
                        }
                        
                        steps_didattici = [
                            f"\\text{{Sistema di {len(detailed_results)} disequazioni in }} {var_1d}",
                            f"\\text{{Metodo: intersezione degli insiemi soluzione}}"
                        ]
                        if not is_empty:
                            steps_didattici.append(
                                f"\\text{{Soluzione: }} {var_1d} \\in {intervals_latex}"
                            )
                        else:
                            steps_didattici.append("\\text{Nessuna soluzione}")
                        
                        response_extras = {
                            'method': 'intersezione_intervalli',
                            'intervals_text': intervals_text,
                            'empty': is_empty
                        }
            except Exception as e_1d:
                traceback.print_exc()
                report = ErrorReporter.classify(e_1d, context={'action': 'solve_inequality_system_1d'})
                result_latex = f"\\text{{{report.reason}}}"
                response_extras['error_hint'] = report.hint
                response_extras['error_suggestion'] = report.suggestion
        else:
            report = ErrorReporter.from_message(
                f"Azione sconosciuta: {action}",
                context={'action': action}
            )
            result_latex = f"\\text{{{report.reason}}}"
            response_extras['error_hint'] = report.hint
            response_extras['error_suggestion'] = report.suggestion

        _save_history(action, expr_raw, result_latex)

        response_payload = {
            'success': True,
            'result': result_latex,
            'steps': steps_didattici,
            'plot_data': plot_data,
            'complex_mode': complex_mode
        }
        if response_extras:
            response_payload.update(response_extras)

        return jsonify(response_payload)

    except Exception as e:
        traceback.print_exc()
        report = ErrorReporter.classify(
            e,
            context={'action': action, 'expression': expr_raw},
            include_traceback=(os.environ.get('FLASK_DEBUG', 'false').lower() == 'true'),
        )
        return jsonify(report.to_dict())


# =============================================================================
# ROUTE JOB ASINCRONI PER PDE 2D
# =============================================================================

@app.route('/api/pde2d/start', methods=['POST'])
@login_required
def pde2d_start():
    try:
        params = request.get_json(force=True)
        if not params:
            report = ErrorReporter.from_message("Parametri mancanti", context={'action': 'pde2d_start'})
            return jsonify(report.to_dict()), 400
        pde_type = params.get('pde2d_type', 'heat')
        allowed_types = ['heat', 'wave', 'laplace', 'poisson', 'reaction_diffusion']
        if pde_type not in allowed_types:
            report = ErrorReporter.from_message(
                f'Tipo PDE non valido: {pde_type}. Consentiti: {allowed_types}',
                context={'action': 'pde2d_start'}
            )
            return jsonify(report.to_dict()), 400
        # DOPO (ok)
        job_id = create_job(_solve_pde_2d_wolfram_blocking, params, app=app)
        print(f"[pde2d] job {job_id} avviato (user={current_user.username}, tipo={pde_type})")
        return jsonify({
            'success': True,
            'job_id': job_id,
            'message': 'Job avviato'
        }), 202
    except Exception as e:
        traceback.print_exc()
        report = ErrorReporter.classify(e, context={'action': 'pde2d_start'})
        return jsonify(report.to_dict()), 500


@app.route('/api/pde2d/status/<job_id>', methods=['GET'])
@login_required
def pde2d_status(job_id):
    job = get_job(job_id)
    if job is None:
        report = ErrorReporter.from_message('Job non trovato', context={'action': 'pde2d_status'})
        return jsonify(report.to_dict()), 404
    response = {
        'success': True,
        'job_id': job['id'],
        'status': job['status'],
        'progress': job['progress'],
        'message': job['message'],
    }
    if job['status'] == 'done':
        response['result'] = job['result']
        if job['started_at'] and job['finished_at']:
            response['elapsed'] = round(job['finished_at'] - job['started_at'], 2)
    elif job['status'] == 'error':
        response['error'] = job['error']
    elif job['status'] == 'running':
        if job['started_at']:
            response['elapsed'] = round(time.time() - job['started_at'], 2)
    return jsonify(response)


@app.route('/api/pde2d/cancel/<job_id>', methods=['POST'])
@login_required
def pde2d_cancel(job_id):
    from jobs import _jobs, _lock
    with _lock:
        if job_id in _jobs:
            if _jobs[job_id]['status'] in ('pending', 'running'):
                _jobs[job_id]['status'] = 'cancelled'
                _jobs[job_id]['message'] = 'Cancellato dall\'utente'
            return jsonify({'success': True})
    report = ErrorReporter.from_message('Job non trovato', context={'action': 'pde2d_cancel'})
    return jsonify(report.to_dict()), 404


# =============================================================================
# ROUTE AGGIUNTIVE
# =============================================================================
@app.route('/service-worker.js')
def service_worker():
    from flask import send_from_directory
    return send_from_directory('static', 'service-worker.js', mimetype='application/javascript')


@app.route('/manifest.json')
def manifest():
    from flask import send_from_directory
    return send_from_directory('static', 'manifest.json', mimetype='application/manifest+json')


@app.route('/api/functions', methods=['GET'])
@login_required
def get_functions():
    functions_list = {
        'trigonometric': ['sin', 'cos', 'tan', 'sec', 'csc', 'cot'],
        'inverse_trig': ['asin', 'acos', 'atan', 'asec', 'acsc', 'acot'],
        'hyperbolic': ['sinh', 'cosh', 'tanh', 'sech', 'csch', 'coth'],
        'inverse_hyperbolic': ['asinh', 'acosh', 'atanh', 'asech', 'acsch', 'acoth'],
        'exponential_log': ['exp', 'ln', 'log'],
        'roots': ['sqrt', 'cbrt', 'root'],
        'special': ['gamma', 'zeta', 'polygamma', 'factorial', 'lambertw'],
        'constants': ['pi', 'e', 'i'],
        'matrix': ['det', 'inverse', 'rank', 'trace', 'eigenvalues', 'solve'],
        'systems': ['linear', 'nonlinear', 'symbolic', 'parametric', 'differential'],
        'ode_numeric': ['first_order', 'second_order', 'system'],
        'ode_symbolic': [
            'linear_first_order', 'separable', 'homogeneous_first_order',
            'bernoulli', 'second_order_constant_coeff', 'cauchy_euler',
            'with_initial_conditions'
        ],
        'pde_symbolic': ['separable', 'first_order_linear', 'laplace', 'wave', 'heat'],
        'pde_symbolic_wolfram': ['DSolve', 'with_initial_conditions', 'with_boundary_conditions'],
        'pde_numeric': ['heat_1d', 'wave_1d', 'transport_1d', 'laplace_2d', 'heat_2d'],
        'pde_2d_wolfram': ['heat_2d', 'wave_2d', 'laplace_2d', 'poisson_2d', 'reaction_diffusion_2d'],
        'integration': ['immediate', 'substitution', 'by_parts', 'partial_fractions', 'sympy_fallback'],
        'fractals': ['mandelbrot', 'julia', 'burning_ship', 'tricorn', 'newton'],
        'equations': [
            'linear', 'quadratic', 'cubic', 'quartic', 'general_5_to_18',
            'rational', 'radical', 'absolute',
            'exponential', 'logarithmic',
            'trigonometric', 'hyperbolic'
        ],
        'inequalities': ['linear', 'quadratic', 'rational', 'absolute', 'exponential', 'logarithmic', 'trigonometric', 'periodic'],
        'transforms': ['laplace', 'laplace_inverse', 'fourier', 'z_transform'],
        'conics': ['circle', 'ellipse', 'hyperbola', 'parabola', 'general'],
        'plots_3d': ['surface', 'parametric_surface', 'parametric_curve'],
        'trig_integration': [
            'sin_power', 'cos_power', 'sin_cos_product',
            'tan_power', 'sec_power',
            'sinh_power', 'cosh_power', 'sinh_cosh_product',
            'tanh_power', 'sech_power'
        ],
        'pde_2d_wolfram_async': ['job_based', 'polling', 'cancel'],
        'error_handling': ['reason', 'hint', 'suggestion', 'category', 'severity'],
    }
    return jsonify(functions_list)


@app.route('/api/wolfram/status', methods=['GET'])
@login_required
def wolfram_status_route():
    return jsonify(get_wolfram_status())


# =============================================================================
# ERROR HANDLERS
# =============================================================================

@app.errorhandler(401)
def unauthorized(e):
    if request.path.startswith('/api/'):
        report = ErrorReporter.from_message('Autenticazione richiesta', context={'action': 'auth'})
        return jsonify(report.to_dict()), 401
    return redirect(url_for('auth.login', next=request.path))


@app.errorhandler(404)
def not_found(e):
    if request.path.startswith('/api/'):
        report = ErrorReporter.from_message('Endpoint non trovato', context={'action': 'route'})
        return jsonify(report.to_dict()), 404
    return redirect(url_for('index'))


@app.errorhandler(500)
def internal_error(e):
    db.session.rollback()
    if request.path.startswith('/api/') or request.path == '/calculate':
        report = ErrorReporter.from_message('Errore interno del server', context={'action': 'internal'})
        return jsonify(report.to_dict()), 500
    return redirect(url_for('index'))


@app.errorhandler(Exception)
def handle_exception(e):
    """Cattura TUTTE le eccezioni non gestite e restituisce JSON user-friendly."""
    from werkzeug.exceptions import HTTPException

    if isinstance(e, HTTPException):
        return e

    traceback.print_exc()

    if request.path == '/calculate' or request.path.startswith('/api/'):
        context = {
            'path': request.path,
            'method': request.method,
        }
        report = ErrorReporter.classify(
            e,
            context=context,
            include_traceback=(os.environ.get('FLASK_DEBUG', 'false').lower() == 'true'),
        )
        return jsonify(report.to_dict()), 500

    return redirect(url_for('index'))


# =============================================================================
# INIZIALIZZAZIONE WOLFRAM ENGINE
# =============================================================================

print("\n" + "=" * 60)
print("Inizializzazione Wolfram Engine...")
print("=" * 60)

WOLFRAM_ENABLED = init_wolfram_session()

if WOLFRAM_ENABLED:
    print("[app] Wolfram Engine pronto ✓")
else:
    print("[app] Wolfram Engine non disponibile (verrà usato solo SymPy)")
    print("[app] Verifica che Wolfram Engine sia installato e attivato:")
    print("[app]   - wolframscript -code \"1+1\"")
    print("[app]   - pip install wolframclient")

atexit.register(close_wolfram_session)


# =============================================================================
# MAIN
# =============================================================================

if __name__ == '__main__':
    print("=" * 60)
    print("CAS Web Application - Avvio (Multi-Utente)")
    print("=" * 60)
    print("Server in esecuzione su http://localhost:5000")
    print("\nPrima registrazione: http://localhost:5000/register")
    print("Login: http://localhost:5000/login")
    print("\nAzioni supportate:")
    print("  CAS: derivative, integrate_symbolic, integrate_definite, simplify, limit, taylor, evaluate")
    print("  Equazioni: solve_equation (polinomiali 1-18 + razionali + irrazionali")
    print("             + valore assoluto + esponenziali + logaritmiche + trigonometriche + iperboliche)")
    print("  Sistemi: solve_equation_system (lineari, non lineari, simbolici, differenziali)")
    print("  Disequazioni: solve_inequality, analyze_inequality (con supporto periodico)")
    print("  ODE numeriche: ode_first_order, ode_second_order")
    print("  ODE simboliche: solve_ode_symbolic")
    print("  PDE simboliche (SymPy): solve_pde_symbolic")
    print("  PDE simboliche (Wolfram): solve_pde_wolfram")
    print("  PDE numeriche: solve_pde_numeric (heat_1d, wave_1d, transport_1d, laplace_2d, heat_2d)")
    print("  PDE 2D (Wolfram NDSolve): /api/pde2d/start + /api/pde2d/status/<id> (ASINCRONO)")
    print("  Coniche: analyze_conic")
    print("  Grafici 3D: plot_3d_surface, plot_3d_parametric_surface, plot_3d_parametric_curve")
    print("  Trasformate: laplace, fourier, z_transform")
    print("  Matrici: matrix_det, matrix_inverse, matrix_rank, matrix_trace, matrix_eigen, matrix_solve")
    print("  Frattali: /fractal (2D), /fractal3d (3D)")
    print("  Error handling: reason + hint + suggestion (Fase 6)")
    print("=" * 60)

    debug_mode = os.environ.get('FLASK_DEBUG', 'false').lower() == 'true'
    app.run(debug=debug_mode, port=5000, host='0.0.0.0')    
