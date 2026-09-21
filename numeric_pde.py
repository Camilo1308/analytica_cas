"""
Risolutore numerico di PDE con differenze finite.

Supporta:
- Equazione del calore 1D: u_t = α·u_xx (Crank-Nicolson)
- Equazione delle onde 1D: u_tt = c²·u_xx (Leapfrog)
- Equazione di Laplace 2D: u_xx + u_yy = 0 (Gauss-Seidel / SOR)
- Equazione del calore 2D: u_t = α·(u_xx + u_yy) (ADI)
- Equazione del trasporto 1D: u_t + c·u_x = 0 (Upwind)

Condizioni al bordo: Dirichlet (u = valore fisso)
Condizioni iniziali: u(x, 0) = f(x)

Output: dati per Plotly (heatmap animata o superficie 3D)
"""

import numpy as np
import traceback
from typing import Dict, Any, List, Optional, Tuple, Callable


# =============================================================================
# UTILITÀ
# =============================================================================

def _parse_boundary_func(func_str: str, var: str = 'x') -> Optional[Callable]:
    """
    Converte una stringa come 'sin(pi*x)' in una funzione Python.
    Ritorna None se vuota.
    """
    if not func_str or not func_str.strip():
        return None

    s = func_str.strip()
    s = s.replace('^', '**')

    try:
        # Prova con numpy e sympy
        import sympy as sp
        x = sp.Symbol(var, real=True)
        expr = sp.sympify(s, locals={
            var: x,
            'sin': sp.sin, 'cos': sp.cos, 'tan': sp.tan,
            'exp': sp.exp, 'log': sp.log, 'ln': sp.log,
            'sqrt': sp.sqrt, 'pi': sp.pi, 'e': sp.E,
            'sinh': sp.sinh, 'cosh': sp.cosh, 'tanh': sp.tanh,
            'abs': sp.Abs,
        })
        f = sp.lambdify(x, expr, modules=['numpy'])
        return f
    except Exception:
        pass

    # Fallback: eval con numpy
    try:
        import math
        def f(xv):
            return eval(s, {
                'x': xv, 'sin': np.sin, 'cos': np.cos, 'tan': np.tan,
                'exp': np.exp, 'log': np.log, 'sqrt': np.sqrt,
                'pi': np.pi, 'e': np.e,
                'sinh': np.sinh, 'cosh': np.cosh, 'tanh': np.tanh,
                'abs': np.abs,
            })
        return f
    except Exception:
        return None


def _evaluate_func(f: Optional[Callable], x_arr, default: float = 0.0):
    """Valuta una funzione su un array, gestendo errori."""
    if f is None:
        return np.full_like(x_arr, default, dtype=float)
    try:
        result = f(x_arr)
        result = np.asarray(result, dtype=float)
        if result.shape != x_arr.shape:
            result = np.broadcast_to(result, x_arr.shape).copy()
        return result
    except Exception:
        try:
            return np.array([float(f(xv)) for xv in x_arr], dtype=float)
        except Exception:
            return np.full_like(x_arr, default, dtype=float)


# =============================================================================
# EQUAZIONE DEL CALORE 1D
# =============================================================================

def solve_heat_1d(alpha: float, L: float, T: float,
                  nx: int = 50, nt: int = 200,
                  u0_str: str = 'sin(pi*x/L)',
                  u_left_str: str = '0',
                  u_right_str: str = '0',
                  x_name: str = 'x') -> Dict[str, Any]:
    """
    Risolve u_t = α·u_xx su [0, L] × [0, T].

    Parametri
    ---------
    alpha : coefficiente di diffusione
    L : lunghezza del dominio spaziale
    T : tempo finale
    nx : numero di punti spaziali
    nt : numero di passi temporali
    u0_str : condizione iniziale u(x, 0)
    u_left_str : condizione al bordo u(0, t)
    u_right_str : condizione al bordo u(L, t)

    Ritorna
    -------
    dict con x, t, u (matrice nt × nx), plot_data
    """
    try:
        dx = L / (nx - 1)
        dt = T / nt

        # Griglia spaziale
        x = np.linspace(0, L, nx)

        # Condizioni al bordo
        u_left_f = _parse_boundary_func(u_left_str, x_name)
        u_right_f = _parse_boundary_func(u_right_str, x_name)

        u_left_val = _evaluate_func(u_left_f, np.array([0.0]))[0] if u_left_f else 0.0
        u_right_val = _evaluate_func(u_right_f, np.array([L]))[0] if u_right_f else 0.0

        # Condizione iniziale
        u0_f = _parse_boundary_func(u0_str, x_name)
        if u0_f is None:
            return {'success': False, 'error': 'Condizione iniziale non valida'}

        u = _evaluate_func(u0_f, x)

        # Forza BC sulla condizione iniziale
        u[0] = u_left_val
        u[-1] = u_right_val

        # Crank-Nicolson: stabilità incondizionata
        r = alpha * dt / (dx * dx)

        # Costruisci matrici tridiagonali
        # (I - r/2 * A) u^{n+1} = (I + r/2 * A) u^n
        # dove A è la matrice del laplaciano (tridiagonale con -2 sulla diagonale)

        N = nx - 2  # nodi interni
        main_diag_L = 1 + r
        off_diag_L = -r / 2

        main_diag_R = 1 - r
        off_diag_R = r / 2

        # Matrici sparse (usiamo numpy.diag)
        A_L = np.diag(main_diag_L * np.ones(N)) + \
              np.diag(off_diag_L * np.ones(N-1), 1) + \
              np.diag(off_diag_L * np.ones(N-1), -1)

        A_R = np.diag(main_diag_R * np.ones(N)) + \
              np.diag(off_diag_R * np.ones(N-1), 1) + \
              np.diag(off_diag_R * np.ones(N-1), -1)

        # Salva tutta la storia temporale
        U = np.zeros((nt + 1, nx))
        U[0] = u.copy()

        t_arr = np.linspace(0, T, nt + 1)

        for n in range(nt):
            # Vettore dei nodi interni
            u_inner = u[1:-1]

            # Termine noto (BC)
            b = A_R @ u_inner

            # Aggiungi contributo BC sinistro
            b[0] += r / 2 * u_left_val + r / 2 * u_left_val  # due volte per simmetria CN

            # Aggiungi contributo BC destro
            b[-1] += r / 2 * u_right_val + r / 2 * u_right_val

            # Risolvi sistema lineare
            try:
                u_inner_new = np.linalg.solve(A_L, b)
            except np.linalg.LinAlgError:
                return {'success': False, 'error': 'Sistema lineare singolare'}

            # Aggiorna u
            u[1:-1] = u_inner_new

            # BC (potrebbero dipendere da t, ma qui sono costanti)
            u[0] = u_left_val
            u[-1] = u_right_val

            U[n + 1] = u.copy()

        # Costruisci plot_data (heatmap animata)
        plot_data = _build_heatmap_animation(
            x.tolist(), t_arr.tolist(), U.tolist(),
            title=f'Calore 1D: ∂u/∂t = {alpha}·∂²u/∂x²',
            x_label=x_name, y_label='t'
        )

        return {
            'success': True,
            'x': x.tolist(),
            't': t_arr.tolist(),
            'u': U.tolist(),
            'plot_data': plot_data,
            'method': 'Crank-Nicolson',
            'dx': dx,
            'dt': dt,
            'r': r,
            'stability': 'incondizionatamente stabile',
        }

    except Exception as e:
        traceback.print_exc()
        return {'success': False, 'error': f'Errore heat 1D: {e}'}


# =============================================================================
# EQUAZIONE DELLE ONDE 1D
# =============================================================================

def solve_wave_1d(c: float, L: float, T: float,
                  nx: int = 100, nt: int = 300,
                  u0_str: str = 'sin(pi*x/L)',
                  v0_str: str = '0',
                  u_left_str: str = '0',
                  u_right_str: str = '0',
                  x_name: str = 'x') -> Dict[str, Any]:
    """
    Risolve u_tt = c²·u_xx su [0, L] × [0, T] con metodo Leapfrog.
    """
    try:
        dx = L / (nx - 1)
        dt = T / nt

        # Coefficiente di Courant
        C = c * dt / dx
        if abs(C) > 1:
            return {
                'success': False,
                'error': f'Condizione CFL violata: C = {C:.3f} > 1. Riduci dt o aumenta dx.'
            }

        x = np.linspace(0, L, nx)

        # BC
        u_left_f = _parse_boundary_func(u_left_str, x_name)
        u_right_f = _parse_boundary_func(u_right_str, x_name)
        u_left_val = _evaluate_func(u_left_f, np.array([0.0]))[0] if u_left_f else 0.0
        u_right_val = _evaluate_func(u_right_f, np.array([L]))[0] if u_right_f else 0.0

        # Condizione iniziale u(x, 0)
        u0_f = _parse_boundary_func(u0_str, x_name)
        if u0_f is None:
            return {'success': False, 'error': 'Condizione iniziale non valida'}
        u_prev = _evaluate_func(u0_f, x)
        u_prev[0] = u_left_val
        u_prev[-1] = u_right_val

        # Velocità iniziale v(x, 0)
        v0_f = _parse_boundary_func(v0_str, x_name)
        v0_arr = _evaluate_func(v0_f, x) if v0_f else np.zeros_like(x)

        # Primo passo: u^1 = u^0 + dt·v^0 + (C²/2)·(u^0_{i+1} - 2u^0_i + u^0_{i-1})
        u_curr = u_prev.copy()
        u_curr[1:-1] = (
            u_prev[1:-1] +
            dt * v0_arr[1:-1] +
            (C * C / 2) * (u_prev[2:] - 2 * u_prev[1:-1] + u_prev[:-2])
        )
        u_curr[0] = u_left_val
        u_curr[-1] = u_right_val

        # Salva storia
        U = np.zeros((nt + 1, nx))
        U[0] = u_prev.copy()
        if nt >= 1:
            U[1] = u_curr.copy()

        t_arr = np.linspace(0, T, nt + 1)

        # Iterazioni Leapfrog: u^{n+1} = 2u^n - u^{n-1} + C²(u^n_{i+1} - 2u^n_i + u^n_{i-1})
        for n in range(1, nt):
            u_next = np.zeros_like(u_curr)
            u_next[1:-1] = (
                2 * u_curr[1:-1] -
                u_prev[1:-1] +
                C * C * (u_curr[2:] - 2 * u_curr[1:-1] + u_curr[:-2])
            )
            u_next[0] = u_left_val
            u_next[-1] = u_right_val

            u_prev = u_curr
            u_curr = u_next
            U[n + 1] = u_curr.copy()

        plot_data = _build_heatmap_animation(
            x.tolist(), t_arr.tolist(), U.tolist(),
            title=f'Onde 1D: ∂²u/∂t² = {c}²·∂²u/∂x²',
            x_label=x_name, y_label='t'
        )

        return {
            'success': True,
            'x': x.tolist(),
            't': t_arr.tolist(),
            'u': U.tolist(),
            'plot_data': plot_data,
            'method': 'Leapfrog',
            'dx': dx,
            'dt': dt,
            'C': C,
            'stability': f'CFL: C = {C:.3f} ≤ 1',
        }

    except Exception as e:
        traceback.print_exc()
        return {'success': False, 'error': f'Errore wave 1D: {e}'}


# =============================================================================
# EQUAZIONE DI LAPLACE 2D
# =============================================================================

def solve_laplace_2d(Lx: float = 1.0, Ly: float = 1.0,
                     nx: int = 50, ny: int = 50,
                     bc_top_str: str = 'sin(pi*x/Lx)',
                     bc_bottom_str: str = '0',
                     bc_left_str: str = '0',
                     bc_right_str: str = '0',
                     max_iter: int = 5000,
                     tol: float = 1e-6,
                     omega: float = 1.5) -> Dict[str, Any]:
    """
    Risolve u_xx + u_yy = 0 su [0,Lx]×[0,Ly] con condizioni al bordo Dirichlet.
    Metodo: SOR (Successive Over-Relaxation).
    """
    try:
        x = np.linspace(0, Lx, nx)
        y = np.linspace(0, Ly, ny)

        # Griglia 2D
        X, Y = np.meshgrid(x, y, indexing='ij')

        # BC (funzioni 1D applicate lungo i bordi)
        # Rileva variabile usata
        bc_top_f = _parse_boundary_func(bc_top_str, 'x')
        bc_bottom_f = _parse_boundary_func(bc_bottom_str, 'x')
        bc_left_f = _parse_boundary_func(bc_left_str, 'y')
        bc_right_f = _parse_boundary_func(bc_right_str, 'y')

        # Inizializza u con media dei bordi (per velocizzare convergenza)
        u = np.zeros((nx, ny))

        # BC sui bordi
        u[:, 0] = _evaluate_func(bc_bottom_f, x)  # y = 0
        u[:, -1] = _evaluate_func(bc_top_f, x)    # y = Ly
        u[0, :] = _evaluate_func(bc_left_f, y)    # x = 0
        u[-1, :] = _evaluate_func(bc_right_f, y)  # x = Lx

        # SOR
        dx2 = (Lx / (nx - 1)) ** 2
        dy2 = (Ly / (ny - 1)) ** 2

        converged = False
        iterations = 0

        for it in range(max_iter):
            u_old = u.copy()
            for i in range(1, nx - 1):
                for j in range(1, ny - 1):
                    # Gauss-Seidel update
                    u_gs = (
                        (u[i+1, j] + u[i-1, j]) * dy2 +
                        (u[i, j+1] + u[i, j-1]) * dx2
                    ) / (2 * (dx2 + dy2))

                    # SOR relaxation
                    u[i, j] = (1 - omega) * u[i, j] + omega * u_gs

            # Check convergenza
            err = np.max(np.abs(u - u_old))
            if err < tol:
                converged = True
                iterations = it + 1
                break

        # Plot: superficie 3D + heatmap contour
        plot_data = {
            'is_3d': True,
            'x': x.tolist(),
            'y': y.tolist(),
            'z': u.tolist(),
            'title': f'Laplace 2D (SOR, {iterations} iter)',
            'colorscale': 'Viridis',
            'surface_type': 'surface',
        }

        return {
            'success': True,
            'x': x.tolist(),
            'y': y.tolist(),
            'u': u.tolist(),
            'plot_data': plot_data,
            'method': 'SOR',
            'iterations': iterations,
            'converged': converged,
            'omega': omega,
        }

    except Exception as e:
        traceback.print_exc()
        return {'success': False, 'error': f'Errore Laplace 2D: {e}'}


# =============================================================================
# EQUAZIONE DEL CALORE 2D
# =============================================================================

def solve_heat_2d(alpha: float = 0.1, Lx: float = 1.0, Ly: float = 1.0,
                  T: float = 0.5, nx: int = 40, ny: int = 40, nt: int = 100,
                  u0_str: str = 'sin(pi*x/Lx)*sin(pi*y/Ly)') -> Dict[str, Any]:
    """
    Risolve u_t = α·(u_xx + u_yy) su [0,Lx]×[0,Ly]×[0,T].
    Metodo: schema esplicito FTCS (stabile se α·dt·(1/dx² + 1/dy²) ≤ 1/2).
    BC: u = 0 sui bordi.
    """
    try:
        dx = Lx / (nx - 1)
        dy = Ly / (ny - 1)
        dt = T / nt

        # Stabilità
        r = alpha * dt * (1/dx**2 + 1/dy**2)
        if r > 0.5:
            return {
                'success': False,
                'error': f'Schema esplicito instabile: r = {r:.3f} > 0.5. Riduci dt o aumenta nx/ny.'
            }

        x = np.linspace(0, Lx, nx)
        y = np.linspace(0, Ly, ny)

        # Inizializza u
        u0_f = _parse_boundary_func(u0_str, 'x')  # Non ideale per 2D ma semplice
        try:
            import sympy as sp
            X_sym, Y_sym = sp.symbols('x y', real=True)
            expr = sp.sympify(u0_str, locals={
                'x': X_sym, 'y': Y_sym,
                'sin': sp.sin, 'cos': sp.cos, 'exp': sp.exp,
                'pi': sp.pi,
                'Lx': Lx, 'Ly': Ly,
            })
            u0_lambda = sp.lambdify((X_sym, Y_sym), expr, modules=['numpy'])
            X, Y = np.meshgrid(x, y, indexing='ij')
            u = u0_lambda(X, Y)
            u = np.asarray(u, dtype=float)
        except Exception:
            u = np.zeros((nx, ny))

        # BC: u = 0 sui bordi
        u[0, :] = 0
        u[-1, :] = 0
        u[:, 0] = 0
        u[:, -1] = 0

        # Salva snapshot periodici (per non appesantire)
        snapshot_every = max(1, nt // 50)
        U_snapshots = [u.copy()]
        t_snapshots = [0.0]

        # Iterazioni
        for n in range(nt):
            u_new = u.copy()
            u_new[1:-1, 1:-1] = u[1:-1, 1:-1] + alpha * dt * (
                (u[2:, 1:-1] - 2*u[1:-1, 1:-1] + u[:-2, 1:-1]) / dx**2 +
                (u[1:-1, 2:] - 2*u[1:-1, 1:-1] + u[1:-1, :-2]) / dy**2
            )
            # BC
            u_new[0, :] = 0
            u_new[-1, :] = 0
            u_new[:, 0] = 0
            u_new[:, -1] = 0
            u = u_new

            if (n + 1) % snapshot_every == 0 or n == nt - 1:
                U_snapshots.append(u.copy())
                t_snapshots.append((n + 1) * dt)

        # Plot: superficie 3D dell'ultimo snapshot + animazione opzionale
        plot_data = {
            'is_3d': True,
            'x': x.tolist(),
            'y': y.tolist(),
            'z': u.tolist(),
            'title': f'Calore 2D a t = {T:.3f} (α = {alpha})',
            'colorscale': 'Inferno',
            'surface_type': 'surface',
        }

        return {
            'success': True,
            'x': x.tolist(),
            'y': y.tolist(),
            'u_final': u.tolist(),
            'snapshots': [s.tolist() for s in U_snapshots],
            't_snapshots': t_snapshots,
            'plot_data': plot_data,
            'method': 'FTCS (esplicito)',
            'r': r,
            'stability': f'r = {r:.3f} ≤ 0.5',
        }

    except Exception as e:
        traceback.print_exc()
        return {'success': False, 'error': f'Errore heat 2D: {e}'}


# =============================================================================
# EQUAZIONE DEL TRASPORTO 1D
# =============================================================================

def solve_transport_1d(c: float = 1.0, L: float = 1.0, T: float = 1.0,
                       nx: int = 100, nt: int = 100,
                       u0_str: str = 'exp(-100*(x-0.3)^2)',
                       u_left_str: str = '0') -> Dict[str, Any]:
    """
    Risolve u_t + c·u_x = 0 con schema Upwind.
    """
    try:
        dx = L / (nx - 1)
        dt = T / nt

        # CFL
        C = c * dt / dx
        if C > 1:
            return {
                'success': False,
                'error': f'CFL violata: C = {C:.3f} > 1. Riduci dt.'
            }

        x = np.linspace(0, L, nx)

        # Condizione iniziale
        u0_f = _parse_boundary_func(u0_str, 'x')
        if u0_f is None:
            return {'success': False, 'error': 'Condizione iniziale non valida'}

        u = _evaluate_func(u0_f, x)

        # BC sinistro
        u_left_f = _parse_boundary_func(u_left_str, 'x')
        u_left_val = _evaluate_func(u_left_f, np.array([0.0]))[0] if u_left_f else 0.0

        # Salva storia
        U = np.zeros((nt + 1, nx))
        U[0] = u.copy()

        t_arr = np.linspace(0, T, nt + 1)

        # Upwind: se c > 0, u^{n+1}_i = u^n_i - C·(u^n_i - u^n_{i-1})
        if c > 0:
            for n in range(nt):
                u_new = u.copy()
                for i in range(1, nx):
                    u_new[i] = u[i] - C * (u[i] - u[i-1])
                u_new[0] = u_left_val
                u = u_new
                U[n + 1] = u.copy()
        else:
            # c < 0: upwind da destra
            for n in range(nt):
                u_new = u.copy()
                for i in range(nx - 1):
                    u_new[i] = u[i] - C * (u[i+1] - u[i])
                u_new[-1] = u_left_val
                u = u_new
                U[n + 1] = u.copy()

        plot_data = _build_heatmap_animation(
            x.tolist(), t_arr.tolist(), U.tolist(),
            title=f'Trasporto 1D: u_t + {c}·u_x = 0',
            x_label='x', y_label='t'
        )

        return {
            'success': True,
            'x': x.tolist(),
            't': t_arr.tolist(),
            'u': U.tolist(),
            'plot_data': plot_data,
            'method': 'Upwind',
            'dx': dx,
            'dt': dt,
            'C': C,
        }

    except Exception as e:
        traceback.print_exc()
        return {'success': False, 'error': f'Errore transport 1D: {e}'}


# =============================================================================
# COSTRUZIONE PLOT
# =============================================================================

def _build_heatmap_animation(x: List[float], t: List[float],
                              U: List[List[float]],
                              title: str = 'PDE',
                              x_label: str = 'x',
                              y_label: str = 't') -> Dict[str, Any]:
    """
    Costruisce un plot_data con heatmap + slider temporale.
    """
    # U è (nt+1) × nx
    U_arr = np.array(U)

    # Frame per animazione
    frames = []
    for i, t_val in enumerate(t):
        frames.append({
            'name': f't={t_val:.3f}',
            'data': [{
                'z': U_arr[i].tolist(),
                'x': x,
                'type': 'heatmap',
                'colorscale': 'Viridis',
                'showscale': True,
            }],
        })

    # Traccia iniziale
    traces = [{
        'z': U_arr[0].tolist(),
        'x': x,
        'type': 'heatmap',
        'colorscale': 'Viridis',
        'showscale': True,
        'hovertemplate': f'{x_label}: %{{x:.3f}}<br>u: %{{z:.4f}}<extra></extra>',
    }]

    return {
        'is_3d': False,
        'is_pde_animation': True,
        'traces': traces,
        'frames': frames,
        'slider_steps': [
            {'label': f'{tv:.3f}', 'method': 'animate', 'args': [[f't={tv:.3f}']]}
            for tv in t
        ],
        'title': title,
        'x': x,
        'y': t,
        'z': U,
        'multi_trace': True,
        'show_legend': False,
    }


# =============================================================================
# API UNIFICATA
# =============================================================================

def solve_pde_numeric(pde_type: str, params: Dict[str, Any]) -> Dict[str, Any]:
    """
    API unificata per il risolutore PDE numerico.

    pde_type: 'heat_1d', 'wave_1d', 'laplace_2d', 'heat_2d', 'transport_1d'
    params: dict con parametri specifici
    """
    try:
        if pde_type == 'heat_1d':
            return solve_heat_1d(
                alpha=float(params.get('alpha', 0.01)),
                L=float(params.get('L', 1.0)),
                T=float(params.get('T', 0.5)),
                nx=int(params.get('nx', 50)),
                nt=int(params.get('nt', 200)),
                u0_str=params.get('u0', 'sin(pi*x/L)'),
                u_left_str=params.get('u_left', '0'),
                u_right_str=params.get('u_right', '0'),
            )
        elif pde_type == 'wave_1d':
            return solve_wave_1d(
                c=float(params.get('c', 1.0)),
                L=float(params.get('L', 1.0)),
                T=float(params.get('T', 2.0)),
                nx=int(params.get('nx', 100)),
                nt=int(params.get('nt', 300)),
                u0_str=params.get('u0', 'sin(pi*x/L)'),
                v0_str=params.get('v0', '0'),
                u_left_str=params.get('u_left', '0'),
                u_right_str=params.get('u_right', '0'),
            )
        elif pde_type == 'laplace_2d':
            return solve_laplace_2d(
                Lx=float(params.get('Lx', 1.0)),
                Ly=float(params.get('Ly', 1.0)),
                nx=int(params.get('nx', 50)),
                ny=int(params.get('ny', 50)),
                bc_top_str=params.get('bc_top', 'sin(pi*x/Lx)'),
                bc_bottom_str=params.get('bc_bottom', '0'),
                bc_left_str=params.get('bc_left', '0'),
                bc_right_str=params.get('bc_right', '0'),
                max_iter=int(params.get('max_iter', 5000)),
                tol=float(params.get('tol', 1e-6)),
                omega=float(params.get('omega', 1.5)),
            )
        elif pde_type == 'heat_2d':
            return solve_heat_2d(
                alpha=float(params.get('alpha', 0.1)),
                Lx=float(params.get('Lx', 1.0)),
                Ly=float(params.get('Ly', 1.0)),
                T=float(params.get('T', 0.5)),
                nx=int(params.get('nx', 40)),
                ny=int(params.get('ny', 40)),
                nt=int(params.get('nt', 100)),
                u0_str=params.get('u0', 'sin(pi*x/Lx)*sin(pi*y/Ly)'),
            )
        elif pde_type == 'transport_1d':
            return solve_transport_1d(
                c=float(params.get('c', 1.0)),
                L=float(params.get('L', 1.0)),
                T=float(params.get('T', 1.0)),
                nx=int(params.get('nx', 100)),
                nt=int(params.get('nt', 100)),
                u0_str=params.get('u0', 'exp(-100*(x-0.3)^2)'),
                u_left_str=params.get('u_left', '0'),
            )
        else:
            return {'success': False, 'error': f'Tipo PDE non supportato: {pde_type}'}
    except Exception as e:
        traceback.print_exc()
        return {'success': False, 'error': f'Errore: {e}'}


# =============================================================================
# TEST
# =============================================================================

if __name__ == '__main__':
    print("=" * 70)
    print("TEST: Equazione del calore 1D")
    print("=" * 70)
    r = solve_heat_1d(alpha=0.01, L=1.0, T=0.5, nx=30, nt=100)
    print(f"Success: {r.get('success')}")
    print(f"Method:  {r.get('method')}")
    print(f"Stabilità: {r.get('stability')}")
    if r.get('success'):
        print(f"Shape u: {np.array(r['u']).shape}")

    print("\n" + "=" * 70)
    print("TEST: Equazione delle onde 1D")
    print("=" * 70)
    r = solve_wave_1d(c=1.0, L=1.0, T=2.0, nx=50, nt=200)
    print(f"Success: {r.get('success')}")
    print(f"Method:  {r.get('method')}")
    print(f"CFL:     {r.get('C')}")
    if r.get('success'):
        print(f"Shape u: {np.array(r['u']).shape}")

    print("\n" + "=" * 70)
    print("TEST: Laplace 2D")
    print("=" * 70)
    r = solve_laplace_2d(nx=20, ny=20, max_iter=1000)
    print(f"Success:   {r.get('success')}")
    print(f"Method:    {r.get('method')}")
    print(f"Converged: {r.get('converged')} in {r.get('iterations')} iter")
    if r.get('success'):
        print(f"Shape u: {np.array(r['u']).shape}")

    print("\n" + "=" * 70)
    print("TEST: Calore 2D")
    print("=" * 70)
    r = solve_heat_2d(alpha=0.1, T=0.5, nx=20, ny=20, nt=100)
    print(f"Success: {r.get('success')}")
    print(f"Method:  {r.get('method')}")
    print(f"Stabilità: {r.get('stability')}")
    if r.get('success'):
        print(f"Snapshots: {len(r.get('snapshots', []))}")

    print("\n" + "=" * 70)
    print("TEST: Trasporto 1D")
    print("=" * 70)
    r = solve_transport_1d(c=1.0, L=1.0, T=1.0, nx=50, nt=100)
    print(f"Success: {r.get('success')}")
    print(f"Method:  {r.get('method')}")
    print(f"CFL:     {r.get('C')}")
    if r.get('success'):
        print(f"Shape u: {np.array(r['u']).shape}")

    print("\n" + "=" * 70)
    print("TUTTI I TEST COMPLETATI")
    print("=" * 70)