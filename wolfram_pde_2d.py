"""
Risolutore di PDE 2D via Wolfram Engine (NDSolve).

Supporta:
- Equazione del calore 2D: u_t = α·(u_xx + u_yy)
- Equazione delle onde 2D: u_tt = c²·(u_xx + u_yy)
- Laplace 2D: u_xx + u_yy = 0
- Poisson 2D: u_xx + u_yy = f(x,y)
- Reazione-diffusione: u_t = D·(u_xx + u_yy) + R(u)

Condizioni:
- Dirichlet (u = valore sui bordi)

Output:
- Griglia di valori u(x,y) o u(x,y,t)
- Heatmap 2D + animazione con slider temporale
- Superficie 3D per PDE stazionarie

Note:
- La soluzione NDSolve viene salvata in una variabile di sessione `solPDE`
  per evitare di serializzare `InterpolatingFunction` in stringa.
"""

import re
import traceback
from typing import Dict, Any, Optional, List


def _get_wolfram_session():
    """Recupera la sessione Wolfram attiva dal bridge."""
    try:
        from wolfram_bridge import _wolfram_session, WOLFRAM_AVAILABLE
        if WOLFRAM_AVAILABLE and _wolfram_session is not None:
            return _wolfram_session
    except Exception:
        pass
    return None


def _substitute_params(expr_str: str, params: Dict[str, Any]) -> str:
    """
    Sostituisce i placeholder (Lx, Ly, T, alpha, c, D_coef, ...) con i
    loro valori numerici in una stringa di espressione.

    Usa regex con word boundary per evitare di sostituire 'L' dentro 'Lx'.
    """
    if not expr_str:
        return '0'

    s = str(expr_str)

    # Valori numerici da sostituire (l'ordine non conta grazie a \b)
    subs = {
        'Lx': params.get('Lx', 1.0),
        'Ly': params.get('Ly', 1.0),
        'T': params.get('T', 1.0),
        'alpha': params.get('alpha', 0.01),
        'c': params.get('c', 1.0),
        'D_coef': params.get('D_coef', 0.01),
        'D': params.get('D_coef', 0.01),  # alias comune
    }

    # Sostituisci ciascun placeholder con il suo valore numerico
    for key, val in subs.items():
        # \b garantisce che 'Lx' non venga sostituito dentro 'Lxyz'
        s = re.sub(rf'\b{re.escape(key)}\b', str(val), s)

    return s

def _python_to_wolfram(expr_str: str) -> str:
    """
    Conversione semplificata Python → Wolfram per i casi comuni.
    Gestisce funzioni annidate con un semplice algoritmo a stack.
    """
    if not expr_str:
        return '0'
    
    s = str(expr_str)
    
    # Costanti
    s = re.sub(r'\bpi\b', 'Pi', s)
    s = re.sub(r'(?<![a-zA-Z])e(?![a-zA-Z])', 'E', s)
    
    # Funzioni (ordinate per lunghezza decrescente per gestire 'asin' prima di 'sin')
    function_map = [
        ('asin', 'ArcSin'), ('acos', 'ArcCos'), ('atan', 'ArcTan'),
        ('asec', 'ArcSec'), ('acsc', 'ArcCsc'), ('acot', 'ArcCot'),
        ('sinh', 'Sinh'), ('cosh', 'Cosh'), ('tanh', 'Tanh'),
        ('sech', 'Sech'), ('csch', 'Csch'), ('coth', 'Coth'),
        ('asinh', 'ArcSinh'), ('acosh', 'ArcCosh'), ('atanh', 'ArcTanh'),
        ('asech', 'ArcSech'), ('acsch', 'ArcCsch'), ('acoth', 'ArcCoth'),
        ('sqrt', 'Sqrt'), ('cbrt', 'CubeRoot'), ('abs', 'Abs'),
        ('sin', 'Sin'), ('cos', 'Cos'), ('tan', 'Tan'),
        ('sec', 'Sec'), ('csc', 'Csc'), ('cot', 'Cot'),
        ('exp', 'Exp'), ('log', 'Log'), ('ln', 'Log'),
    ]
    
    for py_name, wl_name in function_map:
        # Trova 'py_name' seguito da '(' e converti la coppia corrispondente
        pattern = re.compile(rf'(?<![a-zA-Z]){re.escape(py_name)}\s*\(')
        while True:
            m = pattern.search(s)
            if not m:
                break
            # Trova la parentesi di chiusura bilanciata
            start_paren = m.end() - 1  # posizione della '('
            depth = 0
            end_paren = -1
            for i in range(start_paren, len(s)):
                if s[i] == '(':
                    depth += 1
                elif s[i] == ')':
                    depth -= 1
                    if depth == 0:
                        end_paren = i
                        break
            if end_paren == -1:
                break  # parentesi non bilanciate, evita loop infinito
            
            # Ricostruisci: sostituisci 'py_name(' con 'wl_name[' e ')' con ']'
            before = s[:m.start()]
            inner = s[start_paren+1:end_paren]
            after = s[end_paren+1:]
            s = f"{before}{wl_name}[{inner}]{after}"
    
    # ** → ^
    s = s.replace('**', '^')
    
    return s

def solve_pde_2d_wolfram(pde_type: str, params: Dict[str, Any]) -> Dict[str, Any]:
    """
    Risolve una PDE 2D via Wolfram NDSolve.

    Parametri
    ---------
    pde_type : str
        'heat', 'wave', 'laplace', 'poisson', 'reaction_diffusion'
    params : dict
        Parametri specifici del tipo

    Ritorna
    -------
    dict con success, plot_data, stats, ecc.
    """
    session = _get_wolfram_session()
    if session is None:
        return {
            'success': False,
            'error': 'Wolfram Engine non disponibile. Verifica la licenza e riavvia.',
        }

    try:
        from wolframclient.language import wl, wlexpr

        # ---------------------------------------------------------------------
        # Estrai parametri comuni
        # ---------------------------------------------------------------------
        Lx = float(params.get('Lx', 1.0))
        Ly = float(params.get('Ly', 1.0))
        T = float(params.get('T', 1.0))
        nx = int(params.get('nx', 40))
        ny = int(params.get('ny', 40))
        nt = int(params.get('nt', 30))

        # ---------------------------------------------------------------------
        # SOSTITUISCI I PLACEHOLDER CON I VALORI NUMERICI
        # Questo è il fix principale: u0_str, bc_str, f_str, v0_str possono
        # contenere 'Lx', 'Ly', 'T', 'alpha', 'c', 'D_coef' che devono essere
        # sostituiti PRIMA di passarli a NDSolve.
        # ---------------------------------------------------------------------
        u0_str = _python_to_wolfram(_substitute_params(params.get('u0', '0'), params))
        bc_str = _python_to_wolfram(_substitute_params(params.get('bc', '0'), params))
        f_str  = _python_to_wolfram(_substitute_params(params.get('f', '0'), params))
        v0_str = _python_to_wolfram(_substitute_params(params.get('v0', '0'), params))

        # Per la reazione-diffusione, il placeholder 'u' va sostituito con 'u[x,y,t]'
        # DOPO la sostituzione dei parametri numerici
        reaction_raw = params.get('reaction', 'u * (1 - u)')
        reaction_substituted = _substitute_params(reaction_raw, params)

        # ---------------------------------------------------------------------
        # Costruisci il comando NDSolve in Wolfram Language
        # ---------------------------------------------------------------------

        if pde_type == 'heat':
            alpha = float(params.get('alpha', 0.01))

            pde_eq = f"D[u[x,y,t], t] == {alpha} * (D[u[x,y,t], x, x] + D[u[x,y,t], y, y])"
            ic = f"u[x, y, 0] == {u0_str}"
            bc_x0 = f"u[0, y, t] == {bc_str}"
            bc_xL = f"u[{Lx}, y, t] == {bc_str}"
            bc_y0 = f"u[x, 0, t] == {bc_str}"
            bc_yL = f"u[x, {Ly}, t] == {bc_str}"

            wl_cmd = (
                f"NDSolve["
                f"{{{pde_eq}, {ic}, "
                f"{bc_x0}, {bc_xL}, {bc_y0}, {bc_yL}}}, "
                f"u, "
                f"{{x, 0, {Lx}}}, {{y, 0, {Ly}}}, {{t, 0, {T}}}"
                f"]"
            )
            cmd_type = 'time_dependent'

        elif pde_type == 'wave':
            c = float(params.get('c', 1.0))

            pde_eq = f"D[u[x,y,t], t, t] == {c}^2 * (D[u[x,y,t], x, x] + D[u[x,y,t], y, y])"
            ic = f"u[x, y, 0] == {u0_str}"
            ic_v = f"Derivative[0, 0, 1][u][x, y, 0] == {v0_str}"
            bc_x0 = f"u[0, y, t] == {bc_str}"
            bc_xL = f"u[{Lx}, y, t] == {bc_str}"
            bc_y0 = f"u[x, 0, t] == {bc_str}"
            bc_yL = f"u[x, {Ly}, t] == {bc_str}"

            wl_cmd = (
                f"NDSolve["
                f"{{{pde_eq}, {ic}, {ic_v}, "
                f"{bc_x0}, {bc_xL}, {bc_y0}, {bc_yL}}}, "
                f"u, "
                f"{{x, 0, {Lx}}}, {{y, 0, {Ly}}}, {{t, 0, {T}}}"
                f"]"
            )
            cmd_type = 'time_dependent'

        elif pde_type == 'laplace':
            pde_eq = "D[u[x,y], x, x] + D[u[x,y], y, y] == 0"
            bc_x0 = f"u[0, y] == {bc_str}"
            bc_xL = f"u[{Lx}, y] == {bc_str}"
            bc_y0 = f"u[x, 0] == {bc_str}"
            bc_yL = f"u[x, {Ly}] == {bc_str}"

            wl_cmd = (
                f"NDSolve["
                f"{{{pde_eq}, "
                f"{bc_x0}, {bc_xL}, {bc_y0}, {bc_yL}}}, "
                f"u, "
                f"{{x, 0, {Lx}}}, {{y, 0, {Ly}}}"
                f"]"
            )
            cmd_type = 'stationary'

        elif pde_type == 'poisson':
            pde_eq = f"D[u[x,y], x, x] + D[u[x,y], y, y] == {f_str}"
            bc_x0 = f"u[0, y] == {bc_str}"
            bc_xL = f"u[{Lx}, y] == {bc_str}"
            bc_y0 = f"u[x, 0] == {bc_str}"
            bc_yL = f"u[x, {Ly}] == {bc_str}"

            wl_cmd = (
                f"NDSolve["
                f"{{{pde_eq}, "
                f"{bc_x0}, {bc_xL}, {bc_y0}, {bc_yL}}}, "
                f"u, "
                f"{{x, 0, {Lx}}}, {{y, 0, {Ly}}}"
                f"]"
            )
            cmd_type = 'stationary'

        elif pde_type == 'reaction_diffusion':
            D_coef = float(params.get('D_coef', 0.01))

            # Sostituisci 'u' con 'u[x,y,t]' NEL termine di reazione.
            # Attenzione: 'u' appare anche in 'u[x,y,t]' → usa regex con word boundary
            # per sostituire solo la 'u' isolata, non quella già in 'u[x,y,t]'.
            reaction_substituted = _substitute_params(reaction_raw, params)
            reaction_wl = _python_to_wolfram(reaction_substituted)
            reaction_wl = re.sub(r'\bu\b', 'u[x,y,t]', reaction_wl)
            # Se la reazione conteneva già 'u[x,y,t]', la regex non l'ha toccata
            # perché \b non matcha tra 'u' e '['.

            pde_eq = (
                f"D[u[x,y,t], t] == {D_coef} * (D[u[x,y,t], x, x] + D[u[x,y,t], y, y]) "
                f"+ {reaction_wl}"
            )
            ic = f"u[x, y, 0] == {u0_str}"
            bc_x0 = f"u[0, y, t] == {bc_str}"
            bc_xL = f"u[{Lx}, y, t] == {bc_str}"
            bc_y0 = f"u[x, 0, t] == {bc_str}"
            bc_yL = f"u[x, {Ly}, t] == {bc_str}"

            wl_cmd = (
                f"NDSolve["
                f"{{{pde_eq}, {ic}, "
                f"{bc_x0}, {bc_xL}, {bc_y0}, {bc_yL}}}, "
                f"u, "
                f"{{x, 0, {Lx}}}, {{y, 0, {Ly}}}, {{t, 0, {T}}}"
                f"]"
            )
            cmd_type = 'time_dependent'

        else:
            return {'success': False, 'error': f'Tipo PDE non supportato: {pde_type}'}

        # ---------------------------------------------------------------------
        # Esegui NDSolve e salva il risultato in una variabile di sessione
        # ---------------------------------------------------------------------
        print(f"\n{'='*70}")
        print(f"[wolfram_pde_2d] PDE: {pde_type}")
        print(f"[wolfram_pde_2d] u0 sostituito: {u0_str}")
        print(f"[wolfram_pde_2d] bc sostituito: {bc_str}")
        print(f"[wolfram_pde_2d] Comando:\n{wl_cmd}")
        print(f"{'='*70}\n")

        # Timeout NDSolve: se non converge in 60s, abortisci
        # (Wolfram non ha timeout nativo, ma possiamo limitare il tempo
        #  tramite l'opzione TimeConstraint, se supportata)
        wl_cmd_with_timeout = wl_cmd.replace(
            "NDSolve[",
            "TimeConstrained[NDSolve[", 1
        ) + ", 60]"

        full_cmd = (
            f"Clear[x, y, t, u, solPDE]; "
            f"solPDE = {wl_cmd_with_timeout}; "
            f"If[ListQ[solPDE] && Length[solPDE] > 0, \"OK\", \"FAIL\"]"
        )

        try:
            status = session.evaluate(wlexpr(full_cmd))
            status_str = str(status).strip().strip('"')

            print(f"[wolfram_pde_2d] Status NDSolve: {status_str}")

            if status_str != 'OK':
                return {
                    'success': False,
                    'error': (
                        'NDSolve non ha prodotto una soluzione valida. '
                        'Verifica le condizioni al bordo, la condizione iniziale '
                        'e che i parametri siano compatibili (es. Lx, Ly, T numerici).'
                    ),
                    'raw_wolfram': status_str[:500],
                    'command_sent': wl_cmd,
                }
        except Exception as e:
            print(f"[wolfram_pde_2d] Errore NDSolve: {e}")
            traceback.print_exc()
            return {
                'success': False,
                'error': f'Errore NDSolve: {e}',
                'command_sent': wl_cmd,
            }

        # ---------------------------------------------------------------------
        # Estrai i dati dalla soluzione salvata in solPDE
        # ---------------------------------------------------------------------
        if cmd_type == 'stationary':
            plot_data = _extract_stationary_solution(session, Lx, Ly, nx, ny)
        else:
            plot_data = _extract_time_dependent_solution(
                session, Lx, Ly, T, nx, ny, nt
            )

        if plot_data is None or not plot_data:
            return {
                'success': False,
                'error': 'Estrazione dati dalla soluzione fallita',
            }

        return {
            'success': True,
            'plot_data': plot_data,
            'method': f'Wolfram NDSolve ({cmd_type})',
            'engine': 'wolfram',
        }

    except Exception as e:
        traceback.print_exc()
        return {
            'success': False,
            'error': f'Errore NDSolve: {e}',
        }


# =============================================================================
# ESTRAZIONE DATI (usa solPDE dalla sessione Wolfram)
# =============================================================================

def _extract_stationary_solution(session, Lx, Ly, nx, ny):
    """
    Estrae u(x, y) da solPDE (variabile di sessione).
    Genera un plot_data per superficie 3D.
    """
    from wolframclient.language import wl, wlexpr

    xs = [i * Lx / (nx - 1) for i in range(nx)]
    ys = [j * Ly / (ny - 1) for j in range(ny)]

    wl_cmd = (
        f"Table["
        f"u[x, y] /. First[solPDE], "
        f"{{x, 0, {Lx}, {Lx}/({nx}-1)}}, "
        f"{{y, 0, {Ly}, {Ly}/({ny}-1)}}"
        f"]"
    )

    print(f"[wolfram_pde_2d] Estrazione stazionaria")

    try:
        values = session.evaluate(wlexpr(wl_cmd))
        print(f"[wolfram_pde_2d] Valori estratti (primi 100 char): {str(values)[:100]}")

        z_grid = _convert_wolfram_array(values, nx, ny)

        return {
            'is_3d': True,
            'x': xs,
            'y': ys,
            'z': z_grid,
            'title': 'Soluzione PDE 2D (Wolfram NDSolve)',
            'colorscale': 'Viridis',
            'surface_type': 'surface',
        }
    except Exception as e:
        print(f"[wolfram_pde_2d] Errore estrazione stazionaria: {e}")
        traceback.print_exc()
        return None


def _extract_time_dependent_solution(session, Lx, Ly, T, nx, ny, nt):
    """
    Estrae u(x, y, t) da solPDE (variabile di sessione).
    Genera heatmap + animazione con slider temporale.
    """
    from wolframclient.language import wl, wlexpr

    xs = [i * Lx / (nx - 1) for i in range(nx)]
    ys = [j * Ly / (ny - 1) for j in range(ny)]
    ts = [k * T / (nt - 1) for k in range(nt)]

    wl_cmd = (
        f"Table["
        f"Table["
        f"u[x, y, t] /. First[solPDE], "
        f"{{x, 0, {Lx}, {Lx}/({nx}-1)}}, "
        f"{{y, 0, {Ly}, {Ly}/({ny}-1)}}"
        f"], "
        f"{{t, 0, {T}, {T}/({nt}-1)}}"
        f"]"
    )

    print(f"[wolfram_pde_2d] Estrazione tempo-dipendente")

    try:
        values = session.evaluate(wlexpr(wl_cmd))
        print(f"[wolfram_pde_2d] Valori estratti (primi 100 char): {str(values)[:100]}")

        frames_data = _convert_wolfram_array_3d(values, nt, nx, ny)

        # Costruisci frames per animazione Plotly
        frames = []
        for k, t_val in enumerate(ts):
            frames.append({
                'name': f't={t_val:.3f}',
                'data': [{
                    'z': frames_data[k],
                    'x': xs,
                    'y': ys,
                    'type': 'heatmap',
                    'colorscale': 'Viridis',
                    'showscale': True,
                }],
            })

        traces = [{
            'z': frames_data[0],
            'x': xs,
            'y': ys,
            'type': 'heatmap',
            'colorscale': 'Viridis',
            'showscale': True,
            'hovertemplate': 'x: %{x:.3f}<br>y: %{y:.3f}<br>u: %{z:.4f}<extra></extra>',
        }]

        slider_steps = [
            {'label': f'{tv:.3f}', 'method': 'animate', 'args': [[f't={tv:.3f}']]}
            for tv in ts
        ]

        return {
            'is_3d': False,
            'is_pde_animation': True,
            'traces': traces,
            'frames': frames,
            'slider_steps': slider_steps,
            'title': 'PDE 2D tempo-dipendente (Wolfram NDSolve)',
            'x': xs,
            'y': ys,
            'multi_trace': True,
            'show_legend': False,
        }
    except Exception as e:
        print(f"[wolfram_pde_2d] Errore estrazione tempo-dipendente: {e}")
        traceback.print_exc()
        return None


# =============================================================================
# CONVERSIONE ARRAY WOLFRAM → PYTHON
# =============================================================================

def _convert_wolfram_array(values, nx, ny):
    """
    Converte un oggetto Wolfram (Table 2D) in una lista Python.
    Usa l'accesso per indice sul risultato restituito dalla sessione.
    """
    try:
        grid = []
        for i in range(nx):
            row = []
            for j in range(ny):
                try:
                    v = values[i][j]
                    row.append(float(v))
                except Exception:
                    row.append(0.0)
            grid.append(row)
        return grid
    except Exception as e:
        print(f"[wolfram_pde_2d] Errore conversione 2D: {e}")
        return [[0.0] * ny for _ in range(nx)]


def _convert_wolfram_array_3d(values, nt, nx, ny):
    """
    Converte un oggetto Wolfram (Table 3D) in lista Python annidata.
    """
    try:
        result = []
        for k in range(nt):
            grid = []
            for i in range(nx):
                row = []
                for j in range(ny):
                    try:
                        v = values[k][i][j]
                        row.append(float(v))
                    except Exception:
                        row.append(0.0)
                grid.append(row)
            result.append(grid)
        return result
    except Exception as e:
        print(f"[wolfram_pde_2d] Errore conversione 3D: {e}")
        return [[[0.0] * ny for _ in range(nx)] for _ in range(nt)]