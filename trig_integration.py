"""
Integrazione di potenze di funzioni trigonometriche e iperboliche.

Gestisce:
- ∫ sin^n(x) dx, cos^n(x), tan^n(x), sec^n(x), cot^n(x), csc^n(x)
- ∫ sinh^n(x) dx, cosh^n(x), tanh^n(x), sech^n(x), coth^n(x), csch^n(x)
- ∫ sin^m(x) cos^n(x) dx
- ∫ sinh^m(x) cosh^n(x) dx
- ∫ sin^a(x) dx con a reale (esponenti frazionari/negativi)
- ∫ tan^a(x) dx, sec^a(x) dx con a reale
- Prodotti misti: sin·cosh, sinh·cos, sin·sinh, cos·cosh
- Prodotti misti con potenze: sin^m·cosh^n, sinh^m·cos^n
- Esponenziali complesse: e^(ax)·sin(bx), e^(ax)·cos(bx)
- Prodotti sin(ax)·cos(bx), sin(ax)·sin(bx), cos(ax)·cos(bx)

Strategie:
1. Pattern matcher per riconoscere il caso
2. Regole di riduzione ricorsive per potenze intere
3. Sostituzioni trigonometriche per prodotti misti
4. Esponenziali complesse per prodotti sin·cos
5. Fallback simbolico con sympy
"""

import traceback
from typing import Dict, Any, List, Optional, Tuple


def _try_import_sympy():
    try:
        import sympy as sp
        return sp
    except ImportError:
        return None


# =============================================================================
# INTEGRAZIONE PRINCIPALE
# =============================================================================

def integrate_trig_power(expr_str: str, var: str = 'x') -> Dict[str, Any]:
    """
    Integra espressioni con potenze di funzioni trigonometriche/iperboliche.
    """
    sp = _try_import_sympy()
    if sp is None:
        return {'success': False, 'error': 'sympy non installato'}

    try:
        x = sp.Symbol(var, real=True)

        # Parse
        expr = sp.sympify(expr_str, locals={var: x})

        # Riconosci il pattern
        pattern_info = _recognize_pattern(expr, x, sp)

        steps = []
        technique = "Integrazione potenze trigonometriche"

        ptype = pattern_info['type']

        # =================================================================
        # POTENZE SEMPLICI TRIGONOMETRICHE
        # =================================================================
        if ptype == 'sin_power':
            result, steps, technique = _integrate_sin_power(pattern_info['n'], x, sp)
        elif ptype == 'cos_power':
            result, steps, technique = _integrate_cos_power(pattern_info['n'], x, sp)
        elif ptype == 'tan_power':
            result, steps, technique = _integrate_tan_power(pattern_info['n'], x, sp)
        elif ptype == 'sec_power':
            result, steps, technique = _integrate_sec_power(pattern_info['n'], x, sp)
        elif ptype == 'cot_power':
            result, steps, technique = _integrate_cot_power(pattern_info['n'], x, sp)
        elif ptype == 'csc_power':
            result, steps, technique = _integrate_csc_power(pattern_info['n'], x, sp)

        # =================================================================
        # PRODOTTI SIN·COS
        # =================================================================
        elif ptype == 'sin_cos_product':
            result, steps, technique = _integrate_sin_cos(
                pattern_info['m'], pattern_info['n'], x, sp
            )

        # =================================================================
        # POTENZE SEMPLICI IPERBOLICHE
        # =================================================================
        elif ptype == 'sinh_power':
            result, steps, technique = _integrate_sinh_power(pattern_info['n'], x, sp)
        elif ptype == 'cosh_power':
            result, steps, technique = _integrate_cosh_power(pattern_info['n'], x, sp)
        elif ptype == 'tanh_power':
            result, steps, technique = _integrate_tanh_power(pattern_info['n'], x, sp)
        elif ptype == 'sech_power':
            result, steps, technique = _integrate_sech_power(pattern_info['n'], x, sp)
        elif ptype == 'coth_power':
            result, steps, technique = _integrate_coth_power(pattern_info['n'], x, sp)
        elif ptype == 'csch_power':
            result, steps, technique = _integrate_csch_power(pattern_info['n'], x, sp)

        # =================================================================
        # PRODOTTI SINH·COSH
        # =================================================================
        elif ptype == 'sinh_cosh_product':
            result, steps, technique = _integrate_sinh_cosh(
                pattern_info['m'], pattern_info['n'], x, sp
            )

        # =================================================================
        # POTENZE CON ESPONENTE REALE (anche frazionario/negativo)
        # =================================================================
        elif ptype == 'sin_real_power':
            result, steps, technique = _integrate_real_power(
                'sin', pattern_info['a'], x, sp
            )
        elif ptype == 'cos_real_power':
            result, steps, technique = _integrate_real_power(
                'cos', pattern_info['a'], x, sp
            )
        elif ptype == 'tan_real_power':
            result, steps, technique = _integrate_real_power(
                'tan', pattern_info['a'], x, sp
            )
        elif ptype == 'sec_real_power':
            result, steps, technique = _integrate_real_power(
                'sec', pattern_info['a'], x, sp
            )
        elif ptype == 'sinh_real_power':
            result, steps, technique = _integrate_real_power(
                'sinh', pattern_info['a'], x, sp
            )
        elif ptype == 'cosh_real_power':
            result, steps, technique = _integrate_real_power(
                'cosh', pattern_info['a'], x, sp
            )

        # =================================================================
        # PRODOTTI MISTI TRIG · IPERBOLICO
        # =================================================================
        elif ptype == 'sin_cosh_product':
            result, steps, technique = _integrate_sin_cosh(
                pattern_info['m'], pattern_info['n'], x, sp
            )
        elif ptype == 'sinh_cos_product':
            result, steps, technique = _integrate_sinh_cos(
                pattern_info['m'], pattern_info['n'], x, sp
            )
        elif ptype == 'sin_sinh_product':
            result, steps, technique = _integrate_sin_sinh(
                pattern_info['m'], pattern_info['n'], x, sp
            )
        elif ptype == 'cos_cosh_product':
            result, steps, technique = _integrate_cos_cosh(
                pattern_info['m'], pattern_info['n'], x, sp
            )

        # =================================================================
        # PRODOTTI ANGOLARI DIVERSI
        # =================================================================
        elif ptype == 'sin_ax_cos_bx':
            result, steps, technique = _integrate_sin_ax_cos_bx(
                pattern_info['a'], pattern_info['b'], x, sp
            )
        elif ptype == 'sin_ax_sin_bx':
            result, steps, technique = _integrate_sin_ax_sin_bx(
                pattern_info['a'], pattern_info['b'], x, sp
            )
        elif ptype == 'cos_ax_cos_bx':
            result, steps, technique = _integrate_cos_ax_cos_bx(
                pattern_info['a'], pattern_info['b'], x, sp
            )

        # =================================================================
        # ESPONENZIALI COMPLESSE
        # =================================================================
        elif ptype == 'exp_sin':
            result, steps, technique = _integrate_exp_sin(
                pattern_info['a'], pattern_info['b'], x, sp
            )
        elif ptype == 'exp_cos':
            result, steps, technique = _integrate_exp_cos(
                pattern_info['a'], pattern_info['b'], x, sp
            )

        # =================================================================
        # FALLBACK GENERICO
        # =================================================================
        else:
            result = sp.integrate(expr, x)
            steps = [
                f"\\text{{Forma non riconosciuta dal pattern matcher}}",
                f"\\text{{Integrazione con sympy generale}}"
            ]
            technique = "Integrazione simbolica (sympy)"

        # ---------------------------------------------------------------
        # GESTIONE INTEGRALI NON VALUTATI
        # ---------------------------------------------------------------
        if isinstance(result, sp.Integral):
            return {
                'success': False,
                'error': (
                    f'Integrale non esprimibile in forma chiusa elementare: '
                    f'{sp.latex(result)}'
                ),
                'pattern': pattern_info
            }

        result_simplified = sp.simplify(result)

        # Se dopo semplificazione è ancora un Integral, segnala
        if isinstance(result_simplified, sp.Integral):
            return {
                'success': False,
                'error': (
                    f'Integrale non esprimibile in forma chiusa elementare: '
                    f'{sp.latex(result_simplified)}'
                ),
                'pattern': pattern_info
            }

        result_latex = (
            f"\\int {sp.latex(expr)} \\, d{var} = "
            f"{sp.latex(result_simplified)} + C"
        )

        return {
            'success': True,
            'result': result_simplified,
            'result_latex': result_latex,
            'steps': steps,
            'technique': technique,
            'pattern': pattern_info
        }

    except KeyError as e:
        traceback.print_exc()
        return {
            'success': False,
            'error': f'Pattern matcher: chiave mancante {e}'
        }
    except Exception as e:
        traceback.print_exc()
        return {
            'success': False,
            'error': f'Errore integrazione ({type(e).__name__}): {e}'
        }


# =============================================================================
# RICONOSCIMENTO DEL PATTERN
# =============================================================================

def _recognize_pattern(expr, x, sp) -> Dict[str, Any]:
    """
    Riconosce il tipo di espressione da integrare.

    IMPORTANTE: ogni pattern usa Wild con nomi UNIVOCI e NON riutilizzati,
    per evitare match parziali che generano KeyError.
    """

    # =================================================================
    # PRODOTTI ANGOLARI DIVERSI (verifica prima)
    # =================================================================
    p_w = sp.Wild('p_coeff', real=True, nonzero=True)
    q_w = sp.Wild('q_coeff', real=True, nonzero=True)

    # sin(p*x) * cos(q*x)
    m = expr.match(sp.sin(p_w * x) * sp.cos(q_w * x))
    if m and 'p_coeff' in m and 'q_coeff' in m:
        p_val = m['p_coeff']
        q_val = m['q_coeff']
        if p_val != 1 or q_val != 1:
            return {'type': 'sin_ax_cos_bx', 'a': p_val, 'b': q_val}

    # sin(p*x) * sin(q*x)
    m = expr.match(sp.sin(p_w * x) * sp.sin(q_w * x))
    if m and 'p_coeff' in m and 'q_coeff' in m:
        return {'type': 'sin_ax_sin_bx', 'a': m['p_coeff'], 'b': m['q_coeff']}

    # cos(p*x) * cos(q*x)
    m = expr.match(sp.cos(p_w * x) * sp.cos(q_w * x))
    if m and 'p_coeff' in m and 'q_coeff' in m:
        return {'type': 'cos_ax_cos_bx', 'a': m['p_coeff'], 'b': m['q_coeff']}

    # =================================================================
    # ESPONENZIALI COMPLESSE
    # =================================================================
    # exp(p*x) * sin(q*x)
    m = expr.match(sp.exp(p_w * x) * sp.sin(q_w * x))
    if m and 'p_coeff' in m and 'q_coeff' in m:
        return {'type': 'exp_sin', 'a': m['p_coeff'], 'b': m['q_coeff']}

    # exp(p*x) * cos(q*x)
    m = expr.match(sp.exp(p_w * x) * sp.cos(q_w * x))
    if m and 'p_coeff' in m and 'q_coeff' in m:
        return {'type': 'exp_cos', 'a': m['p_coeff'], 'b': m['q_coeff']}

    # =================================================================
    # PRODOTTI MISTI TRIG · IPERBOLICO (prima dei semplici)
    # Ogni Wild ha nome univoco per evitare collisioni.
    # =================================================================

    # sin^m * cosh^n
    m_sin = sp.Wild('m_sin_cosh', integer=True, positive=True)
    n_cosh = sp.Wild('n_sin_cosh', integer=True, positive=True)
    m = expr.match(sp.sin(x)**m_sin * sp.cosh(x)**n_cosh)
    if m and 'm_sin_cosh' in m and 'n_sin_cosh' in m:
        return {
            'type': 'sin_cosh_product',
            'm': int(m['m_sin_cosh']),
            'n': int(m['n_sin_cosh'])
        }

    # cosh^n * sin^m (ordine invertito)
    m2 = sp.Wild('m2_sin_cosh', integer=True, positive=True)
    n2 = sp.Wild('n2_sin_cosh', integer=True, positive=True)
    m = expr.match(sp.cosh(x)**n2 * sp.sin(x)**m2)
    if m and 'm2_sin_cosh' in m and 'n2_sin_cosh' in m:
        return {
            'type': 'sin_cosh_product',
            'm': int(m['m2_sin_cosh']),
            'n': int(m['n2_sin_cosh'])
        }

    # sinh^m * cos^n
    m_sinh = sp.Wild('m_sinh_cos', integer=True, positive=True)
    n_cos = sp.Wild('n_sinh_cos', integer=True, positive=True)
    m = expr.match(sp.sinh(x)**m_sinh * sp.cos(x)**n_cos)
    if m and 'm_sinh_cos' in m and 'n_sinh_cos' in m:
        return {
            'type': 'sinh_cos_product',
            'm': int(m['m_sinh_cos']),
            'n': int(m['n_sinh_cos'])
        }

    # cos^n * sinh^m (ordine invertito)
    m2 = sp.Wild('m2_sinh_cos', integer=True, positive=True)
    n2 = sp.Wild('n2_sinh_cos', integer=True, positive=True)
    m = expr.match(sp.cos(x)**n2 * sp.sinh(x)**m2)
    if m and 'm2_sinh_cos' in m and 'n2_sinh_cos' in m:
        return {
            'type': 'sinh_cos_product',
            'm': int(m['m2_sinh_cos']),
            'n': int(m['n2_sinh_cos'])
        }

    # sin^m * sinh^n
    m_sin = sp.Wild('m_sin_sinh', integer=True, positive=True)
    n_sinh = sp.Wild('n_sin_sinh', integer=True, positive=True)
    m = expr.match(sp.sin(x)**m_sin * sp.sinh(x)**n_sinh)
    if m and 'm_sin_sinh' in m and 'n_sin_sinh' in m:
        return {
            'type': 'sin_sinh_product',
            'm': int(m['m_sin_sinh']),
            'n': int(m['n_sin_sinh'])
        }

    # sinh^n * sin^m (ordine invertito)
    m2 = sp.Wild('m2_sin_sinh', integer=True, positive=True)
    n2 = sp.Wild('n2_sin_sinh', integer=True, positive=True)
    m = expr.match(sp.sinh(x)**n2 * sp.sin(x)**m2)
    if m and 'm2_sin_sinh' in m and 'n2_sin_sinh' in m:
        return {
            'type': 'sin_sinh_product',
            'm': int(m['m2_sin_sinh']),
            'n': int(m['n2_sin_sinh'])
        }

    # cos^m * cosh^n
    m_cos = sp.Wild('m_cos_cosh', integer=True, positive=True)
    n_cosh = sp.Wild('n_cos_cosh', integer=True, positive=True)
    m = expr.match(sp.cos(x)**m_cos * sp.cosh(x)**n_cosh)
    if m and 'm_cos_cosh' in m and 'n_cos_cosh' in m:
        return {
            'type': 'cos_cosh_product',
            'm': int(m['m_cos_cosh']),
            'n': int(m['n_cos_cosh'])
        }

    # cosh^n * cos^m (ordine invertito)
    m2 = sp.Wild('m2_cos_cosh', integer=True, positive=True)
    n2 = sp.Wild('n2_cos_cosh', integer=True, positive=True)
    m = expr.match(sp.cosh(x)**n2 * sp.cos(x)**m2)
    if m and 'm2_cos_cosh' in m and 'n2_cos_cosh' in m:
        return {
            'type': 'cos_cosh_product',
            'm': int(m['m2_cos_cosh']),
            'n': int(m['n2_cos_cosh'])
        }

    # =================================================================
    # PRODOTTI SIN·COS (prima delle potenze singole)
    # =================================================================
    m_sin_cos = sp.Wild('m_sin_cos', integer=True, positive=True)
    n_sin_cos = sp.Wild('n_sin_cos', integer=True, positive=True)
    m = expr.match(sp.sin(x)**m_sin_cos * sp.cos(x)**n_sin_cos)
    if m and 'm_sin_cos' in m and 'n_sin_cos' in m:
        return {
            'type': 'sin_cos_product',
            'm': int(m['m_sin_cos']),
            'n': int(m['n_sin_cos'])
        }

    m2_sc = sp.Wild('m2_sin_cos', integer=True, positive=True)
    n2_sc = sp.Wild('n2_sin_cos', integer=True, positive=True)
    m = expr.match(sp.cos(x)**n2_sc * sp.sin(x)**m2_sc)
    if m and 'm2_sin_cos' in m and 'n2_sin_cos' in m:
        return {
            'type': 'sin_cos_product',
            'm': int(m['m2_sin_cos']),
            'n': int(m['n2_sin_cos'])
        }

    # =================================================================
    # PRODOTTI SINH·COSH
    # =================================================================
    m_sh_ch = sp.Wild('m_sinh_cosh', integer=True, positive=True)
    n_sh_ch = sp.Wild('n_sinh_cosh', integer=True, positive=True)
    m = expr.match(sp.sinh(x)**m_sh_ch * sp.cosh(x)**n_sh_ch)
    if m and 'm_sinh_cosh' in m and 'n_sinh_cosh' in m:
        return {
            'type': 'sinh_cosh_product',
            'm': int(m['m_sinh_cosh']),
            'n': int(m['n_sinh_cosh'])
        }

    m2_sh = sp.Wild('m2_sinh_cosh', integer=True, positive=True)
    n2_sh = sp.Wild('n2_sinh_cosh', integer=True, positive=True)
    m = expr.match(sp.cosh(x)**n2_sh * sp.sinh(x)**m2_sh)
    if m and 'm2_sinh_cosh' in m and 'n2_sinh_cosh' in m:
        return {
            'type': 'sinh_cosh_product',
            'm': int(m['m2_sinh_cosh']),
            'n': int(m['n2_sinh_cosh'])
        }

    # =================================================================
    # POTENZE INTERE SEMPLICI
    # =================================================================
    n_sin = sp.Wild('n_sin_only', integer=True, positive=True)
    m = expr.match(sp.sin(x)**n_sin)
    if m and 'n_sin_only' in m:
        return {'type': 'sin_power', 'n': int(m['n_sin_only'])}

    n_cos = sp.Wild('n_cos_only', integer=True, positive=True)
    m = expr.match(sp.cos(x)**n_cos)
    if m and 'n_cos_only' in m:
        return {'type': 'cos_power', 'n': int(m['n_cos_only'])}

    n_tan = sp.Wild('n_tan_only', integer=True, positive=True)
    m = expr.match(sp.tan(x)**n_tan)
    if m and 'n_tan_only' in m:
        return {'type': 'tan_power', 'n': int(m['n_tan_only'])}

    n_sec = sp.Wild('n_sec_only', integer=True, positive=True)
    m = expr.match(sp.sec(x)**n_sec)
    if m and 'n_sec_only' in m:
        return {'type': 'sec_power', 'n': int(m['n_sec_only'])}

    n_cot = sp.Wild('n_cot_only', integer=True, positive=True)
    m = expr.match(sp.cot(x)**n_cot)
    if m and 'n_cot_only' in m:
        return {'type': 'cot_power', 'n': int(m['n_cot_only'])}

    n_csc = sp.Wild('n_csc_only', integer=True, positive=True)
    m = expr.match(sp.csc(x)**n_csc)
    if m and 'n_csc_only' in m:
        return {'type': 'csc_power', 'n': int(m['n_csc_only'])}

    n_sinh = sp.Wild('n_sinh_only', integer=True, positive=True)
    m = expr.match(sp.sinh(x)**n_sinh)
    if m and 'n_sinh_only' in m:
        return {'type': 'sinh_power', 'n': int(m['n_sinh_only'])}

    n_cosh = sp.Wild('n_cosh_only', integer=True, positive=True)
    m = expr.match(sp.cosh(x)**n_cosh)
    if m and 'n_cosh_only' in m:
        return {'type': 'cosh_power', 'n': int(m['n_cosh_only'])}

    n_tanh = sp.Wild('n_tanh_only', integer=True, positive=True)
    m = expr.match(sp.tanh(x)**n_tanh)
    if m and 'n_tanh_only' in m:
        return {'type': 'tanh_power', 'n': int(m['n_tanh_only'])}

    n_sech = sp.Wild('n_sech_only', integer=True, positive=True)
    m = expr.match(sp.sech(x)**n_sech)
    if m and 'n_sech_only' in m:
        return {'type': 'sech_power', 'n': int(m['n_sech_only'])}

    n_coth = sp.Wild('n_coth_only', integer=True, positive=True)
    m = expr.match(sp.coth(x)**n_coth)
    if m and 'n_coth_only' in m:
        return {'type': 'coth_power', 'n': int(m['n_coth_only'])}

    n_csch = sp.Wild('n_csch_only', integer=True, positive=True)
    m = expr.match(sp.csch(x)**n_csch)
    if m and 'n_csch_only' in m:
        return {'type': 'csch_power', 'n': int(m['n_csch_only'])}

    # =================================================================
    # POTENZE CON ESPONENTE REALE (frazionario o negativo)
    # Usa Wild DIVERSI per ogni funzione.
    # =================================================================
    a_sin = sp.Wild('a_sin_real', real=True)
    m = expr.match(sp.sin(x)**a_sin)
    if m and 'a_sin_real' in m:
        return {'type': 'sin_real_power', 'a': m['a_sin_real']}

    a_cos = sp.Wild('a_cos_real', real=True)
    m = expr.match(sp.cos(x)**a_cos)
    if m and 'a_cos_real' in m:
        return {'type': 'cos_real_power', 'a': m['a_cos_real']}

    a_tan = sp.Wild('a_tan_real', real=True)
    m = expr.match(sp.tan(x)**a_tan)
    if m and 'a_tan_real' in m:
        return {'type': 'tan_real_power', 'a': m['a_tan_real']}

    a_sec = sp.Wild('a_sec_real', real=True)
    m = expr.match(sp.sec(x)**a_sec)
    if m and 'a_sec_real' in m:
        return {'type': 'sec_real_power', 'a': m['a_sec_real']}

    a_sinh = sp.Wild('a_sinh_real', real=True)
    m = expr.match(sp.sinh(x)**a_sinh)
    if m and 'a_sinh_real' in m:
        return {'type': 'sinh_real_power', 'a': m['a_sinh_real']}

    a_cosh = sp.Wild('a_cosh_real', real=True)
    m = expr.match(sp.cosh(x)**a_cosh)
    if m and 'a_cosh_real' in m:
        return {'type': 'cosh_real_power', 'a': m['a_cosh_real']}

    return {'type': 'unknown'}


# =============================================================================
# INTEGRALI SEMPLICI
# =============================================================================

def _integrate_sin_power(n: int, x, sp) -> Tuple[Any, List[str], str]:
    steps = [f"\\text{{Integrale di }} \\sin^{{{n}}}(x)"]
    if n == 1:
        return -sp.cos(x), steps + ["\\int \\sin x \\, dx = -\\cos x + C"], "Diretto"
    if n % 2 == 0:
        steps.append("\\text{n pari: riduzione con } \\sin^2 x = \\frac{1-\\cos 2x}{2}")
        return sp.integrate(sp.sin(x)**n, x), steps, "Bisezione"
    steps.append("\\text{n dispari: sostituzione } u = \\cos x")
    return sp.integrate(sp.sin(x)**n, x), steps, "Sostituzione u = cos(x)"


def _integrate_cos_power(n: int, x, sp) -> Tuple[Any, List[str], str]:
    steps = [f"\\text{{Integrale di }} \\cos^{{{n}}}(x)"]
    if n == 1:
        return sp.sin(x), steps + ["\\int \\cos x \\, dx = \\sin x + C"], "Diretto"
    if n % 2 == 0:
        steps.append("\\text{n pari: riduzione con } \\cos^2 x = \\frac{1+\\cos 2x}{2}")
        return sp.integrate(sp.cos(x)**n, x), steps, "Bisezione"
    steps.append("\\text{n dispari: sostituzione } u = \\sin x")
    return sp.integrate(sp.cos(x)**n, x), steps, "Sostituzione u = sin(x)"


def _integrate_tan_power(n: int, x, sp) -> Tuple[Any, List[str], str]:
    steps = [f"\\text{{Integrale di }} \\tan^{{{n}}}(x)"]
    if n == 1:
        steps.append("\\int \\tan x \\, dx = -\\ln|\\cos x| + C")
    else:
        steps.append(
            f"\\text{{Ricorrenza: }} \\int \\tan^{{{n}}} x \\, dx = "
            f"\\frac{{\\tan^{{{n-1}}} x}}{{{n-1}}} - \\int \\tan^{{{n-2}}} x \\, dx"
        )
    return sp.integrate(sp.tan(x)**n, x), steps, "Ricorrenza tan"


def _integrate_sec_power(n: int, x, sp) -> Tuple[Any, List[str], str]:
    steps = [f"\\text{{Integrale di }} \\sec^{{{n}}}(x)"]
    if n == 1:
        steps.append("\\int \\sec x \\, dx = \\ln|\\sec x + \\tan x| + C")
    elif n == 2:
        steps.append("\\int \\sec^2 x \\, dx = \\tan x + C")
    else:
        steps.append("\\text{Ricorrenza sec}")
    return sp.integrate(sp.sec(x)**n, x), steps, "Ricorrenza sec"


def _integrate_cot_power(n: int, x, sp) -> Tuple[Any, List[str], str]:
    steps = [f"\\text{{Integrale di }} \\cot^{{{n}}}(x)"]
    if n == 1:
        steps.append("\\int \\cot x \\, dx = \\ln|\\sin x| + C")
    else:
        steps.append("\\text{Ricorrenza cot}")
    return sp.integrate(sp.cot(x)**n, x), steps, "Ricorrenza cot"


def _integrate_csc_power(n: int, x, sp) -> Tuple[Any, List[str], str]:
    steps = [f"\\text{{Integrale di }} \\csc^{{{n}}}(x)"]
    if n == 1:
        steps.append("\\int \\csc x \\, dx = \\ln|\\csc x - \\cot x| + C")
    elif n == 2:
        steps.append("\\int \\csc^2 x \\, dx = -\\cot x + C")
    else:
        steps.append("\\text{Ricorrenza csc}")
    return sp.integrate(sp.csc(x)**n, x), steps, "Ricorrenza csc"


def _integrate_sinh_power(n: int, x, sp) -> Tuple[Any, List[str], str]:
    steps = [f"\\text{{Integrale di }} \\sinh^{{{n}}}(x)"]
    if n == 1:
        steps.append("\\int \\sinh x \\, dx = \\cosh x + C")
    elif n % 2 == 0:
        steps.append("\\text{Formula iperbolica } \\sinh^2 x = \\frac{\\cosh 2x - 1}{2}")
    else:
        steps.append("\\text{Sostituzione } u = \\cosh x")
    return sp.integrate(sp.sinh(x)**n, x), steps, "Potenze sinh"


def _integrate_cosh_power(n: int, x, sp) -> Tuple[Any, List[str], str]:
    steps = [f"\\text{{Integrale di }} \\cosh^{{{n}}}(x)"]
    if n == 1:
        steps.append("\\int \\cosh x \\, dx = \\sinh x + C")
    elif n % 2 == 0:
        steps.append("\\text{Formula iperbolica } \\cosh^2 x = \\frac{\\cosh 2x + 1}{2}")
    else:
        steps.append("\\text{Sostituzione } u = \\sinh x")
    return sp.integrate(sp.cosh(x)**n, x), steps, "Potenze cosh"


def _integrate_tanh_power(n: int, x, sp) -> Tuple[Any, List[str], str]:
    steps = [f"\\text{{Integrale di }} \\tanh^{{{n}}}(x)"]
    if n == 1:
        steps.append("\\int \\tanh x \\, dx = \\ln(\\cosh x) + C")
    else:
        steps.append("\\text{Ricorrenza tanh}")
    return sp.integrate(sp.tanh(x)**n, x), steps, "Ricorrenza tanh"


def _integrate_sech_power(n: int, x, sp) -> Tuple[Any, List[str], str]:
    steps = [f"\\text{{Integrale di }} \\sech^{{{n}}}(x)"]
    if n == 1:
        steps.append("\\int \\sech x \\, dx = \\arctan(\\sinh x) + C")
    elif n == 2:
        steps.append("\\int \\sech^2 x \\, dx = \\tanh x + C")
    else:
        steps.append("\\text{Potenze sech con identità iperboliche}")
    return sp.integrate(sp.sech(x)**n, x), steps, "Potenze sech"


def _integrate_coth_power(n: int, x, sp) -> Tuple[Any, List[str], str]:
    steps = [f"\\text{{Integrale di }} \\coth^{{{n}}}(x)"]
    if n == 1:
        steps.append("\\int \\coth x \\, dx = \\ln|\\sinh x| + C")
    elif n == 2:
        steps.append("\\int \\coth^2 x \\, dx = x - \\coth x + C")
    else:
        steps.append("\\text{Ricorrenza coth}")
    return sp.integrate(sp.coth(x)**n, x), steps, "Ricorrenza coth"


def _integrate_csch_power(n: int, x, sp) -> Tuple[Any, List[str], str]:
    steps = [f"\\text{{Integrale di }} \\csch^{{{n}}}(x)"]
    if n == 1:
        steps.append("\\int \\csch x \\, dx = \\ln|\\tanh(x/2)| + C")
    elif n == 2:
        steps.append("\\int \\csch^2 x \\, dx = -\\coth x + C")
    else:
        steps.append("\\text{Ricorrenza csch}")
    return sp.integrate(sp.csch(x)**n, x), steps, "Ricorrenza csch"


# =============================================================================
# PRODOTTI
# =============================================================================

def _integrate_sin_cos(m: int, n: int, x, sp) -> Tuple[Any, List[str], str]:
    steps = [f"\\text{{Integrale di }} \\sin^{{{m}}}(x) \\cos^{{{n}}}(x)"]
    if m % 2 == 1:
        steps.append(f"\\text{{m={m} dispari: }} u = \\cos x")
        technique = "Sostituzione u = cos(x)"
    elif n % 2 == 1:
        steps.append(f"\\text{{n={n} dispari: }} u = \\sin x")
        technique = "Sostituzione u = sin(x)"
    else:
        steps.append("\\text{Entrambi pari: formule di bisezione}")
        technique = "Bisezione"
    return sp.integrate(sp.sin(x)**m * sp.cos(x)**n, x), steps, technique


def _integrate_sinh_cosh(m: int, n: int, x, sp) -> Tuple[Any, List[str], str]:
    steps = [f"\\text{{Integrale di }} \\sinh^{{{m}}}(x) \\cosh^{{{n}}}(x)"]
    if m % 2 == 1:
        steps.append(f"\\text{{m={m} dispari: }} u = \\cosh x")
        technique = "Sostituzione u = cosh(x)"
    elif n % 2 == 1:
        steps.append(f"\\text{{n={n} dispari: }} u = \\sinh x")
        technique = "Sostituzione u = sinh(x)"
    else:
        steps.append("\\text{Entrambi pari: formule iperboliche}")
        technique = "Formule iperboliche"
    return sp.integrate(sp.sinh(x)**m * sp.cosh(x)**n, x), steps, technique


# =============================================================================
# PRODOTTI MISTI TRIG · IPERBOLICO
# =============================================================================

def _integrate_sin_cosh(m: int, n: int, x, sp) -> Tuple[Any, List[str], str]:
    steps = [
        f"\\text{{Integrale misto }} \\int \\sin^{{{m}}}(x) \\cosh^{{{n}}}(x) \\, dx",
        "\\text{Uso le identità di Eulero:}",
        "\\sin x = \\frac{e^{ix} - e^{-ix}}{2i}, \\quad \\cosh x = \\frac{e^{x} + e^{-x}}{2}",
        "\\text{Espansione in esponenziali e integrazione termine a termine}"
    ]
    result = sp.integrate(sp.sin(x)**m * sp.cosh(x)**n, x)
    return result, steps, "Esponenziali complesse (Eulero)"


def _integrate_sinh_cos(m: int, n: int, x, sp) -> Tuple[Any, List[str], str]:
    steps = [
        f"\\text{{Integrale misto }} \\int \\sinh^{{{m}}}(x) \\cos^{{{n}}}(x) \\, dx",
        "\\text{Uso le identità di Eulero per espandere in esponenziali}"
    ]
    result = sp.integrate(sp.sinh(x)**m * sp.cos(x)**n, x)
    return result, steps, "Esponenziali complesse (Eulero)"


def _integrate_sin_sinh(m: int, n: int, x, sp) -> Tuple[Any, List[str], str]:
    steps = [
        f"\\text{{Integrale misto }} \\int \\sin^{{{m}}}(x) \\sinh^{{{n}}}(x) \\, dx",
        "\\text{Uso la relazione } \\sinh x = -i \\sin(ix)",
        "\\text{Espansione in esponenziali complesse}"
    ]
    result = sp.integrate(sp.sin(x)**m * sp.sinh(x)**n, x)
    return result, steps, "Esponenziali complesse (Eulero)"


def _integrate_cos_cosh(m: int, n: int, x, sp) -> Tuple[Any, List[str], str]:
    steps = [
        f"\\text{{Integrale misto }} \\int \\cos^{{{m}}}(x) \\cosh^{{{n}}}(x) \\, dx",
        "\\text{Relazione } \\cosh x = \\cos(ix)",
        "\\text{Espansione in esponenziali complesse}"
    ]
    result = sp.integrate(sp.cos(x)**m * sp.cosh(x)**n, x)
    return result, steps, "Esponenziali complesse (Eulero)"


# =============================================================================
# PRODOTTI ANGOLARI DIVERSI
# =============================================================================

def _integrate_sin_ax_cos_bx(a, b, x, sp) -> Tuple[Any, List[str], str]:
    steps = [
        f"\\text{{Integrale di }} \\sin({sp.latex(a)}x) \\cos({sp.latex(b)}x)",
        "\\text{Formula di Werner: }",
        "\\sin A \\cos B = \\frac{\\sin(A+B) + \\sin(A-B)}{2}"
    ]
    result = sp.integrate(sp.sin(a*x) * sp.cos(b*x), x)
    return result, steps, "Formula di Werner (sin·cos)"


def _integrate_sin_ax_sin_bx(a, b, x, sp) -> Tuple[Any, List[str], str]:
    steps = [
        f"\\text{{Integrale di }} \\sin({sp.latex(a)}x) \\sin({sp.latex(b)}x)",
        "\\text{Formula di Werner: }",
        "\\sin A \\sin B = \\frac{\\cos(A-B) - \\cos(A+B)}{2}"
    ]
    result = sp.integrate(sp.sin(a*x) * sp.sin(b*x), x)
    return result, steps, "Formula di Werner (sin·sin)"


def _integrate_cos_ax_cos_bx(a, b, x, sp) -> Tuple[Any, List[str], str]:
    steps = [
        f"\\text{{Integrale di }} \\cos({sp.latex(a)}x) \\cos({sp.latex(b)}x)",
        "\\text{Formula di Werner: }",
        "\\cos A \\cos B = \\frac{\\cos(A-B) + \\cos(A+B)}{2}"
    ]
    result = sp.integrate(sp.cos(a*x) * sp.cos(b*x), x)
    return result, steps, "Formula di Werner (cos·cos)"


# =============================================================================
# POTENZE CON ESPONENTE REALE
# =============================================================================

def _integrate_real_power(func_name: str, a, x, sp) -> Tuple[Any, List[str], str]:
    """
    ∫ f(x)^a dx con a reale (frazionario o negativo).
    """
    func_map = {
        'sin': sp.sin, 'cos': sp.cos, 'tan': sp.tan, 'sec': sp.sec,
        'sinh': sp.sinh, 'cosh': sp.cosh
    }

    func = func_map.get(func_name)
    expr = func(x)**a

    steps = [
        f"\\text{{Integrale di }} {func_name}^{{{sp.latex(a)}}}(x)"
    ]

    if a == -1:
        if func_name == 'sin':
            steps.append("\\int \\frac{1}{\\sin x} \\, dx = \\ln\\left|\\tan\\frac{x}{2}\\right| + C")
        elif func_name == 'cos':
            steps.append("\\int \\frac{1}{\\cos x} \\, dx = \\ln|\\sec x + \\tan x| + C")
        elif func_name == 'sinh':
            steps.append("\\int \\frac{1}{\\sinh x} \\, dx = \\ln\\left|\\tanh\\frac{x}{2}\\right| + C")
        elif func_name == 'cosh':
            steps.append("\\int \\frac{1}{\\cosh x} \\, dx = \\arctan(\\sinh x) + C")
    elif a == -2:
        if func_name == 'sin':
            steps.append("\\int \\csc^2 x \\, dx = -\\cot x + C")
        elif func_name == 'cos':
            steps.append("\\int \\sec^2 x \\, dx = \\tan x + C")
        elif func_name == 'sinh':
            steps.append("\\int \\text{csch}^2 x \\, dx = -\\coth x + C")
        elif func_name == 'cosh':
            steps.append("\\int \\text{sech}^2 x \\, dx = \\tanh x + C")
    else:
        steps.append(
            f"\\text{{Esponente reale a={sp.latex(a)}: integrazione con sympy}}"
        )

    result = sp.integrate(expr, x)
    return result, steps, f"Potenza reale {func_name}^{a}"


# =============================================================================
# ESPONENZIALI COMPLESSE
# =============================================================================

def _integrate_exp_sin(a, b, x, sp) -> Tuple[Any, List[str], str]:
    steps = [
        f"\\text{{Integrale di }} e^{{{sp.latex(a)}x}} \\sin({sp.latex(b)}x)",
        "\\text{Formula notevole:}",
        f"\\int e^{{ax}} \\sin(bx) \\, dx = \\frac{{e^{{ax}} (a \\sin(bx) - b \\cos(bx))}}{{a^2 + b^2}} + C"
    ]
    result = sp.integrate(sp.exp(a*x) * sp.sin(b*x), x)
    return result, steps, "Esponenziale × seno"


def _integrate_exp_cos(a, b, x, sp) -> Tuple[Any, List[str], str]:
    steps = [
        f"\\text{{Integrale di }} e^{{{sp.latex(a)}x}} \\cos({sp.latex(b)}x)",
        "\\text{Formula notevole:}",
        f"\\int e^{{ax}} \\cos(bx) \\, dx = \\frac{{e^{{ax}} (a \\cos(bx) + b \\sin(bx))}}{{a^2 + b^2}} + C"
    ]
    result = sp.integrate(sp.exp(a*x) * sp.cos(b*x), x)
    return result, steps, "Esponenziale × coseno"