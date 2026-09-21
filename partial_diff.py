from simplifier import deep_simplify

def compute_derivative(expr_obj, var_input, order=1):
    """
    Gestisce derivate semplici, parziali e miste.
    """
    current_expr = expr_obj
    var_input = var_input.strip().lower()
    
    # Costruisce la lista delle derivazioni da eseguire
    if len(var_input) == 1:
        # Esempio: var='x', order=4 -> ['x', 'x', 'x', 'x']
        derivation_steps = list(var_input) * order
    else:
        # Esempio: var='xy' -> ['x', 'y'] (mista)
        derivation_steps = list(var_input)

    for var in derivation_steps:
        # Deriva e semplifica immediatamente ad ogni step
        current_expr = current_expr.diff(var)
        current_expr = deep_simplify(current_expr)
        
    return current_expr, derivation_steps

def format_derivative_latex(var_steps):
    """Genera il simbolo LaTeX dinamico"""
    order = len(var_steps)
    if order == 0: return ""
    
    counts = {}
    for v in var_steps:
        counts[v] = counts.get(v, 0) + 1
    
    sorted_vars = sorted(counts.keys())
    denom = ""
    for v in sorted_vars:
        c = counts[v]
        denom += f"\\partial {v}^{{{c}}}" if c > 1 else f"\\partial {v}"
    
    num = f"\\partial^{{{order}}} f" if order > 1 else "\\partial f"
    return f"\\frac{{{num}}}{{{denom}}}"