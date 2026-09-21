from expressions import Constant, Variable, Add, Mul, Pow, Div, Sub

def deep_simplify(expr):
    old_latex = ""
    new_expr = expr
    
    # Continua a semplificare finché il risultato non cambia più
    for _ in range(5): # Limite di iterazioni per sicurezza
        if hasattr(new_expr, 'simplify'):
            new_expr = new_expr.simplify()
        
        current_latex = new_expr.to_latex()
        if current_latex == old_latex:
            break
        old_latex = current_latex
        
    return new_expr