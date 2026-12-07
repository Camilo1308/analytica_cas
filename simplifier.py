from expressions import Constant, Variable, Add, Mul, Pow, Div, Sub
import sys


def deep_simplify(expr, max_iter=3):
    """
    Semplificazione iterativa con protezione contro loop infiniti.
    
    Bug fix: usa un timeout implicito tramite RecursionError e limita
    il numero di iterazioni a 3 (di solito ne bastano 1-2).
    """
    if expr is None:
        return expr
    
    old_repr = None
    new_expr = expr
    
    for i in range(max_iter):
        try:
            # Controlla il livello di ricorsione PRIMA di semplificare
            if hasattr(new_expr, 'simplify'):
                new_expr = new_expr.simplify()
        except RecursionError:
            # Loop ricorsivo: interrompi e restituisci quello che abbiamo
            print(f"[simplify] RecursionError alla iterazione {i}, interrompo.")
            break
        except (ValueError, TypeError, ZeroDivisionError, OverflowError) as e:
            # Errore matematico: interrompi
            print(f"[simplify] Errore alla iterazione {i}: {e}, interrompo.")
            break
        
        # Usa __repr__ invece di to_latex() (più veloce e più preciso)
        try:
            current_repr = repr(new_expr)
        except Exception:
            current_repr = str(new_expr)
        
        if current_repr == old_repr:
            break
        old_repr = current_repr
    
    return new_expr