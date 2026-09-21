import math
from expressions import Constant, Variable, Add, Mul, Pow
# Importiamo le funzioni necessarie per la manipolazione simbolica
from functions import *

def get_taylor_series(expr, var, x0, order):
    """
    Genera il polinomio di Taylor per un'espressione multivariabile
    proiettandola sulla variabile 'var' con le altre costanti (y=0).
    """
    poly = None
    current_deriv = expr
    
    # Identifichiamo l'altra variabile per evitare KeyError
    other_var = 'y' if var == 'x' else 'x'
    
    for k in range(order + 1):
        # Punto di valutazione: var=x0, l'altra variabile=0
        subs = {var: x0, other_var: 0.0}
        
        try:
            val = current_deriv.evaluate(subs)
            # Gestione numeri complessi o tipi inaspettati
            val = val.real if hasattr(val, 'real') else float(val)
        except Exception as e:
            print(f"Errore valutazione allo step {k}: {e}")
            break
            
        if abs(val) > 1e-10:
            v_round = round(val, 4)
            
            # --- LOGICA COEFFICIENTE ---
            if k > 1:
                abs_v = abs(v_round)
                num = int(abs_v) if abs_v == int(abs_v) else abs_v
                prefix = "-" if v_round < 0 else ""
                
                # Creiamo un coefficiente con rappresentazione LaTeX personalizzata
                latex_f = f"{prefix}\\frac{{{num}}}{{{k}!}}"
                coeff = Constant(val / math.factorial(k), latex=latex_f)
            else:
                # Per k=0 e k=1 non usiamo la frazione con fattoriale nel LaTeX
                coeff = Constant(v_round)
            
            # --- COSTRUZIONE TERMINE (x - x0)^k ---
            if k == 0:
                term = coeff
            else:
                # Gestione del centro x0
                if x0 == 0:
                    base = Variable(var)
                else:
                    # Se x0 è positivo, (x - x0). Se x0 è negativo, (x + abs(x0))
                    base = Add(Variable(var), Constant(-x0))
                
                if k == 1:
                    term = Mul(coeff, base)
                else:
                    term = Mul(coeff, Pow(base, Constant(k)))
            
            # Aggiunta al polinomio
            if poly is None:
                poly = term
            else:
                poly = Add(poly, term)
        
        # Calcolo della derivata successiva rispetto alla variabile scelta
        current_deriv = current_deriv.diff(var)
    
    return poly if poly else Constant(0)

def get_taylor_steps(expr, var, x0, order):
    """Restituisce i passaggi intermedi per la visualizzazione didattica."""
    steps = []
    current_deriv = expr
    other_var = 'y' if var == 'x' else 'x'
    
    for k in range(order + 1):
        subs = {var: x0, other_var: 0.0}
        val_at_x0 = current_deriv.evaluate(subs)
        val_at_x0 = val_at_x0.real if hasattr(val_at_x0, 'real') else float(val_at_x0)
        
        steps.append({
            "n": k,
            "deriv_expr": current_deriv.to_latex(),
            "val_at_x0": round(val_at_x0, 4),
            "factorial": math.factorial(k)
        })
        
        current_deriv = current_deriv.diff(var)
        
    return steps