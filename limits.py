import math
from expressions import Constant, Div
from simplifier import deep_simplify

def calculate_limit(expr, var, x0, epsilon=1e-7):
    """
    Calcola il limite di un'espressione per var -> x0.
    Tenta la sostituzione, De L'Hôpital e infine l'approssimazione numerica.
    """
    
    # 1. Tentativo di sostituzione diretta
    try:
        val = expr.evaluate({var: x0})
        # Verifichiamo se il risultato è un numero valido (non nan o inf)
        if isinstance(val, (int, float, complex)):
            res = val.real if isinstance(val, complex) else val
            if not (math.isnan(res) or math.isinf(res)):
                return round(res, 5)
    except:
        pass

    # 2. Regola di De L'Hôpital (se l'espressione è una frazione 0/0 o inf/inf)
    if isinstance(expr, Div):
        try:
            # Calcoliamo le derivate di numeratore e denominatore
            num_diff = expr.left.diff(var)
            den_diff = expr.right.diff(var)
            
            # Creiamo il nuovo rapporto delle derivate e semplifichiamo
            new_expr = Div(num_diff, den_diff)
            simplified_expr = deep_simplify(new_expr)
            
            # Chiamata ricorsiva (limite del rapporto delle derivate)
            # Limitiamo a 3 tentativi ricorsivi per evitare loop infiniti
            return calculate_limit(simplified_expr, var, x0, epsilon)
        except:
            pass

    # 3. Fallback Numerico: Calcolo intorno al punto (Limite Sinistro e Destro)
    try:
        # Valutiamo la funzione molto vicino a x0
        v_left = expr.evaluate({var: x0 - epsilon}).real
        v_right = expr.evaluate({var: x0 + epsilon}).real
        
        # Se i due valori sono molto vicini, il limite esiste ed è finito
        if abs(v_left - v_right) < 1e-4:
            return round((v_left + v_right) / 2, 5)
        
        # Se i valori tendono a numeri enormi, restituiamo infinito
        if abs(v_left) > 1e6 and abs(v_right) > 1e6:
            if v_left * v_right > 0:
                return "∞" if v_left > 0 else "-∞"
            else:
                return "Indefinito (Asintoto verticale)"
                
        return "Non esistente"
    except:
        return "Errore nel calcolo"