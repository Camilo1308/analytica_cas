import re
from expressions import Constant, Variable, Euler, Pi, Pow, Mul
from functions import *

FUNCTIONS = {
    'sin': Sin, 'cos': Cos, 'tan': Tan, 'ln': Ln, 'log': Log10,
    'log2': Log2, 'exp': Exp, 'sqrt': Sqrt, 'sinh': Sinh,
    'cosh': Cosh, 'tanh': Tanh, 'log10': Log10, 'sec': Sec,
    'csc': Csc, 'cot': Cot
}

def tokenize(expr):
    """Tokenizza l'espressione gestendo anche ^ come operatore"""
    # Gestisci ^ come operatore separato
    expr = expr.replace('^', ' ^ ')
    # Trova i token
    tokens = re.findall(r'\d+\.\d+|\d+|[a-zA-Z_][a-zA-Z0-9_]*|\*\*|[+\-*/()^]', expr)
    return tokens

def parse_expression(expr_str):
    """Parser che supporta anche la notazione sin^2(x) (potenza sulla funzione)"""
    # Pre-processa: trasforma sin^2(x) in (sin(x))^2
    expr_str = preprocess_geogebra_notation(expr_str)
    
    tokens = tokenize(expr_str)
    pos = 0

    def get_next():
        nonlocal pos
        if pos < len(tokens):
            return tokens[pos]
        return None

    def peek_next():
        nonlocal pos
        if pos + 1 < len(tokens):
            return tokens[pos + 1]
        return None

    def match_expression():
        nonlocal pos
        node = match_term()
        while get_next() in ('+', '-'):
            op = get_next()
            pos += 1
            right = match_term()
            node = (node + right) if op == '+' else (node - right)
        return node

    def match_term():
        nonlocal pos
        node = match_exponent()
        while get_next() in ('*', '/'):
            op = get_next()
            pos += 1
            right = match_exponent()
            node = (node * right) if op == '*' else (node / right)
        return node

    def match_exponent():
        nonlocal pos
        node = match_factor()
        if get_next() in ('^', '**'):
            pos += 1
            right = match_exponent()
            node = Pow(node, right)  # Usa Pow invece di ** per supportare esponenti variabili
        return node

    def match_factor():
        nonlocal pos
        token = get_next()
        
        if token is None:
            raise ValueError("Espressione incompleta")
        
        pos += 1

        # Parentesi
        if token == '(':
            node = match_expression()
            if get_next() != ')':
                raise ValueError("Parentesi non bilanciate")
            pos += 1  # Consuma ')'
            return node
        
        # Operatore meno unario
        if token == '-':
            return Constant(-1) * match_factor()

        # Numero
        if token.replace('.', '', 1).isdigit():
            return Constant(float(token))
        
        # Funzione (con supporto per potenza già pre-processata)
        if token.lower() in FUNCTIONS:
            # Verifica se dopo la funzione c'è '('
            next_token = get_next()
            if next_token == '(':
                pos += 1  # Consuma '('
                arg = match_expression()
                if get_next() != ')':
                    raise ValueError(f"Parentesi non bilanciate per funzione {token}")
                pos += 1  # Consuma ')'
                return FUNCTIONS[token.lower()](arg)
            else:
                # Funzione senza parentesi (es: sin x)
                arg = match_factor()
                return FUNCTIONS[token.lower()](arg)
        
        # Costanti
        if token == 'e': 
            return Euler
        if token == 'pi': 
            return Pi
        
        # Variabile
        return Variable(token)

    return match_expression()


def preprocess_geogebra_notation(expr_str):
    """
    Converte la notazione GeoGebra in notazione Python.
    sin^2(x) -> (sin(x))^2
    cos^3(2x) -> (cos(2*x))^3
    tan^2 x -> (tan(x))^2
    """
    original = expr_str
    
    # Pattern per funzioni con potenza: sin^2(x), cos^3(2x), etc.
    # Gestisce: sin, cos, tan, sec, csc, cot, sinh, cosh, tanh, ln
    pattern = r'(sin|cos|tan|sec|csc|cot|sinh|cosh|tanh|ln)\^(\d+|\{[^}]+\})\s*\(([^)]+)\)'
    
    def replace_func_pow(match):
        func = match.group(1)
        power = match.group(2)
        arg = match.group(3)
        # Rimuovi eventuali {} dalla potenza
        power = power.strip('{}')
        return f'({func}({arg}))^{power}'
    
    expr_str = re.sub(pattern, replace_func_pow, expr_str)
    
    # Pattern per sin^2 x (senza parentesi attorno all'argomento)
    pattern2 = r'(sin|cos|tan|sec|csc|cot|sinh|cosh|tanh|ln)\^(\d+)\s+([a-zA-Z])'
    
    def replace_func_pow2(match):
        func = match.group(1)
        power = match.group(2)
        arg = match.group(3)
        return f'({func}({arg}))^{power}'
    
    expr_str = re.sub(pattern2, replace_func_pow2, expr_str)
    
    # Pattern per sin^2(x) con esponente tra graffe (es: sin^{2}(x))
    pattern3 = r'(sin|cos|tan|sec|csc|cot|sinh|cosh|tanh|ln)\^{([^}]+)}\s*\(([^)]+)\)'
    
    def replace_func_pow3(match):
        func = match.group(1)
        power = match.group(2)
        arg = match.group(3)
        return f'({func}({arg}))^{power}'
    
    expr_str = re.sub(pattern3, replace_func_pow3, expr_str)
    
    return expr_str


def parse(expr_str):
    """Alias per parse_expression per compatibilità"""
    return parse_expression(expr_str)


# =============================================================================
# FUNZIONI AGGIUNTIVE PER DEBUG
# =============================================================================

def test_parser():
    """Test del parser con vari esempi"""
    test_cases = [
        ("sin^2(x)", "(sin(x))^2"),
        ("cos^3(2x)", "(cos(2*x))^3"),
        ("tan^2 x", "(tan(x))^2"),
        ("sin^2(x) + cos^2(x)", "(sin(x))^2 + (cos(x))^2"),
        ("sin^2(x) * cos(x)", "(sin(x))^2 * cos(x)"),
        ("ln^2(x)", "(ln(x))^2"),
        ("sin^{2}(x)", "(sin(x))^2"),
    ]
    
    print("Test del parser:")
    print("=" * 60)
    for expr, expected in test_cases:
        processed = preprocess_geogebra_notation(expr)
        status = "✓" if processed == expected else "✗"
        print(f"{status} {expr} -> {processed}")
        if processed != expected:
            print(f"   Atteso: {expected}")
    
    print("\n" + "=" * 60)
    print("Test di parsing completo:")
    for expr, _ in test_cases:
        try:
            result = parse_expression(expr)
            print(f"✓ {expr} -> {result.to_latex()}")
        except Exception as e:
            print(f"✗ {expr} -> Errore: {e}")


if __name__ == "__main__":
    test_parser()