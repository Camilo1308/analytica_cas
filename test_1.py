from expressions import Variable, Constant, Div
from asymptotic import limit_via_series
x = Variable('x')
expr = Div(Constant(1), x)
print("limit_via_series(1/x, x, 0) =", repr(limit_via_series(expr, x, 0)))            # 0