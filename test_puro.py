# test_functions.py
from expressions import Variable
from functions import Floor, Ceil, Round, Erf, Erfc, Sinc, Beta, LogGamma, Si, Ci, Ei, Li
from expressions import Constant

x = Variable('x')

# Test evaluate
print("floor(2.7) =", Floor(Constant(2.7)).evaluate({}))          # 2
print("ceil(2.1)  =", Ceil(Constant(2.1)).evaluate({}))            # 3
print("erf(1)     =", Erf(Constant(1)).evaluate({}))               # 0.8427...
print("erfc(1)    =", Erfc(Constant(1)).evaluate({}))              # 0.1573...
print("sinc(0)    =", Sinc(Constant(0)).evaluate({}))              # 1.0
print("sinc(π/2)  =", Sinc(Constant(1.5708)).evaluate({}))         # 0.6366...
print("B(2,3)     =", Beta(Constant(2), Constant(3)).evaluate({})) # 0.0833...
print("lnΓ(5)     =", LogGamma(Constant(5)).evaluate({}))          # 3.178...
print("Si(π)      =", Si(Constant(3.14159)).evaluate({}))          # 1.8519...
print("Ci(1)      =", Ci(Constant(1)).evaluate({}))                # 0.3374...
print("Ei(1)      =", Ei(Constant(1)).evaluate({}))                # 1.8951...
print("Li(10)     =", Li(Constant(10)).evaluate({}))               # 6.1656...

# Test diff
print("d/dx erf(x)  =", Erf(x).diff('x').to_latex())
print("d/dx sinc(x) =", Sinc(x).diff('x').to_latex())
print("d/dx Si(x)   =", Si(x).diff('x').to_latex())
print("d/dx lnΓ(x)  =", LogGamma(x).diff('x').to_latex())

# Test simplify
print("floor(2.7) semplificato =", Floor(Constant(2.7)).simplify())
print("erf(0) semplificato     =", Erf(Constant(0)).simplify())