# test_fase5.py
import sympy as sp
from differential_solver import DifferentialSolver, solve_differential_system

print("=" * 70)
print("TEST Fase 5: DifferentialSolver")
print("=" * 70)

# ---------------------------------------------------------------------------
# Test 1: ODE lineare del primo ordine (y' = y)
# ---------------------------------------------------------------------------
print("\n[Test 1] ODE singola: y' = y")
y_sym = sp.Symbol('y')
result = solve_differential_system(["y' = y"], [y_sym])
print(f"  success: {result['success']}")
print(f"  method: {result.get('method', 'N/A')}")
print(f"  solutions_latex: {result.get('solutions_latex', [])}")

# ---------------------------------------------------------------------------
# Test 2: Sistema lineare 2x2
# ---------------------------------------------------------------------------
print("\n[Test 2] Sistema lineare: x' = y, y' = -x")
x_sym = sp.Symbol('x')
y_sym = sp.Symbol('y')
result = solve_differential_system(
    ["x' = y", "y' = -x"],
    [x_sym, y_sym],
)
print(f"  success: {result['success']}")
print(f"  method: {result.get('method', 'N/A')}")
print(f"  n_solutions: {result.get('n_solutions', 0)}")
for sol in result.get('solutions_latex', []):
    print(f"    {sol}")

# ---------------------------------------------------------------------------
# Test 3: ODE non lineare (fallback numerico)
# ---------------------------------------------------------------------------
print("\n[Test 3] ODE non lineare: y' = y^2 (con IC y(0)=1)")
y_sym = sp.Symbol('y')
result = solve_differential_system(
    ["y' = y^2"],
    [y_sym],
    initial_conditions={'y': '1'},
)
print(f"  success: {result['success']}")
print(f"  method: {result.get('method', 'N/A')}")
if result.get('plot_data'):
    print(f"  plot_data presente: {len(result['plot_data'].get('traces', []))} traces")

# ---------------------------------------------------------------------------
# Test 4: Cache
# ---------------------------------------------------------------------------
print("\n[Test 4] Cache")
import time
t0 = time.time()
r1 = solve_differential_system(["y' = y"], [y_sym])
t1 = time.time() - t0

t0 = time.time()
r2 = solve_differential_system(["y' = y"], [y_sym])
t2 = time.time() - t0

print(f"  Prima: {t1*1000:.1f}ms (from_cache={r1.get('from_cache', False)})")
print(f"  Seconda: {t2*1000:.1f}ms (from_cache={r2.get('from_cache', False)})")

print()
print("=" * 70)
print("Fine test Fase 5")
print("=" * 70)