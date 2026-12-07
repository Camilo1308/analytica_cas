# test_limits.py
"""
Suite di test per il motore di limiti del CAS.

Esecuzione:
    python test_limits.py
    python test_limits.py -v          # verbose
    python test_limits.py TestSerie   # solo una classe

Convenzioni:
  - Gli expected numerici sono confrontati con tolleranza (default 1e-4).
  - Gli expected stringa ("∞", "-∞", "Non esistente", ...) sono confrontati
    esattamente.
  - Se un'espressione non è costruibile (classe mancante), il test viene
    marcato come SKIP invece di fallire.
"""

import math
import sys
import traceback
import time

# --- import del motore -------------------------------------------------------
try:
    from limits import calculate_limit
except ImportError as e:
    print(f"ERRORE: impossibile importare limits: {e}")
    sys.exit(1)

# --- import delle espressioni -----------------------------------------------
# Adatta gli import alle tue classi reali. Se una classe manca, i test che la
# usano verranno saltati.
from expressions import Constant, Variable, Add, Mul, Div, Pow

def _try_import(name):
    try:
        mod = __import__('functions', fromlist=[name])
        return getattr(mod, name, None)
    except Exception:
        return None

Sin  = _try_import('Sin')
Cos  = _try_import('Cos')
Tan  = _try_import('Tan')
Log  = _try_import('Log')
Exp  = _try_import('Exp')
Sqrt = _try_import('Sqrt')
Sub  = _try_import('Sub')       # se esiste
Neg  = _try_import('Neg')       # se esiste


# =============================================================================
# Mini framework di test
# =============================================================================

class TestRunner:
    def __init__(self, verbose=False):
        self.passed = 0
        self.failed = 0
        self.skipped = 0
        self.errors = []
        self.verbose = verbose

    def run(self, test_class):
        print(f"\n=== {test_class.__name__} ===")
        instance = test_class()
        methods = sorted(m for m in dir(instance) if m.startswith('test_'))
        for m in methods:
            fn = getattr(instance, m)
            self._run_one(test_class.__name__, m, fn)

    def _run_one(self, cls_name, method, fn):
        t0 = time.time()
        try:
            fn()
            dt = (time.time() - t0) * 1000
            self.passed += 1
            if self.verbose:
                print(f"  ✓ {method} ({dt:.1f} ms)")
        except SkipTest as e:
            self.skipped += 1
            print(f"  ⊘ {method}: SKIP — {e}")
        except AssertionError as e:
            self.failed += 1
            self.errors.append((cls_name, method, str(e)))
            print(f"  ✗ {method}: {e}")
        except Exception as e:
            self.failed += 1
            self.errors.append((cls_name, method, f"{type(e).__name__}: {e}"))
            print(f"  ✗ {method}: ERRORE {type(e).__name__}: {e}")
            if self.verbose:
                traceback.print_exc()

    def summary(self):
        print("\n" + "=" * 60)
        print(f"RISULTATO: {self.passed} passati, {self.failed} falliti, "
              f"{self.skipped} saltati")
        if self.errors:
            print("\nDettaglio fallimenti:")
            for cls, method, msg in self.errors:
                print(f"  - {cls}.{method}: {msg}")
        print("=" * 60)
        return self.failed == 0


class SkipTest(Exception):
    pass


def skip_if(condition, msg="dipendenza mancante"):
    if condition:
        raise SkipTest(msg)


# =============================================================================
# Helper: assert con tolleranza
# =============================================================================

def assert_almost_equal(actual, expected, tol=1e-4, msg=""):
    if isinstance(expected, str):
        if actual != expected:
            raise AssertionError(
                f"{msg} atteso {expected!r}, ottenuto {actual!r}")
        return
    if actual is None:
        raise AssertionError(f"{msg} atteso {expected}, ottenuto None")
    if isinstance(actual, str):
        raise AssertionError(
            f"{msg} atteso numero {expected}, ottenuto stringa {actual!r}")
    if abs(actual - expected) > tol * max(1.0, abs(expected)):
        raise AssertionError(
            f"{msg} atteso {expected}, ottenuto {actual}")


# =============================================================================
# Costruttori di espressioni (con SKIP se la classe manca)
# =============================================================================

def _sub(a, b):
    """a - b, usando Sub se esiste, altrimenti Add(a, Neg(b)) o Add(a, Mul(-1,b))."""
    if Sub is not None:
        return Sub(a, b)
    if Neg is not None:
        return Add(a, Neg(b))
    return Add(a, Mul(Constant(-1), b))


def _neg(a):
    if Neg is not None:
        return Neg(a)
    return Mul(Constant(-1), a)


def _x(name='x'):
    return Variable(name)


# =============================================================================
# TEST: sostituzione diretta
# =============================================================================

class TestSostituzioneDiretta:
    """Limiti risolvibili per semplice sostituzione."""

    def test_costante(self):
        x = _x()
        expr = Constant(5)
        assert_almost_equal(calculate_limit(expr, x, 3), 5)

    def test_identita(self):
        x = _x()
        assert_almost_equal(calculate_limit(x, x, 7), 7)

    def test_polinomio(self):
        x = _x()
        # x^2 + 2x + 1 in x=2 -> 9
        expr = Add(Pow(x, Constant(2)), Add(Mul(Constant(2), x), Constant(1)))
        assert_almost_equal(calculate_limit(expr, x, 2), 9)

    def test_frazione_non_indeterminata(self):
        x = _x()
        # (x+1)/(x+2) in x=1 -> 2/3
        expr = Div(Add(x, Constant(1)), Add(x, Constant(2)))
        assert_almost_equal(calculate_limit(expr, x, 1), 2/3)

    def test_valore_negativo(self):
        x = _x()
        # x^3 in x=-2 -> -8
        expr = Pow(x, Constant(3))
        assert_almost_equal(calculate_limit(expr, x, -2), -8)


# =============================================================================
# TEST: limiti notevoli (pattern espliciti)
# =============================================================================

class TestLimitiNotevoli:
    """Limiti notevoli classici risolti via pattern matching."""

    def _require(self, *classes):
        for c in classes:
            skip_if(c is None, f"classe {c} non disponibile")

    def test_sin_su_x(self):
        self._require(Sin)
        x = _x()
        expr = Div(Sin(x), x)
        assert_almost_equal(calculate_limit(expr, x, 0), 1)

    def test_x_su_sin(self):
        self._require(Sin)
        x = _x()
        expr = Div(x, Sin(x))
        assert_almost_equal(calculate_limit(expr, x, 0), 1)

    def test_sin_2x_su_x(self):
        """sin(2x)/x -> 2. Il pattern non si applica direttamente (u=2x),
        ma lo sviluppo asintotico sì."""
        self._require(Sin)
        x = _x()
        expr = Div(Sin(Mul(Constant(2), x)), x)
        assert_almost_equal(calculate_limit(expr, x, 0), 2)

    def test_tan_su_x(self):
        self._require(Tan)
        x = _x()
        expr = Div(Tan(x), x)
        assert_almost_equal(calculate_limit(expr, x, 0), 1)

    def test_uno_meno_cos_su_x2(self):
        self._require(Cos)
        x = _x()
        # (1 - cos x)/x^2 -> 1/2
        num = _sub(Constant(1), Cos(x))
        expr = Div(num, Pow(x, Constant(2)))
        assert_almost_equal(calculate_limit(expr, x, 0), 0.5)

    def test_log_1p_x_su_x(self):
        self._require(Log)
        x = _x()
        expr = Div(Log(Add(Constant(1), x)), x)
        assert_almost_equal(calculate_limit(expr, x, 0), 1)

    def test_exp_x_meno_1_su_x(self):
        self._require(Exp)
        x = _x()
        num = _sub(Exp(x), Constant(1))
        expr = Div(num, x)
        assert_almost_equal(calculate_limit(expr, x, 0), 1)

    def test_pow_1p_x_su_x(self):
        """(1+x)^(1/x) -> e."""
        x = _x()
        base = Add(Constant(1), x)
        exp = Div(Constant(1), x)
        expr = Pow(base, exp)
        assert_almost_equal(calculate_limit(expr, x, 0), math.e)

    def test_asintoto_verticale_1_su_x(self):
        """1/x in 0: limite bilaterale indefinito."""
        x = _x()
        expr = Div(Constant(1), x)
        result = calculate_limit(expr, x, 0)
        # accettiamo sia "Indefinito (Asintoto verticale)" sia un valore stringa
        # che indichi divergenza; il test verifica che NON sia un numero finito
        if isinstance(result, str):
            assert "Indefinit" in result or "∞" in result
        else:
            raise AssertionError(f"atteso stringa di divergenza, ottenuto {result}")

    def test_asintoto_laterale_destro(self):
        x = _x()
        expr = Div(Constant(1), x)
        assert_almost_equal(calculate_limit(expr, x, 0, side='right'), "∞")

    def test_asintoto_laterale_sinistro(self):
        x = _x()
        expr = Div(Constant(1), x)
        assert_almost_equal(calculate_limit(expr, x, 0, side='left'), "-∞")

    def test_asintoto_pari(self):
        """1/x^2 in 0 -> ∞ (entrambi i lati)."""
        x = _x()
        expr = Div(Constant(1), Pow(x, Constant(2)))
        assert_almost_equal(calculate_limit(expr, x, 0), "∞")


# =============================================================================
# TEST: sviluppi asintotici (serie di Taylor)
# =============================================================================

class TestSerie:
    """Limiti risolvibili solo con sviluppi in serie."""

    def _require(self, *classes):
        for c in classes:
            skip_if(c is None, f"classe {c} non disponibile")

    def test_sin_meno_x_su_x3(self):
        """(sin x - x)/x^3 -> -1/6."""
        self._require(Sin)
        x = _x()
        num = _sub(Sin(x), x)
        expr = Div(num, Pow(x, Constant(3)))
        assert_almost_equal(calculate_limit(expr, x, 0), -1/6)

    def test_exp_meno_1_meno_x_su_x2(self):
        """(e^x - 1 - x)/x^2 -> 1/2."""
        self._require(Exp)
        x = _x()
        num = _sub(_sub(Exp(x), Constant(1)), x)
        expr = Div(num, Pow(x, Constant(2)))
        assert_almost_equal(calculate_limit(expr, x, 0), 0.5)

    def test_log_meno_x_su_x2(self):
        """(log(1+x) - x)/x^2 -> -1/2."""
        self._require(Log)
        x = _x()
        num = _sub(Log(Add(Constant(1), x)), x)
        expr = Div(num, Pow(x, Constant(2)))
        assert_almost_equal(calculate_limit(expr, x, 0), -0.5)

    def test_tan_meno_sin_su_x3(self):
        """(tan x - sin x)/x^3 -> 1/2."""
        self._require(Tan, Sin)
        x = _x()
        num = _sub(Tan(x), Sin(x))
        expr = Div(num, Pow(x, Constant(3)))
        assert_almost_equal(calculate_limit(expr, x, 0), 0.5)

    def test_radice_ordine_superiore(self):
        """(sqrt(1+x) - 1 - x/2)/x^2 -> -1/8."""
        self._require(Sqrt)
        x = _x()
        sqrt_1p = Sqrt(Add(Constant(1), x))
        half_x = Mul(Constant(0.5), x)
        num = _sub(_sub(sqrt_1p, Constant(1)), half_x)
        expr = Div(num, Pow(x, Constant(2)))
        assert_almost_equal(calculate_limit(expr, x, 0), -0.125)

    def test_cancellazione_polinomio(self):
        """(x^2 - 1)/(x - 1) in x=1 -> 2."""
        x = _x()
        num = _sub(Pow(x, Constant(2)), Constant(1))
        den = _sub(x, Constant(1))
        expr = Div(num, den)
        assert_almost_equal(calculate_limit(expr, x, 1), 2)

    def test_cancellazione_polinomio_x0_nonzero(self):
        """(x^2 - 4)/(x - 2) in x=2 -> 4."""
        x = _x()
        num = _sub(Pow(x, Constant(2)), Constant(4))
        den = _sub(x, Constant(2))
        expr = Div(num, den)
        assert_almost_equal(calculate_limit(expr, x, 2), 4)

    def test_ordine_alto(self):
        """(1 - cos x - x^2/2)/x^4 -> -1/24."""
        self._require(Cos)
        x = _x()
        one_minus_cos = _sub(Constant(1), Cos(x))
        half_x2 = Mul(Constant(0.5), Pow(x, Constant(2)))
        num = _sub(one_minus_cos, half_x2)
        expr = Div(num, Pow(x, Constant(4)))
        assert_almost_equal(calculate_limit(expr, x, 0), -1/24)


# =============================================================================
# TEST: limiti all'infinito (sostituzione asintotica)
# =============================================================================

class TestInfinito:
    """Limiti per x -> ±∞."""

    def _require(self, *classes):
        for c in classes:
            skip_if(c is None, f"classe {c} non disponibile")

    def test_identita_infinito(self):
        x = _x()
        assert_almost_equal(calculate_limit(x, x, math.inf), "∞")

    def test_identita_meno_infinito(self):
        x = _x()
        assert_almost_equal(calculate_limit(x, x, -math.inf), "-∞")

    def test_uno_su_x_infinito(self):
        x = _x()
        expr = Div(Constant(1), x)
        assert_almost_equal(calculate_limit(expr, x, math.inf), 0)

    def test_rapporto_polinomi(self):
        """(2x+1)/(x-3) -> 2."""
        x = _x()
        num = Add(Mul(Constant(2), x), Constant(1))
        den = _sub(x, Constant(3))
        expr = Div(num, den)
        assert_almost_equal(calculate_limit(expr, x, math.inf), 2)

    def test_rapporto_polinomi_gradi_diversi(self):
        """(x^2+1)/(x+1) -> ∞."""
        x = _x()
        num = Add(Pow(x, Constant(2)), Constant(1))
        den = Add(x, Constant(1))
        expr = Div(num, den)
        result = calculate_limit(expr, x, math.inf)
        assert_almost_equal(result, "∞")

    def test_uno_piu_uno_su_x_tutto_x(self):
        """(1 + 1/x)^x -> e."""
        x = _x()
        base = Add(Constant(1), Div(Constant(1), x))
        expr = Pow(base, x)
        assert_almost_equal(calculate_limit(expr, x, math.inf), math.e)

    def test_x_pow_uno_su_x(self):
        """x^(1/x) -> 1."""
        x = _x()
        expr = Pow(x, Div(Constant(1), x))
        assert_almost_equal(calculate_limit(expr, x, math.inf), 1)

    def test_log_su_x(self):
        """log(x)/x -> 0."""
        self._require(Log)
        x = _x()
        expr = Div(Log(x), x)
        assert_almost_equal(calculate_limit(expr, x, math.inf), 0)

    def test_x_quadro_su_exp(self):
        """x^2/e^x -> 0."""
        self._require(Exp)
        x = _x()
        expr = Div(Pow(x, Constant(2)), Exp(x))
        assert_almost_equal(calculate_limit(expr, x, math.inf), 0)

    def test_exp_su_x_quadro(self):
        """e^x/x^2 -> ∞."""
        self._require(Exp)
        x = _x()
        expr = Div(Exp(x), Pow(x, Constant(2)))
        assert_almost_equal(calculate_limit(expr, x, math.inf), "∞")

    def test_x_sin_uno_su_x(self):
        """x·sin(1/x) -> 1 (via sostituzione t=1/x)."""
        self._require(Sin)
        x = _x()
        expr = Mul(x, Sin(Div(Constant(1), x)))
        assert_almost_equal(calculate_limit(expr, x, math.inf), 1)

    def test_polinomio_meno_infinito(self):
        """x^2 - x per x -> -∞ -> ∞."""
        x = _x()
        expr = _sub(Pow(x, Constant(2)), x)
        assert_almost_equal(calculate_limit(expr, x, -math.inf), "∞")


# =============================================================================
# TEST: casi patologici / limite inesistente
# =============================================================================

class TestPatologici:
    """Casi in cui il limite non esiste o richiede attenzione."""

    def _require(self, *classes):
        for c in classes:
            skip_if(c is None, f"classe {c} non disponibile")

    def test_valore_assoluto_finto(self):
        """1/x in 0 con side='both' -> indefinito."""
        x = _x()
        expr = Div(Constant(1), x)
        result = calculate_limit(expr, x, 0)
        # deve essere stringa (non un numero)
        assert isinstance(result, str), \
            f"atteso stringa di divergenza, ottenuto {result!r}"

    def test_sin_x_su_x_in_pi(self):
        """sin(x)/x in x=pi -> 0."""
        self._require(Sin)
        x = _x()
        expr = Div(Sin(x), x)
        assert_almost_equal(calculate_limit(expr, x, math.pi), 0)

    def test_discontinuita_salto(self):
        """x/|x| non è esprimibile senza Abs; testiamo 1/x con lati."""
        x = _x()
        expr = Div(Constant(1), x)
        left = calculate_limit(expr, x, 0, side='left')
        right = calculate_limit(expr, x, 0, side='right')
        assert_almost_equal(left, "-∞")
        assert_almost_equal(right, "∞")

    def test_limite_finito_con_asintoto_rimovibile(self):
        """(x^2 - 1)/(x - 1) in 1: discontinuità rimovibile -> 2."""
        x = _x()
        num = _sub(Pow(x, Constant(2)), Constant(1))
        den = _sub(x, Constant(1))
        expr = Div(num, den)
        assert_almost_equal(calculate_limit(expr, x, 1), 2)


# =============================================================================
# TEST: proprietà / invarianze
# =============================================================================

class TestProprieta:
    """Verifiche di coerenza e proprietà algebriche dei limiti."""

    def test_limite_somma(self):
        """lim(f+g) = lim f + lim g."""
        x = _x()
        f = Add(x, Constant(1))
        g = _sub(x, Constant(1))
        lf = calculate_limit(f, x, 2)
        lg = calculate_limit(g, x, 2)
        lfg = calculate_limit(Add(f, g), x, 2)
        assert_almost_equal(lfg, lf + lg)

    def test_limite_prodotto(self):
        """lim(f·g) = lim f · lim g."""
        x = _x()
        f = Add(x, Constant(1))
        g = Add(x, Constant(2))
        lf = calculate_limit(f, x, 1)
        lg = calculate_limit(g, x, 1)
        lfg = calculate_limit(Mul(f, g), x, 1)
        assert_almost_equal(lfg, lf * lg)

    def test_limite_quoziente(self):
        """lim(f/g) = lim f / lim g se lim g != 0."""
        x = _x()
        f = Add(x, Constant(1))
        g = Add(x, Constant(2))
        lf = calculate_limit(f, x, 1)
        lg = calculate_limit(g, x, 1)
        lfg = calculate_limit(Div(f, g), x, 1)
        assert_almost_equal(lfg, lf / lg)

    def test_coerenza_lati(self):
        """Se il limite bilaterale esiste finito, i due lati coincidono."""
        x = _x()
        expr = Add(Pow(x, Constant(2)), Constant(1))
        both = calculate_limit(expr, x, 2)
        left = calculate_limit(expr, x, 2, side='left')
        right = calculate_limit(expr, x, 2, side='right')
        if not isinstance(both, str):
            assert_almost_equal(left, both)
            assert_almost_equal(right, both)


# =============================================================================
# MAIN
# =============================================================================

def main():
    verbose = '-v' in sys.argv or '--verbose' in sys.argv
    filter_name = None
    for arg in sys.argv[1:]:
        if not arg.startswith('-'):
            filter_name = arg
            break

    runner = TestRunner(verbose=verbose)

    classes = [
        TestSostituzioneDiretta,
        TestLimitiNotevoli,
        TestSerie,
        TestInfinito,
        TestPatologici,
        TestProprieta,
    ]

    if filter_name:
        classes = [c for c in classes if filter_name.lower() in c.__name__.lower()]
        if not classes:
            print(f"Nessuna classe corrisponde a {filter_name!r}")
            return 1

    for cls in classes:
        runner.run(cls)

    success = runner.summary()
    return 0 if success else 1


if __name__ == '__main__':
    sys.exit(main())