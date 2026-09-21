"""
Modulo completo per matrici e sistemi lineari.
Supporta:
- Operazioni base: somma, prodotto, trasposta, scalare
- Determinante, inversa, rango, traccia
- Autovalori e autovettori
- Risoluzione sistemi: Gauss, Gauss-Jordan, Cramer, LU, Jacobi, Gauss-Seidel
- Matrici speciali: identità, zero, diagonale, triangolare
- Decomposizione LU
"""

import math
import cmath
from fractions import Fraction


class Matrix:
    """Rappresenta una matrice numerica con operazioni complete."""

    def __init__(self, data):
        if isinstance(data, Matrix):
            self.data = [row[:] for row in data.data]
        elif isinstance(data, list):
            if len(data) > 0 and isinstance(data[0], list):
                self.data = [list(row) for row in data]
            else:
                self.data = [[x] for x in data]
        else:
            raise ValueError("Matrix richiede una lista o Matrix")

        self.rows = len(self.data)
        self.cols = len(self.data[0]) if self.rows > 0 else 0

        for row in self.data:
            if len(row) != self.cols:
                raise ValueError("Tutte le righe devono avere la stessa lunghezza")

    # -------------------------------------------------------------------------
    # Metodi speciali
    # -------------------------------------------------------------------------
    def __repr__(self):
        return f"Matrix({self.data})"

    def __str__(self):
        return "\n".join("[" + " ".join(f"{x:8.4g}" for x in row) + "]" 
                         for row in self.data)

    def __eq__(self, other):
        if not isinstance(other, Matrix):
            return False
        if self.rows != other.rows or self.cols != other.cols:
            return False
        return all(abs(self.data[i][j] - other.data[i][j]) < 1e-10
                   for i in range(self.rows) for j in range(self.cols))

    def __add__(self, other):
        if not isinstance(other, Matrix):
            raise ValueError("Somma richiede due matrici")
        if self.rows != other.rows or self.cols != other.cols:
            raise ValueError("Dimensioni incompatibili per la somma")
        result = [[self.data[i][j] + other.data[i][j] for j in range(self.cols)]
                  for i in range(self.rows)]
        return Matrix(result)

    def __sub__(self, other):
        if not isinstance(other, Matrix):
            raise ValueError("Sottrazione richiede due matrici")
        if self.rows != other.rows or self.cols != other.cols:
            raise ValueError("Dimensioni incompatibili")
        result = [[self.data[i][j] - other.data[i][j] for j in range(self.cols)]
                  for i in range(self.rows)]
        return Matrix(result)

    def __mul__(self, other):
        if isinstance(other, (int, float, complex)):
            result = [[self.data[i][j] * other for j in range(self.cols)]
                      for i in range(self.rows)]
            return Matrix(result)
        if isinstance(other, Matrix):
            if self.cols != other.rows:
                raise ValueError(
                    f"Dimensioni incompatibili: {self.rows}x{self.cols} * {other.rows}x{other.cols}"
                )
            result = [[sum(self.data[i][k] * other.data[k][j] 
                          for k in range(self.cols))
                       for j in range(other.cols)]
                      for i in range(self.rows)]
            return Matrix(result)
        return NotImplemented

    def __rmul__(self, other):
        if isinstance(other, (int, float, complex)):
            return self.__mul__(other)
        return NotImplemented

    def __neg__(self):
        return self * (-1)

    def __pow__(self, n):
        """Potenza di matrice quadrata"""
        if self.rows != self.cols:
            raise ValueError("Potenza richiede matrice quadrata")
        if n == 0:
            return Matrix.identity(self.rows)
        if n < 0:
            return self.inverse() ** (-n)
        result = Matrix.identity(self.rows)
        for _ in range(n):
            result = result * self
        return result

    # -------------------------------------------------------------------------
    # Proprietà
    # -------------------------------------------------------------------------
    @property
    def T(self):
        return self.transpose()

    @property
    def det(self):
        return self.determinant()

    @property
    def I(self):
        return self.inverse()

    @property
    def shape(self):
        return (self.rows, self.cols)

    @property
    def is_square(self):
        return self.rows == self.cols

    @property
    def is_symmetric(self):
        if not self.is_square:
            return False
        return self == self.T

    @property
    def is_identity(self):
        if not self.is_square:
            return False
        for i in range(self.rows):
            for j in range(self.cols):
                expected = 1 if i == j else 0
                if abs(self.data[i][j] - expected) > 1e-10:
                    return False
        return True

    # -------------------------------------------------------------------------
    # Operazioni di base
    # -------------------------------------------------------------------------
    def transpose(self):
        result = [[self.data[j][i] for j in range(self.rows)]
                  for i in range(self.cols)]
        return Matrix(result)

    def trace(self):
        if not self.is_square:
            raise ValueError("Traccia richiede matrice quadrata")
        return sum(self.data[i][i] for i in range(self.rows))

    def rank(self):
        """Rango via eliminazione di Gauss"""
        A = [row[:] for row in self.data]
        m, n = self.rows, self.cols
        rank = 0
        for col in range(n):
            pivot = None
            for row in range(rank, m):
                if abs(A[row][col]) > 1e-10:
                    pivot = row
                    break
            if pivot is None:
                continue
            A[rank], A[pivot] = A[pivot], A[rank]
            pivot_val = A[rank][col]
            for j in range(col, n):
                A[rank][j] /= pivot_val
            for row in range(m):
                if row != rank and abs(A[row][col]) > 1e-10:
                    factor = A[row][col]
                    for j in range(col, n):
                        A[row][j] -= factor * A[rank][j]
            rank += 1
        return rank

    # -------------------------------------------------------------------------
    # Determinante e inversa
    # -------------------------------------------------------------------------
    def determinant(self):
        if not self.is_square:
            raise ValueError("Determinante richiede matrice quadrata")
        n = self.rows
        if n == 1:
            return self.data[0][0]
        if n == 2:
            return (self.data[0][0] * self.data[1][1] 
                    - self.data[0][1] * self.data[1][0])
        if n == 3:
            a, b, c = self.data[0]
            d, e, f = self.data[1]
            g, h, i = self.data[2]
            return a*(e*i - f*h) - b*(d*i - f*g) + c*(d*h - e*g)
        # Gauss con pivoting
        A = [row[:] for row in self.data]
        det = 1.0
        for i in range(n):
            pivot = max(range(i, n), key=lambda r: abs(A[r][i]))
            if abs(A[pivot][i]) < 1e-12:
                return 0
            if pivot != i:
                A[i], A[pivot] = A[pivot], A[i]
                det = -det
            det *= A[i][i]
            for k in range(i+1, n):
                factor = A[k][i] / A[i][i]
                for j in range(i, n):
                    A[k][j] -= factor * A[i][j]
        return det

    def minor(self, i, j):
        """Matrice minore (rimuove riga i e colonna j)"""
        return Matrix([[self.data[r][c] for c in range(self.cols) if c != j]
                       for r in range(self.rows) if r != i])

    def cofactor(self, i, j):
        return ((-1) ** (i + j)) * self.minor(i, j).determinant()

    def inverse(self):
        if not self.is_square:
            raise ValueError("Inversa richiede matrice quadrata")
        n = self.rows
        det = self.determinant()
        if abs(det) < 1e-12:
            raise ValueError("Matrice singolare (determinante = 0)")
        if n == 1:
            return Matrix([[1 / self.data[0][0]]])
        if n == 2:
            a, b = self.data[0]
            c, d = self.data[1]
            return Matrix([[d/det, -b/det], [-c/det, a/det]])
        return self._gauss_jordan_inverse()

    def _gauss_jordan_inverse(self):
        n = self.rows
        aug = [[float(self.data[i][j]) for j in range(n)] 
               + [1.0 if i == j else 0.0 for j in range(n)]
               for i in range(n)]
        for i in range(n):
            pivot = max(range(i, n), key=lambda r: abs(aug[r][i]))
            if abs(aug[pivot][i]) < 1e-12:
                raise ValueError("Matrice singolare")
            aug[i], aug[pivot] = aug[pivot], aug[i]
            pivot_val = aug[i][i]
            for j in range(2 * n):
                aug[i][j] /= pivot_val
            for k in range(n):
                if k != i:
                    factor = aug[k][i]
                    for j in range(2 * n):
                        aug[k][j] -= factor * aug[i][j]
        return Matrix([[aug[i][j + n] for j in range(n)] for i in range(n)])

    # -------------------------------------------------------------------------
    # Autovalori e autovettori
    # -------------------------------------------------------------------------
    def eigenvalues(self):
        """Autovalori via polinomio caratteristico (numpy-like)"""
        if not self.is_square:
            raise ValueError("Autovalori richiedono matrice quadrata")
        try:
            import numpy as np
            A = np.array(self.data, dtype=float)
            vals = np.linalg.eigvals(A)
            return [complex(v) for v in vals]
        except ImportError:
            return self._eigenvalues_2x2()

    def _eigenvalues_2x2(self):
        a, b = self.data[0]
        c, d = self.data[1]
        tr = a + d
        det = a*d - b*c
        disc = tr*tr - 4*det
        if disc >= 0:
            r1 = (tr + math.sqrt(disc)) / 2
            r2 = (tr - math.sqrt(disc)) / 2
            return [r1, r2]
        else:
            re = tr / 2
            im = math.sqrt(-disc) / 2
            return [complex(re, im), complex(re, -im)]

    def eigenvectors(self):
        """Autovettori normalizzati (solo 2x2 o via numpy)"""
        try:
            import numpy as np
            A = np.array(self.data, dtype=float)
            vals, vecs = np.linalg.eig(A)
            return vals, vecs
        except ImportError:
            return None, None

    # -------------------------------------------------------------------------
    # Decomposizione LU
    # -------------------------------------------------------------------------
    def lu_decomposition(self):
        """Decomposizione PA = LU"""
        if not self.is_square:
            raise ValueError("LU richiede matrice quadrata")
        n = self.rows
        A = [row[:] for row in self.data]
        L = [[0.0]*n for _ in range(n)]
        U = [[0.0]*n for _ in range(n)]
        P = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
        
        for k in range(n):
            pivot = max(range(k, n), key=lambda r: abs(A[r][k]))
            if abs(A[pivot][k]) < 1e-12:
                raise ValueError("Matrice singolare")
            if pivot != k:
                A[k], A[pivot] = A[pivot], A[k]
                P[k], P[pivot] = P[pivot], P[k]
                L[k], L[pivot] = L[pivot], L[k]
            L[k][k] = 1.0
            for i in range(k+1, n):
                L[i][k] = A[i][k] / A[k][k]
                for j in range(k, n):
                    A[i][j] -= L[i][k] * A[k][j]
            for j in range(k, n):
                U[k][j] = A[k][j]
        
        return Matrix(L), Matrix(U), Matrix(P)

    # -------------------------------------------------------------------------
    # Output LaTeX
    # -------------------------------------------------------------------------
    def to_latex(self):
        rows_latex = []
        for row in self.data:
            row_str = " & ".join(self._format_element(x) for x in row)
            rows_latex.append(row_str)
        body = " \\\\ ".join(rows_latex)
        return f"\\begin{{pmatrix}} {body} \\end{{pmatrix}}"

    def _format_element(self, x):
        if isinstance(x, complex):
            if abs(x.imag) < 1e-10:
                x = x.real
            else:
                re = x.real
                im = x.imag
                sign = "+" if im >= 0 else "-"
                return f"{re:.4g} {sign} {abs(im):.4g}i"
        if isinstance(x, float):
            if abs(x - round(x)) < 1e-10:
                return str(int(round(x)))
            return f"{x:.4g}"
        return str(x)

    # -------------------------------------------------------------------------
    # Costruttori
    # -------------------------------------------------------------------------
    @staticmethod
    def identity(n):
        return Matrix([[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)])

    @staticmethod
    def zeros(rows, cols):
        return Matrix([[0.0]*cols for _ in range(rows)])

    @staticmethod
    def ones(rows, cols):
        return Matrix([[1.0]*cols for _ in range(rows)])

    @staticmethod
    def diagonal(values):
        n = len(values)
        return Matrix([[values[i] if i == j else 0.0 for j in range(n)] for i in range(n)])

    @staticmethod
    def from_string(s):
        """Parsa da stringa tipo '1,2;3,4'"""
        rows = s.strip().split(';')
        data = []
        for row in rows:
            data.append([float(x.strip()) for x in row.split(',')])
        return Matrix(data)


# =============================================================================
# RISOLUZIONE SISTEMI LINEARI
# =============================================================================

def _matrix_to_list(A):
    if isinstance(A, Matrix):
        return [row[:] for row in A.data]
    return [list(row) for row in A]


def _vector_to_list(b):
    if isinstance(b, Matrix):
        return [b.data[i][0] for i in range(b.rows)]
    if isinstance(b, list) and len(b) > 0 and isinstance(b[0], list):
        return [b[i][0] for i in range(len(b))]
    return list(b)


def solve_gauss(A, b):
    """Eliminazione di Gauss con pivoting parziale"""
    A = _matrix_to_list(A)
    b = _vector_to_list(b)
    n = len(A)
    if len(b) != n:
        raise ValueError("Dimensioni incompatibili")

    aug = [[float(A[i][j]) for j in range(n)] + [float(b[i])] for i in range(n)]

    for i in range(n):
        pivot = max(range(i, n), key=lambda r: abs(aug[r][i]))
        if abs(aug[pivot][i]) < 1e-12:
            raise ValueError("Sistema singolare")
        aug[i], aug[pivot] = aug[pivot], aug[i]
        for k in range(i+1, n):
            factor = aug[k][i] / aug[i][i]
            for j in range(i, n+1):
                aug[k][j] -= factor * aug[i][j]

    x = [0.0] * n
    for i in range(n-1, -1, -1):
        x[i] = aug[i][n]
        for j in range(i+1, n):
            x[i] -= aug[i][j] * x[j]
        x[i] /= aug[i][i]
    return x


def solve_gauss_jordan(A, b):
    """Gauss-Jordan"""
    A = _matrix_to_list(A)
    b = _vector_to_list(b)
    n = len(A)
    aug = [[float(A[i][j]) for j in range(n)] + [float(b[i])] for i in range(n)]

    for i in range(n):
        pivot = max(range(i, n), key=lambda r: abs(aug[r][i]))
        if abs(aug[pivot][i]) < 1e-12:
            raise ValueError("Sistema singolare")
        aug[i], aug[pivot] = aug[pivot], aug[i]
        pivot_val = aug[i][i]
        for j in range(n+1):
            aug[i][j] /= pivot_val
        for k in range(n):
            if k != i:
                factor = aug[k][i]
                for j in range(n+1):
                    aug[k][j] -= factor * aug[i][j]
    return [aug[i][n] for i in range(n)]


def solve_cramer(A, b):
    """Regola di Cramer"""
    A_mat = A if isinstance(A, Matrix) else Matrix(A)
    b_list = _vector_to_list(b)
    det_A = A_mat.determinant()
    if abs(det_A) < 1e-12:
        raise ValueError("Sistema singolare")
    n = A_mat.rows
    x = []
    for i in range(n):
        A_i_data = [row[:] for row in A_mat.data]
        for j in range(n):
            A_i_data[j][i] = b_list[j]
        x.append(Matrix(A_i_data).determinant() / det_A)
    return x


def solve_lu(A, b):
    """Risoluzione via decomposizione LU"""
    A_mat = A if isinstance(A, Matrix) else Matrix(A)
    b_list = _vector_to_list(b)
    L, U, P = A_mat.lu_decomposition()
    n = A_mat.rows
    
    # Risolvi Ly = Pb
    Pb = P * Matrix([[x] for x in b_list])
    Pb_list = [Pb.data[i][0] for i in range(n)]
    
    y = [0.0] * n
    for i in range(n):
        y[i] = Pb_list[i] - sum(L.data[i][j] * y[j] for j in range(i))
    
    # Risolvi Ux = y
    x = [0.0] * n
    for i in range(n-1, -1, -1):
        x[i] = (y[i] - sum(U.data[i][j] * x[j] for j in range(i+1, n))) / U.data[i][i]
    
    return x


def solve_jacobi(A, b, x0=None, tol=1e-10, max_iter=1000):
    """Metodo iterativo di Jacobi"""
    A = _matrix_to_list(A)
    b = _vector_to_list(b)
    n = len(A)
    if x0 is None:
        x0 = [0.0] * n
    x = x0[:]
    
    for _ in range(max_iter):
        x_new = [0.0] * n
        for i in range(n):
            s = sum(A[i][j] * x[j] for j in range(n) if j != i)
            if abs(A[i][i]) < 1e-12:
                raise ValueError("Zero sulla diagonale")
            x_new[i] = (b[i] - s) / A[i][i]
        if all(abs(x_new[i] - x[i]) < tol for i in range(n)):
            return x_new
        x = x_new
    raise ValueError("Jacobi non converge")


def solve_gauss_seidel(A, b, x0=None, tol=1e-10, max_iter=1000):
    """Metodo iterativo di Gauss-Seidel"""
    A = _matrix_to_list(A)
    b = _vector_to_list(b)
    n = len(A)
    if x0 is None:
        x0 = [0.0] * n
    x = x0[:]
    
    for _ in range(max_iter):
        x_old = x[:]
        for i in range(n):
            s1 = sum(A[i][j] * x[j] for j in range(i))
            s2 = sum(A[i][j] * x_old[j] for j in range(i+1, n))
            if abs(A[i][i]) < 1e-12:
                raise ValueError("Zero sulla diagonale")
            x[i] = (b[i] - s1 - s2) / A[i][i]
        if all(abs(x[i] - x_old[i]) < tol for i in range(n)):
            return x
    raise ValueError("Gauss-Seidel non converge")


def solve_system(A, b, method='gauss'):
    """Dispatcher per i vari metodi"""
    methods = {
        'gauss': solve_gauss,
        'gauss-jordan': solve_gauss_jordan,
        'cramer': solve_cramer,
        'lu': solve_lu,
        'jacobi': solve_jacobi,
        'gauss-seidel': solve_gauss_seidel,
    }
    if method not in methods:
        raise ValueError(f"Metodo sconosciuto: {method}")
    return methods[method](A, b)


# =============================================================================
# TEST
# =============================================================================
if __name__ == "__main__":
    A = Matrix([[2, 1, -1], [-3, -1, 2], [-2, 1, 2]])
    b = [8, -11, -3]
    print("Matrice A:")
    print(A)
    print(f"det(A) = {A.determinant():.4f}")
    print(f"Rango = {A.rank()}")
    print(f"Traccia = {A.trace()}")
    print(f"Autovalori = {A.eigenvalues()}")
    print("\nSoluzione (Gauss):", solve_gauss(A, b))
    print("Soluzione (Cramer):", solve_cramer(A, b))
    print("Soluzione (LU):", solve_lu(A, b))