"""
Modulo completo per la generazione di frattali 3D.
"""

import numpy as np
import math


# =============================================================================
# MANDELBULB
# =============================================================================

def mandelbulb_distance(x, y, z, power=8, max_iter=8):
    r = math.sqrt(x*x + y*y + z*z)
    if r < 1e-10:
        return 0.0
    
    theta = math.acos(max(-1.0, min(1.0, z / r)))
    phi = math.atan2(y, x)
    
    dr = 1.0
    zr, ztheta, zphi = r, theta, phi
    
    for i in range(max_iter):
        dr = (power * (zr ** (power - 1))) * dr + 1.0
        zr = zr ** power
        ztheta = ztheta * power
        zphi = zphi * power
        
        sin_theta = math.sin(ztheta)
        x_new = zr * sin_theta * math.cos(zphi) + x
        y_new = zr * sin_theta * math.sin(zphi) + y
        z_new = zr * math.cos(ztheta) + z
        
        zr_new = math.sqrt(x_new*x_new + y_new*y_new + z_new*z_new)
        if zr_new < 1e-10:
            break
        
        ztheta = math.acos(max(-1.0, min(1.0, z_new / zr_new)))
        zphi = math.atan2(y_new, x_new)
        zr = zr_new
        
        if zr > 2.0:
            break
    
    return 0.5 * math.log(zr) * zr / dr


def generate_mandelbulb(grid_size=35, extent=1.5, power=8, max_iter=8):
    coords = np.linspace(-extent, extent, grid_size)
    X, Y, Z = np.meshgrid(coords, coords, coords, indexing='ij')
    V = np.zeros((grid_size, grid_size, grid_size))
    threshold = 0.05
    
    for i in range(grid_size):
        for j in range(grid_size):
            for k in range(grid_size):
                x, y, z = X[i,j,k], Y[i,j,k], Z[i,j,k]
                try:
                    d = mandelbulb_distance(x, y, z, power, max_iter)
                    V[i,j,k] = 1.0 if d < threshold else 0.0
                except:
                    V[i,j,k] = 0.0
    
    return X, Y, Z, V


# =============================================================================
# MANDELBOX
# =============================================================================

def mandelbox_distance(x, y, z, scale=-1.5, max_iter=8,
                       min_radius=0.5, fixed_radius=1.0):
    dr = 1.0
    cx, cy, cz = x, y, z
    
    for i in range(max_iter):
        cx = max(-1.0, min(1.0, cx)) * 2 - cx
        cy = max(-1.0, min(1.0, cy)) * 2 - cy
        cz = max(-1.0, min(1.0, cz)) * 2 - cz
        
        r2 = cx*cx + cy*cy + cz*cz
        if r2 < min_radius * min_radius:
            factor = (fixed_radius * fixed_radius) / (min_radius * min_radius)
            cx *= factor; cy *= factor; cz *= factor
            dr *= abs(factor)
        elif r2 < fixed_radius * fixed_radius:
            factor = (fixed_radius * fixed_radius) / r2
            cx *= factor; cy *= factor; cz *= factor
            dr *= abs(factor)
        
        cx = cx * scale + x
        cy = cy * scale + y
        cz = cz * scale + z
        dr = dr * abs(scale) + 1.0
        
        r = math.sqrt(cx*cx + cy*cy + cz*cz)
        if r > 100:
            break
    
    return r / abs(dr)


def generate_mandelbox(grid_size=35, extent=3.0, scale=-1.5, max_iter=8):
    coords = np.linspace(-extent, extent, grid_size)
    X, Y, Z = np.meshgrid(coords, coords, coords, indexing='ij')
    V = np.zeros((grid_size, grid_size, grid_size))
    threshold = 0.1
    
    for i in range(grid_size):
        for j in range(grid_size):
            for k in range(grid_size):
                x, y, z = X[i,j,k], Y[i,j,k], Z[i,j,k]
                try:
                    d = mandelbox_distance(x, y, z, scale, max_iter)
                    V[i,j,k] = 1.0 if d < threshold else 0.0
                except:
                    V[i,j,k] = 0.0
    
    return X, Y, Z, V


# =============================================================================
# JULIA 3D (Quaternionico)
# =============================================================================

def quaternion_multiply(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return (
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2
    )


def julia3d_escape(x, y, z, c=(0.0, 0.5, -0.5, 0.5), max_iter=8):
    q = (x, y, z, 0.0)
    
    for i in range(max_iter):
        q = quaternion_multiply(q, q)
        q = (q[0] + c[0], q[1] + c[1], q[2] + c[2], q[3] + c[3])
        
        r2 = q[0]**2 + q[1]**2 + q[2]**2 + q[3]**2
        if r2 > 4:
            return i
    
    return max_iter


def generate_julia3d(grid_size=35, extent=1.5, c=(0.0, 0.5, -0.5, 0.5), max_iter=8):
    coords = np.linspace(-extent, extent, grid_size)
    X, Y, Z = np.meshgrid(coords, coords, coords, indexing='ij')
    V = np.zeros((grid_size, grid_size, grid_size))
    
    for i in range(grid_size):
        for j in range(grid_size):
            for k in range(grid_size):
                x, y, z = X[i,j,k], Y[i,j,k], Z[i,j,k]
                try:
                    esc = julia3d_escape(x, y, z, c, max_iter)
                    V[i,j,k] = 1.0 if esc >= max_iter else 0.0
                except:
                    V[i,j,k] = 0.0
    
    return X, Y, Z, V


# =============================================================================
# SIERPINSKI TETRAHEDRON — VERSIONE CORRETTA CON TEST BINARIO
# =============================================================================

def sierpinski_tetrahedron_point(x, y, z, max_iter=12):
    """
    Test di appartenenza al tetraedro di Sierpinski.
    
    Il tetraedro di Sierpinski è l'insieme dei punti (x, y, z) in [-1, 1]³
    con vertici:
        v0 = (1, 1, 1)
        v1 = (1, -1, -1)
        v2 = (-1, 1, -1)
        v3 = (-1, -1, 1)
    
    Test: mappa a [0, 1]³ e verifica che, per ogni bit nella rappresentazione
    binaria, AL MASSIMO una delle tre coordinate abbia il bit a 1.
    """
    # Mappa a [0, 1]
    X = (x + 1) / 2
    Y = (y + 1) / 2
    Z = (z + 1) / 2
    
    # Verifica limiti
    if X < 0 or X >= 1 or Y < 0 or Y >= 1 or Z < 0 or Z >= 1:
        return False
    
    # Test bit: per ogni iterazione, controlla il bit più significativo
    for _ in range(max_iter):
        bx = 1 if X >= 0.5 else 0
        by = 1 if Y >= 0.5 else 0
        bz = 1 if Z >= 0.5 else 0
        
        # Al massimo UNO dei tre bit deve essere 1
        if bx + by + bz > 1:
            return False
        
        # Rimuovi il bit corrente e passa al successivo
        X = (X * 2) % 1
        Y = (Y * 2) % 1
        Z = (Z * 2) % 1
    
    return True


def generate_sierpinski3d(grid_size=40, extent=1.2, max_iter=12):
    vertices = np.array([
        [1, 1, 1],
        [1, -1, -1],
        [-1, 1, -1],
        [-1, -1, 1],
    ], dtype=float)
    
    n_points = max(50000, grid_size * grid_size * 30)
    
    # Genera tutti i punti vettorizzati
    p = np.array([0.1, 0.1, 0.1])
    points = np.zeros((n_points, 3))
    
    indices = np.random.randint(0, 4, n_points)
    for i in range(n_points):
        p = (p + vertices[indices[i]]) / 2
        points[i] = p
    
    coords = np.linspace(-extent, extent, grid_size)
    X, Y, Z = np.meshgrid(coords, coords, coords, indexing='ij')
    V = np.zeros((grid_size, grid_size, grid_size))
    
    voxel_size = (extent * 2) / (grid_size - 1)
    threshold_sq = (voxel_size * 0.75) ** 2
    
    # Vettorizzato: per ogni punto del frattale, marca i voxel vicini
    for pt in points:
        # Trova l'indice del voxel più vicino
        ix = int(round((pt[0] + extent) / voxel_size))
        iy = int(round((pt[1] + extent) / voxel_size))
        iz = int(round((pt[2] + extent) / voxel_size))
        
        if 0 <= ix < grid_size and 0 <= iy < grid_size and 0 <= iz < grid_size:
            V[ix, iy, iz] = 1.0
    
    return X, Y, Z, V


# =============================================================================
# MENGER SPONGE
# =============================================================================

def menger_point_in_sponge(x, y, z, level=3):
    """Verifica se un punto è dentro la spugna di Menger."""
    px, py, pz = x, y, z
    
    for _ in range(level):
        px = px * 1.5 + 1.5
        py = py * 1.5 + 1.5
        pz = pz * 1.5 + 1.5
        
        if px < 0 or px >= 3 or py < 0 or py >= 3 or pz < 0 or pz >= 3:
            return False
        
        lx = (px % 1) * 3
        ly = (py % 1) * 3
        lz = (pz % 1) * 3
        
        count = 0
        if 1 <= lx < 2: count += 1
        if 1 <= ly < 2: count += 1
        if 1 <= lz < 2: count += 1
        
        if count >= 2:
            return False
        
        px = px % 1
        py = py % 1
        pz = pz % 1
    
    return True


def generate_menger3d(grid_size=40, extent=1.0, level=3):
    coords = np.linspace(-extent, extent, grid_size)
    X, Y, Z = np.meshgrid(coords, coords, coords, indexing='ij')
    V = np.zeros((grid_size, grid_size, grid_size))
    
    for i in range(grid_size):
        for j in range(grid_size):
            for k in range(grid_size):
                x, y, z = X[i,j,k], Y[i,j,k], Z[i,j,k]
                try:
                    if menger_point_in_sponge(x, y, z, level):
                        V[i,j,k] = 1.0
                except:
                    V[i,j,k] = 0.0
    
    return X, Y, Z, V


# =============================================================================
# GENERATORE PRINCIPALE
# =============================================================================

def generate_fractal3d(fractal_type='mandelbulb', grid_size=35,
                       max_iter=8, **kwargs):
    grid_size = min(grid_size, 60)
    grid_size = max(grid_size, 15)
    max_iter = min(max_iter, 12)
    max_iter = max(max_iter, 3)
    
    if fractal_type == 'mandelbulb':
        power = int(kwargs.get('power', 8))
        extent = float(kwargs.get('extent', 1.5))
        return generate_mandelbulb(grid_size, extent, power, max_iter)
    
    elif fractal_type == 'mandelbox':
        scale = float(kwargs.get('scale', -1.5))
        extent = float(kwargs.get('extent', 3.0))
        return generate_mandelbox(grid_size, extent, scale, max_iter)
    
    elif fractal_type == 'julia3d':
        c = kwargs.get('c', (0.0, 0.5, -0.5, 0.5))
        extent = float(kwargs.get('extent', 1.5))
        return generate_julia3d(grid_size, extent, c, max_iter)
    
    elif fractal_type == 'sierpinski':
        extent = float(kwargs.get('extent', 1.2))
        return generate_sierpinski3d(grid_size, extent, max_iter)
    
    elif fractal_type == 'menger':
        extent = float(kwargs.get('extent', 1.0))
        level = int(kwargs.get('level', 3))
        return generate_menger3d(grid_size, extent, level)
    
    else:
        raise ValueError(f"Tipo frattale 3D sconosciuto: {fractal_type}")


def fractal3d_stats(V):
    V_arr = np.array(V)
    total = V_arr.size
    inside = int((V_arr > 0).sum())
    return {
        'total_points': total,
        'inside_points': inside,
        'fraction': round(inside / total, 4) if total > 0 else 0
    }


def fractal3d_to_plotly_data(X, Y, Z, V):
    """Converte la griglia 3D in formato Plotly isosurface."""
    X = np.array(X)
    Y = np.array(Y)
    Z = np.array(Z)
    V = np.array(V)
    
    x_vals = X[:, 0, 0].tolist()
    y_vals = Y[0, :, 0].tolist()
    z_vals = Z[0, 0, :].tolist()
    v_vals = V.tolist()
    
    return x_vals, y_vals, z_vals, v_vals


# =============================================================================
# TEST
# =============================================================================

if __name__ == "__main__":
    import time
    
    print("=" * 60)
    print("Test frattali 3D")
    print("=" * 60)
    
    for ftype in ['mandelbulb', 'mandelbox', 'julia3d', 'sierpinski', 'menger']:
        t0 = time.time()
        try:
            kwargs = {}
            if ftype == 'mandelbulb':
                kwargs = {'power': 8, 'extent': 1.5}
            elif ftype == 'mandelbox':
                kwargs = {'scale': -1.5, 'extent': 3.0}
            elif ftype == 'julia3d':
                kwargs = {'c': (0.0, 0.5, -0.5, 0.5), 'extent': 1.5}
            elif ftype == 'sierpinski':
                kwargs = {'extent': 1.2}
            elif ftype == 'menger':
                kwargs = {'extent': 1.0, 'level': 3}
            
            X, Y, Z, V = generate_fractal3d(ftype, grid_size=20, max_iter=12, **kwargs)
            stats = fractal3d_stats(V)
            dt = time.time() - t0
            
            print(f"{ftype:15s}: {stats['inside_points']:5d}/{stats['total_points']:5d} "
                  f"({stats['fraction']*100:5.1f}%) in {dt:.2f}s")
        except Exception as e:
            print(f"{ftype:15s}: ERRORE - {e}")