"""
Modulo completo per la generazione di frattali.

Frattali supportati:
- Mandelbrot: z_{n+1} = z_n² + c
- Julia: z_{n+1} = z_n² + c (c fisso)
- Burning Ship: z_{n+1} = (|Re(z_n)| + i|Im(z_n)|)² + c
- Tricorn: z_{n+1} = conj(z_n)² + c
- Newton: per le radici di un polinomio
- Lyapunov: esponente di Lyapunov di una sequenza

Restituisce array di colori RGB pronti per l'immagine.
"""

import numpy as np
import cmath
import math


# =============================================================================
# PALETTE DI COLORI
# =============================================================================

class ColorPalette:
    """Palette di colori per i frattali."""
    
    @staticmethod
    def get_palette(name, n_colors=256):
        """
        Restituisce una palette di n_colors colori come array (n, 3).
        
        Palette disponibili:
        - fire: rosso/arancione/giallo
        - ocean: blu/ciano/bianco
        - rainbow: spettro completo
        - grayscale: bianco/nero
        - viridis: verde/blu (come matplotlib)
        - plasma: viola/rosa/giallo
        """
        if name == 'fire':
            return ColorPalette._fire(n_colors)
        elif name == 'ocean':
            return ColorPalette._ocean(n_colors)
        elif name == 'rainbow':
            return ColorPalette._rainbow(n_colors)
        elif name == 'grayscale':
            return ColorPalette._grayscale(n_colors)
        elif name == 'viridis':
            return ColorPalette._viridis(n_colors)
        elif name == 'plasma':
            return ColorPalette._plasma(n_colors)
        else:
            return ColorPalette._fire(n_colors)
    
    @staticmethod
    def _fire(n):
        colors = np.zeros((n, 3), dtype=np.uint8)
        for i in range(n):
            t = i / max(n - 1, 1)
            # Rosso
            colors[i, 0] = int(255 * min(1, t * 3))
            # Verde
            colors[i, 1] = int(255 * max(0, min(1, t * 3 - 1)))
            # Blu
            colors[i, 2] = int(255 * max(0, min(1, t * 3 - 2)))
        return colors
    
    @staticmethod
    def _ocean(n):
        colors = np.zeros((n, 3), dtype=np.uint8)
        for i in range(n):
            t = i / max(n - 1, 1)
            colors[i, 0] = int(255 * max(0, t * 2 - 1))  # R
            colors[i, 1] = int(255 * min(1, t * 2))       # G
            colors[i, 2] = int(255 * min(1, t * 1.5))     # B
        return colors
    
    @staticmethod
    def _rainbow(n):
        colors = np.zeros((n, 3), dtype=np.uint8)
        for i in range(n):
            t = i / max(n - 1, 1)
            h = t * 6  # 0-6
            c = 1.0
            x = c * (1 - abs(h % 2 - 1))
            if h < 1:   r, g, b = c, x, 0
            elif h < 2: r, g, b = x, c, 0
            elif h < 3: r, g, b = 0, c, x
            elif h < 4: r, g, b = 0, x, c
            elif h < 5: r, g, b = x, 0, c
            else:       r, g, b = c, 0, x
            colors[i] = [int(255 * r), int(255 * g), int(255 * b)]
        return colors
    
    @staticmethod
    def _grayscale(n):
        colors = np.zeros((n, 3), dtype=np.uint8)
        for i in range(n):
            v = int(255 * i / max(n - 1, 1))
            colors[i] = [v, v, v]
        return colors
    
    @staticmethod
    def _viridis(n):
        # Approssimazione di viridis
        colors = np.zeros((n, 3), dtype=np.uint8)
        for i in range(n):
            t = i / max(n - 1, 1)
            r = int(255 * (0.267 + t * (0.993 - 0.267) + math.sin(t * math.pi) * 0.1))
            g = int(255 * (0.005 + t * 0.906 + math.sin(t * math.pi) * 0.05))
            b = int(255 * (0.329 + t * (0.145 - 0.329) + math.sin(t * math.pi) * 0.15))
            colors[i] = [min(255, max(0, r)), min(255, max(0, g)), min(255, max(0, b))]
        return colors
    
    @staticmethod
    def _plasma(n):
        # Approssimazione di plasma
        colors = np.zeros((n, 3), dtype=np.uint8)
        for i in range(n):
            t = i / max(n - 1, 1)
            r = int(255 * (0.05 + t * 0.94))
            g = int(255 * (0.03 + abs(math.sin(t * math.pi * 2)) * 0.4))
            b = int(255 * (0.5 - t * 0.4 + math.sin(t * math.pi) * 0.3))
            colors[i] = [min(255, max(0, r)), min(255, max(0, g)), min(255, max(0, b))]
        return colors


# =============================================================================
# GENERATORI DI FRATTALI
# =============================================================================

def generate_mandelbrot(width, height, x_min, x_max, y_min, y_max,
                        max_iter=100, palette='fire'):
    """
    Genera l'insieme di Mandelbrot.
    z_{n+1} = z_n² + c
    """
    colors = ColorPalette.get_palette(palette, max_iter + 1)
    
    x = np.linspace(x_min, x_max, width)
    y = np.linspace(y_min, y_max, height)
    X, Y = np.meshgrid(x, y)
    C = X + 1j * Y
    Z = np.zeros_like(C)
    
    iterations = np.zeros(C.shape, dtype=int)
    mask = np.ones(C.shape, dtype=bool)
    
    for i in range(max_iter):
        Z[mask] = Z[mask] ** 2 + C[mask]
        diverged = np.abs(Z) > 2
        iterations[diverged & mask] = i
        mask = mask & ~diverged
        if not mask.any():
            break
    
    iterations[mask] = max_iter
    
    # Applica palette
    img = np.zeros((height, width, 3), dtype=np.uint8)
    for i in range(height):
        for j in range(width):
            it = iterations[i, j]
            if it >= max_iter:
                img[i, j] = [0, 0, 0]  # Nero per punti nell'insieme
            else:
                img[i, j] = colors[min(it, max_iter)]
    
    return img, iterations


def generate_julia(width, height, x_min, x_max, y_min, y_max,
                   c_real=-0.7, c_imag=0.27015, max_iter=100, palette='fire'):
    """
    Genera l'insieme di Julia per z_{n+1} = z_n² + c.
    """
    colors = ColorPalette.get_palette(palette, max_iter + 1)
    
    x = np.linspace(x_min, x_max, width)
    y = np.linspace(y_min, y_max, height)
    X, Y = np.meshgrid(x, y)
    Z = X + 1j * Y
    c = complex(c_real, c_imag)
    
    iterations = np.zeros(Z.shape, dtype=int)
    mask = np.ones(Z.shape, dtype=bool)
    
    for i in range(max_iter):
        Z[mask] = Z[mask] ** 2 + c
        diverged = np.abs(Z) > 2
        iterations[diverged & mask] = i
        mask = mask & ~diverged
        if not mask.any():
            break
    
    iterations[mask] = max_iter
    
    img = np.zeros((height, width, 3), dtype=np.uint8)
    for i in range(height):
        for j in range(width):
            it = iterations[i, j]
            if it >= max_iter:
                img[i, j] = [0, 0, 0]
            else:
                img[i, j] = colors[min(it, max_iter)]
    
    return img, iterations


def generate_burning_ship(width, height, x_min, x_max, y_min, y_max,
                          max_iter=100, palette='fire'):
    """
    Burning Ship: z_{n+1} = (|Re(z_n)| + i|Im(z_n)|)² + c
    """
    colors = ColorPalette.get_palette(palette, max_iter + 1)
    
    x = np.linspace(x_min, x_max, width)
    y = np.linspace(y_min, y_max, height)
    X, Y = np.meshgrid(x, y)
    C = X + 1j * Y
    Z = np.zeros_like(C)
    
    iterations = np.zeros(C.shape, dtype=int)
    mask = np.ones(C.shape, dtype=bool)
    
    for i in range(max_iter):
        Z_real = np.abs(Z[mask].real)
        Z_imag = np.abs(Z[mask].imag)
        Z[mask] = (Z_real + 1j * Z_imag) ** 2 + C[mask]
        diverged = np.abs(Z) > 2
        iterations[diverged & mask] = i
        mask = mask & ~diverged
        if not mask.any():
            break
    
    iterations[mask] = max_iter
    
    img = np.zeros((height, width, 3), dtype=np.uint8)
    for i in range(height):
        for j in range(width):
            it = iterations[i, j]
            if it >= max_iter:
                img[i, j] = [0, 0, 0]
            else:
                img[i, j] = colors[min(it, max_iter)]
    
    return img, iterations


def generate_tricorn(width, height, x_min, x_max, y_min, y_max,
                     max_iter=100, palette='fire'):
    """
    Tricorn (Mandelbar): z_{n+1} = conj(z_n)² + c
    """
    colors = ColorPalette.get_palette(palette, max_iter + 1)
    
    x = np.linspace(x_min, x_max, width)
    y = np.linspace(y_min, y_max, height)
    X, Y = np.meshgrid(x, y)
    C = X + 1j * Y
    Z = np.zeros_like(C)
    
    iterations = np.zeros(C.shape, dtype=int)
    mask = np.ones(C.shape, dtype=bool)
    
    for i in range(max_iter):
        Z[mask] = np.conj(Z[mask]) ** 2 + C[mask]
        diverged = np.abs(Z) > 2
        iterations[diverged & mask] = i
        mask = mask & ~diverged
        if not mask.any():
            break
    
    iterations[mask] = max_iter
    
    img = np.zeros((height, width, 3), dtype=np.uint8)
    for i in range(height):
        for j in range(width):
            it = iterations[i, j]
            if it >= max_iter:
                img[i, j] = [0, 0, 0]
            else:
                img[i, j] = colors[min(it, max_iter)]
    
    return img, iterations


def generate_newton(width, height, x_min, x_max, y_min, y_max,
                    max_iter=50, palette='viridis', tolerance=1e-6):
    """
    Frattale di Newton per z³ - 1 = 0.
    z_{n+1} = z_n - f(z_n)/f'(z_n)
    """
    colors = ColorPalette.get_palette(palette, max_iter + 1)
    
    # Radici di z³ - 1 = 0
    roots = [1.0, complex(-0.5, math.sqrt(3)/2), complex(-0.5, -math.sqrt(3)/2)]
    
    x = np.linspace(x_min, x_max, width)
    y = np.linspace(y_min, y_max, height)
    X, Y = np.meshgrid(x, y)
    Z = X + 1j * Y
    
    iterations = np.zeros(Z.shape, dtype=int)
    converged_to = np.zeros(Z.shape, dtype=int)  # 1, 2, 3 = radice, 0 = non convergiuto
    mask = np.ones(Z.shape, dtype=bool)
    
    for i in range(max_iter):
        # f(z) = z³ - 1, f'(z) = 3z²
        f = Z[mask] ** 3 - 1
        fp = 3 * Z[mask] ** 2
        Z[mask] = Z[mask] - f / fp
        
        # Verifica convergenza
        for idx, (r_idx, root) in enumerate(zip([1, 2, 3], roots)):
            converged = np.abs(Z - root) < tolerance
            converged_to[converged & mask] = r_idx
            iterations[converged & mask] = i
            mask = mask & ~converged
        
        if not mask.any():
            break
    
    # Colorazione: sfumature diverse per ogni bacino
    img = np.zeros((height, width, 3), dtype=np.uint8)
    basin_colors = [
        [0, 0, 0],      # Non convergiuto
        [231, 76, 60],  # Radice 1: rosso
        [46, 204, 113], # Radice 2: verde
        [52, 152, 219], # Radice 3: blu
    ]
    
    for i in range(height):
        for j in range(width):
            basin = converged_to[i, j]
            it = iterations[i, j]
            
            if basin == 0:
                img[i, j] = [0, 0, 0]
            else:
                # Sfuma il colore in base all'iterazione
                base = basin_colors[basin]
                fade = max(0.2, 1.0 - it / max_iter)
                img[i, j] = [
                    int(base[0] * fade),
                    int(base[1] * fade),
                    int(base[2] * fade)
                ]
    
    return img, iterations


# =============================================================================
# GENERATORE PRINCIPALE
# =============================================================================

def generate_fractal(fractal_type, width=400, height=400,
                     center_x=0.0, center_y=0.0, zoom=1.0,
                     max_iter=100, palette='fire',
                     julia_c_real=-0.7, julia_c_imag=0.27015):
    """
    Genera un frattale del tipo specificato.
    
    Args:
        fractal_type: 'mandelbrot', 'julia', 'burning_ship', 'tricorn', 'newton'
        width, height: dimensioni in pixel
        center_x, center_y: centro della vista
        zoom: fattore di zoom (maggiore = più zoom)
        max_iter: massimo numero di iterazioni
        palette: nome della palette
        julia_c_real, julia_c_imag: parametro c per Julia
    
    Returns:
        (immagine_rgb, iterazioni)
    """
    # Calcola range in base a centro e zoom
    base_range = 4.0 / zoom  # range di default: da -2 a 2
    aspect = width / height
    
    if aspect >= 1:
        x_range = base_range * aspect
        y_range = base_range
    else:
        x_range = base_range
        y_range = base_range / aspect
    
    x_min = center_x - x_range / 2
    x_max = center_x + x_range / 2
    y_min = center_y - y_range / 2
    y_max = center_y + y_range / 2
    
    if fractal_type == 'mandelbrot':
        return generate_mandelbrot(width, height, x_min, x_max, y_min, y_max,
                                   max_iter, palette)
    elif fractal_type == 'julia':
        return generate_julia(width, height, x_min, x_max, y_min, y_max,
                              julia_c_real, julia_c_imag, max_iter, palette)
    elif fractal_type == 'burning_ship':
        return generate_burning_ship(width, height, x_min, x_max, y_min, y_max,
                                     max_iter, palette)
    elif fractal_type == 'tricorn':
        return generate_tricorn(width, height, x_min, x_max, y_min, y_max,
                                max_iter, palette)
    elif fractal_type == 'newton':
        return generate_newton(width, height, x_min, x_max, y_min, y_max,
                               max_iter, palette)
    else:
        raise ValueError(f"Tipo di frattale sconosciuto: {fractal_type}")


def fractal_to_base64(img_array):
    """Converte un array RGB in stringa base64 PNG."""
    import io
    from PIL import Image
    
    try:
        img = Image.fromarray(img_array, 'RGB')
        buf = io.BytesIO()
        img.save(buf, format='PNG')
        buf.seek(0)
        import base64
        return base64.b64encode(buf.read()).decode('utf-8')
    except ImportError:
        # Fallback senza PIL: converti in lista per JSON
        return None


# =============================================================================
# TEST
# =============================================================================

if __name__ == "__main__":
    # Test rapido Mandelbrot
    img, iters = generate_fractal('mandelbrot', 200, 200, max_iter=50)
    print(f"Mandelbrot 200x200 generato, shape: {img.shape}")
    print(f"Iterazioni max: {iters.max()}, min: {iters.min()}")
    
    # Test Julia
    img, iters = generate_fractal('julia', 200, 200, max_iter=50)
    print(f"Julia 200x200 generato, shape: {img.shape}")