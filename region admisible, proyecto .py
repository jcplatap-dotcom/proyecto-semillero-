import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

# -----------------------------------------------------
# Parámetros del sistema 
# -----------------------------------------------------
mu = 1
gamma = 1
E0 = 1

# -----------------------------------------------------
# Constante de la energía en la sección (theta = 0, cos(theta) = 1)
# De la energía se despeja theta_punto:
#   theta_punto = -xdot + sqrt( (2(E0 + mu*gamma) - x^2 - xdot^2)/mu )
# Para que la raíz sea real:   x^2 + xdot^2 <= 2(E0 + mu*gamma) = C
# Para que theta_punto > 0 (sentido del cruce) se separan dos casos:
#   xdot >= 0 : x^2 + (1+mu) xdot^2 <= C   -> semielipse superior
#   xdot <  0 : x^2 + xdot^2        <= C   -> semicircunferencia inferior
# -----------------------------------------------------
C = 2*(E0 + mu*gamma)
if C <= 0:
    raise ValueError("Se necesita E0 + mu*gamma > 0 para que exista región admisible.")
xmax = np.sqrt(C)                      # radio de la circunferencia / semieje en x de la elipse

# -----------------------------------------------------
# Fronteras de la región admisible en el plano (x, xdot)
# -----------------------------------------------------
x = np.linspace(-xmax, xmax, 1000)
dx_up = np.sqrt(np.maximum(0, (C - x**2)/(1 + mu)))   # mitad superior (elipse, xdot >= 0)
dx_low = -np.sqrt(np.maximum(0, C - x**2))            # mitad inferior (círculo, xdot < 0)

# -----------------------------------------------------
# Gráfico
# -----------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 6))
# Relleno de la región admisible
ax.fill_between(x, dx_low, dx_up, color='mediumpurple', alpha=0.5)

# Frontera superior: línea discontinua
ax.plot(x, dx_up, color='indigo', linestyle='--', lw=1.8)

# Frontera inferior: línea continua
ax.plot(x, dx_low, color='indigo', linestyle='-', lw=1.8)

ax.set_xlim(-xmax, xmax)
ax.set_ylim(np.min(dx_low), np.max(dx_up))
ax.xaxis.set_major_locator(MultipleLocator(1))
ax.yaxis.set_major_locator(MultipleLocator(0.5))
ax.set_xlabel(r"$x$", fontsize=20)
ax.set_ylabel(r"$\dot{x}$", fontsize=20)
ax.tick_params(axis="both", labelsize=18, direction="in")
# Energía: izquierda
ax.text(0.02, 0.98,
        rf'$E = {E0:g}$',
        transform=ax.transAxes,
        fontsize=14, color='black',
        ha='left', va='top')

# Parámetros: derecha
ax.text(0.99, 0.98,
        rf'$\mu = {mu:g},\ \gamma = {gamma:g}$',
        transform=ax.transAxes,
         fontsize=14, color='black',
        ha='right', va='top')
ax.set_aspect('equal', adjustable='box')
plt.tight_layout()
plt.savefig('region_admisible_x_xdot.pdf', format='pdf', bbox_inches='tight')
plt.show()