import numpy as np
import matplotlib.pyplot as plt

# -----------------------------------------------------
# Parámetros del sistema (CÁMBIALOS por los tuyos)
# mu    = m/M
# gamma = w^2/w0^2
# E0    = energía fija (normalizada)
# -----------------------------------------------------
mu = 1
gamma = 1.0
E0 = 3.0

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
ax.fill_between(x, dx_low, dx_up, color='lightblue', alpha=0.5)   # región admisible
ax.plot(x, dx_up, 'k--', lw=0.8)                                  # borde: semielipse superior
ax.plot(x, dx_low, 'k--', lw=0.8)                                 # borde: semicircunferencia inferior

ax.set_xlim(-xmax, xmax)
ax.set_xlabel(r"$x$", fontsize=12)
ax.set_ylabel(r"$\dot{x}$", fontsize=12)
ax.tick_params(axis="both", labelsize=10)
ax.text(0.97, 0.97, rf'$\mu = {mu}$', transform=ax.transAxes,
        ha='right', va='top', fontsize=10)
ax.set_box_aspect(1)
plt.tight_layout()
plt.savefig('region_admisible_x_xdot.pdf', format='pdf', bbox_inches='tight')
plt.show()