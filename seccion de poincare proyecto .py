import numpy as np
from numpy import cos, sin, pi
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

mu = 1 # relacion entre masas: mu = m/M, m = masa del pendulo, M = masa del bloque
# 10 = m>>M , 0.1 = M>>m 
gamma = 1 # relacion entre frecuencias: gamma = w^2/w_0^2, w^2 = frecuencia del pendulo, w_0^2 = frecuencia del resorte 
# 10 = pendulo > resorte, 0.1 = resorte > pendulo
E0 = 1


# En la sección (theta = 0) la energía da:
#   x^2 + xdot^2 + mu*(xdot + thetadot)^2 = 2(E0 + mu*gamma) = C
C = 2*(E0 + mu*gamma)
if C <= 0:
    raise ValueError("Se necesita E0 + mu*gamma > 0 para que exista región admisible.")
xmax = np.sqrt(C)                  # límite en x (radio de la circunferencia / semieje de la elipse)
dxmax_up = np.sqrt(C/(1 + mu))     # máximo de xdot (semielipse superior)
dxmax_low = np.sqrt(C)             # mínimo de xdot en valor absoluto (semicircunferencia inferior)

# -----------------------------------------------------
# Method parameters
# -----------------------------------------------------
Tmax = 1500
DT = 0.01
Trans = 10
omega_min = 1e-6                   # para exigir thetadot > 0 en el cruce
Nsteps = int(np.ceil(Tmax/DT))
dt = Tmax/Nsteps

# -----------------------------------------------------
# Initial conditions: grid en el plano (x, xdot), con theta = 0
# -----------------------------------------------------
x0 = np.linspace(-xmax, xmax, 20)
dx0 = np.linspace(-dxmax_low, dxmax_up, 20)
X0, DX0 = np.meshgrid(x0, dx0)

# -----------------------------------------------------
# Admissible initial conditions
# thetadot se despeja de la energía tomando la raíz positiva:
#   thetadot = -xdot + sqrt( (C - x^2 - xdot^2)/mu )
# Se exige raíz real (rad >= 0) y thetadot > 0 (casos xdot>=0 y xdot<0 de tus apuntes)
# -----------------------------------------------------
x01 = X0.ravel()
dx01 = DX0.ravel()
rad = (C - x01**2 - dx01**2)/mu
rad_pos = np.maximum(rad, 0)
w0_all = -dx01 + np.sqrt(rad_pos)
valid = (rad >= 0) & (w0_all > omega_min)
x01 = x01[valid]
dx01 = dx01[valid]
w0_flat = w0_all[valid]
n = len(x01)
if n == 0:
    raise ValueError("No admissible initial conditions.")
# Estado: [x, theta, xdot, thetadot] para las n trayectorias
y = np.concatenate([x01, np.zeros(n), dx01, w0_flat])

# -----------------------------------------------------
# Aceleraciones (tus ecuaciones de movimiento)
# Denominador común: 2 + mu - mu*cos(2*theta)
# -----------------------------------------------------
def accel(x, th, w):
    D = 2 + mu - mu*cos(2*th)
    ddx = (2*mu*sin(th)*gamma*cos(th) + 2*mu*sin(th)*w**2 - 2*x)/D
    ddth = (-2*mu*sin(th)*cos(th)*w**2 + 2*x*cos(th)
            - 2*gamma*sin(th)*(1 + mu))/D
    return ddx, ddth

# -----------------------------------------------------
# Dynamics
# -----------------------------------------------------
def dyn(t, y):
    x = y[:n]
    th = y[n:2*n]
    dx = y[2*n:3*n]
    w = y[3*n:]
    d_x = dx
    d_th = w
    d_dx, d_w = accel(x, th, w)
    return np.concatenate([d_x, d_th, d_dx, d_w])


# -----------------------------------------------------
# Fourth-order Runge-Kutta method
# -----------------------------------------------------
def rk4(f, t, y, h):
    k1 = h*f(t, y)
    k2 = h*f(t + h/2, y + k1/2)
    k3 = h*f(t + h/2, y + k2/2)
    k4 = h*f(t + h, y + k3)
    return y + (k1 + 2*k2 + 2*k3 + k4)/6

# -----------------------------------------------------
# Mechanical energy (debe conservarse y valer E0)
# -----------------------------------------------------
def energy(x, th, dx, w):
    return (0.5*(1 + mu)*dx**2 + mu*w*dx*cos(th) + 0.5*mu*w**2
            + 0.5*x**2 - mu*gamma*cos(th))

# -----------------------------------------------------
# Poincare storage
# -----------------------------------------------------
x_points = [[] for _ in range(n)]
dx_points = [[] for _ in range(n)]
crossing_count = np.zeros(n, dtype=int)
active = np.ones(n, dtype=bool)
max_energy_error = np.zeros(n)


# -----------------------------------------------------
# Henon's correction at section crossings
# Se usa theta como variable independiente: d(estado)/dtheta = (d estado/dt)/thetadot
# estado z = (x, xdot, thetadot)
# -----------------------------------------------------
def henon_crossing(x, th, dx, w, target):
    def g(theta, z):
        xx, vv, ww = z
        if ww <= omega_min:
            raise ArithmeticError("Invalid crossing")
        ddx, ddth = accel(xx, theta, ww)
        return np.array([vv/ww, ddx/ww, ddth/ww])
    h = target - th
    z = np.array([x, dx, w], dtype=float)
    substeps = max(1, int(np.ceil(abs(h)/0.002)))
    hs = h/substeps
    for j in range(substeps):
        theta = th + j*hs
        z = rk4(g, theta, z, hs)
    if (z[2] <= omega_min or
        not np.all(np.isfinite(z))):
        raise ArithmeticError("Invalid intersection")
    return z[0], z[1]


# ---------------------------------------------------------
# Integrator
# ---------------------------------------------------------
for step in range(Nsteps):
    current_time = step*dt
    yold = y.copy()
    ynew = rk4(dyn, current_time, yold, dt)
    xold, thold = yold[:n], yold[n:2*n]
    dxold, wold = yold[2*n:3*n], yold[3*n:]
    xnew, thnew = ynew[:n], ynew[n:2*n]
    dxnew, wnew = ynew[2*n:3*n], ynew[3*n:]
    good = (np.isfinite(xnew) & np.isfinite(thnew) & np.isfinite(dxnew)
            & np.isfinite(wnew))
    active &= good
    target = 2*pi*np.ceil(thold/(2*pi)) # Detect upward crossings of theta = 2*pi*k
    crossed = (active & (thold < target - 1e-12) & (thnew >= target)
               & (wnew > omega_min) & (wold > omega_min))
    for i in np.flatnonzero(crossed):
        try:
            xx, vv = henon_crossing(xold[i], thold[i], dxold[i], wold[i], target[i])
        except (ArithmeticError, FloatingPointError, OverflowError):
            continue
        crossing_count[i] += 1
        if crossing_count[i] > Trans:
            x_points[i].append(xx)
            dx_points[i].append(vv)
    for part in range(4): # Keep stopped trajectories inactive
        sl = slice(part*n, (part+1)*n)
        ynew[sl][~active], y = yold[sl][~active], ynew
    if step % 100 == 0: # Monitor energy conservation
        err = abs(energy(xnew, thnew, dxnew, wnew) - E0)
        max_energy_error[active] = np.maximum(
            max_energy_error[active],
            err[active])
    if not np.any(active):
        break


# ---------------------------------------------------------
# Colors according to initial condition & Poincare map
# ---------------------------------------------------------
colors = ['red', 'orange', 'yellow', 'green', 'blue', 'purple']
orbit_colors = [colors[i % len(colors)] for i in range(n)]
fig, ax = plt.subplots(figsize=(8, 6))
for i in range(n):
    if x_points[i]:
        ax.scatter(x_points[i], dx_points[i],
                   s=1, color=orbit_colors[i], linewidths=0, rasterized=True)

# ---------------------------------------------------------
# Boundary of the admissible region
# xdot >= 0 : x^2 + (1+mu) xdot^2 = C  (semielipse superior)
# xdot <  0 : x^2 + xdot^2        = C  (semicircunferencia inferior)
# ---------------------------------------------------------
xb = np.linspace(-xmax, xmax, 1000)
dx_up = np.sqrt(np.maximum(0, (C - xb**2)/(1 + mu)))
dx_low = -np.sqrt(np.maximum(0, C - xb**2))
ax.plot(xb, dx_up, 'k--', lw=0.2)
ax.plot(xb, dx_low, 'k--', lw=0.2)

ax.set_xlim(-xmax, xmax)
ax.set_ylim(-dxmax_low, dxmax_up)
ax.xaxis.set_major_locator(MultipleLocator(1))
ax.yaxis.set_major_locator(MultipleLocator(0.5))
ax.set_xlabel(r"$x$", fontsize=20)
ax.set_ylabel(r"$\dot{x}$", fontsize=20)
ax.tick_params(axis="both", labelsize=18, direction="in")
# Energía: esquina superior izquierda
ax.text(0.02, 0.98,
        rf'$E = {E0:g}$',
        transform=ax.transAxes,
        fontsize=14, color='black',
        ha='left', va='top')

# Parámetros: esquina superior derecha
ax.text(0.99, 0.98,
        rf'$\mu = {mu:g},\ \gamma = {gamma:g}$',
        transform=ax.transAxes,
        fontsize=14, color='black',
        ha='right', va='top')
ax.set_aspect('equal', adjustable='box')
plt.tight_layout()
plt.savefig('energia 1, mu=gamma=1 .pdf', format='pdf', bbox_inches='tight', dpi=800)
plt.show()
