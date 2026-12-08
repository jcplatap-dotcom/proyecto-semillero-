import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from numba import njit, prange, set_num_threads
import numpy as np

# Limitar núcleos de CPU 
set_num_threads(8) #si se quiere mas velocidad de calculo quitar esta linea (100% del procesador) o bajar si se requiere hacer otra cosa mientras tanto

# 1. System parameters & Method parameters
mu = 1.0
gamma = 1.0
E0 = 1.0

T = 2 * np.pi
Tmax = 400
transientSteps = 20
delta0 = 1e-8
dt_target = 0.01
steps_per_T = int(np.ceil(T / dt_target))
dt = T / steps_per_T
nPeriods = int(np.floor(Tmax / T))

# 2. Initial conditions: grid en el plano (lambda, v) y frontera admisible
C = 2.0 * (E0 + mu * gamma)
if C <= 0:
    raise ValueError("Se necesita E0 + mu*gamma > 0 para que exista región admisible.")

lam_max = np.sqrt(C)
lam_min = -lam_max
v_min = -np.sqrt(C)
v_max = np.sqrt(C / (1.0 + mu))

dlam = 0.008
dv = 0.008

lam0_values = np.arange(lam_min, lam_max + dlam / 2, dlam)
v0_values = np.arange(v_min, v_max + dv / 2, dv)
LAM0, V0 = np.meshgrid(lam0_values, v0_values, indexing="xy")
CI = np.column_stack((LAM0.ravel(), V0.ravel()))

# 3. Equation of Motion and Variational Equations
@njit
def derivatives(y, mu, gamma):
    theta, psi, lam, v, dtheta, dpsi, dlam, dv = y
    dy = np.empty(8, dtype=np.float64)

    Dd = 2.0 + mu - mu * np.cos(2.0 * theta)
    Dd_theta = 2.0 * mu * np.sin(2.0 * theta)

    A = (
        2.0 * lam * np.cos(theta)
        - 2.0 * mu * (psi**2) * np.sin(theta) * np.cos(theta)
        - 2.0 * (1.0 + mu) * gamma * np.sin(theta)
    )
    A_theta = (
        -2.0 * lam * np.sin(theta)
        - 2.0 * mu * (psi**2) * np.cos(2.0 * theta)
        - 2.0 * (1.0 + mu) * gamma * np.cos(theta)
    )

    B = (
        2.0 * mu * (psi**2) * np.sin(theta)
        + 2.0 * mu * gamma * np.sin(theta) * np.cos(theta)
        - 2.0 * lam
    )
    B_theta = 2.0 * mu * (psi**2) * np.cos(theta) + 2.0 * mu * gamma * np.cos(2.0 * theta)

    J21 = (A_theta * Dd - A * Dd_theta) / (Dd**2)
    J22 = -(4.0 * mu * psi * np.sin(theta) * np.cos(theta)) / Dd
    J23 = (2.0 * np.cos(theta)) / Dd

    J41 = (B_theta * Dd - B * Dd_theta) / (Dd**2)
    J42 = (4.0 * mu * psi * np.sin(theta)) / Dd
    J43 = -2.0 / Dd

    dy[0] = psi
    dy[1] = A / Dd
    dy[2] = v
    dy[3] = B / Dd
    dy[4] = dpsi
    dy[5] = J21 * dtheta + J22 * dpsi + J23 * dlam
    dy[6] = dv
    dy[7] = J41 * dtheta + J42 * dpsi + J43 * dlam
    return dy

# 4. INTEGRADOR RUNGE-KUTTA DE CUARTO ORDEN
@njit
def rk4_step(y, h, mu, gamma):
    k1 = derivatives(y, mu, gamma)
    k2 = derivatives(y + 0.5 * h * k1, mu, gamma)
    k3 = derivatives(y + 0.5 * h * k2, mu, gamma)
    k4 = derivatives(y + h * k3, mu, gamma)
    return y + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

# 5. Maximum Lyapunov Exponent (Benettin) en la Región Admisible
@njit
def MLE(lam0, v0, mu, gamma, C, T, nPeriods, transientSteps, steps_per_T, delta0):
    if v0 >= 0.0:
        if lam0**2 + (1.0 + mu) * (v0**2) > C:
            return np.nan
    else:
        if lam0**2 + v0**2 > C:
            return np.nan

    radicando = (C - lam0**2 - v0**2) / mu
    if radicando <= 0.0:
        return np.nan

    theta0 = 0.0
    psi0 = -v0 + np.sqrt(radicando)

    h = T / steps_per_T
    pert0 = delta0 / 2.0
    y = np.array([theta0, psi0, lam0, v0, pert0, pert0, pert0, pert0])
    sumLog = 0.0

    for i in range(nPeriods):
        for j in range(steps_per_T):
            y = rk4_step(y, h, mu, gamma)

        dist = np.sqrt(y[4] ** 2 + y[5] ** 2 + y[6] ** 2 + y[7] ** 2)
        if not np.isfinite(dist) or dist <= 0:
            return np.nan
        if i >= transientSteps:
            sumLog += np.log(dist / delta0)
        factor = delta0 / dist
        y[4] *= factor
        y[5] *= factor
        y[6] *= factor
        y[7] *= factor
        y[0] = ((y[0] + np.pi) % (2 * np.pi)) - np.pi

    return sumLog / ((nPeriods - transientSteps) * T)

# 6. Calculation for all initial conditions
@njit(parallel=True)
def calculate_map(CI, mu, gamma, C, T, nPeriods, transientSteps, steps_per_T, delta0):
    n = CI.shape[0]
    results = np.empty(n, dtype=np.float64)
    for i in prange(n):
        results[i] = MLE(
            CI[i, 0], CI[i, 1], mu, gamma, C, T,
            nPeriods, transientSteps, steps_per_T, delta0
        )
    return results

mle_values = calculate_map(CI, mu, gamma, C, T, nPeriods, transientSteps, steps_per_T, delta0)

# 7. Organization of results
mle_map = mle_values.reshape(LAM0.shape)
valid = np.isfinite(mle_values)
mleDataClean = np.column_stack((CI[valid, 0], CI[valid, 1], mle_values[valid]))

lambda_min = -0.002
lambda_max = np.percentile(mle_values[valid], 99.0)

# 8. Lyapunov Map Graph
fig, ax = plt.subplots(figsize=(7, 7))
norm = Normalize(vmin=lambda_min, vmax=lambda_max, clip=True)
im = ax.pcolormesh(
    lam0_values, v0_values, mle_map,
    shading="gouraud", cmap="rainbow", norm=norm, rasterized=True
)

lam_border = np.linspace(lam_min, lam_max, 1000)
v_up = np.sqrt(np.maximum(0.0, (C - lam_border**2) / (1.0 + mu)))
v_low = -np.sqrt(np.maximum(0.0, C - lam_border**2))
ax.plot(lam_border, v_up, "k--", lw=1.0)
ax.plot(lam_border, v_low, "k--", lw=1.0)

ax.set_xlabel(r"$\lambda$", fontsize=20)
ax.set_ylabel(r"$v$", fontsize=20)
ax.tick_params(axis="both", labelsize=18, direction="in")
ax.set_xlim(lam_min, lam_max)
ax.set_ylim(v_min, v_max)

ax.text(0.02, 0.98, rf"$E = {E0:g}$", transform=ax.transAxes, fontsize=14, color="black", ha="left", va="top")
ax.text(0.99, 0.98, rf"$\mu = {mu:g},\ \gamma = {gamma:g}$", transform=ax.transAxes, fontsize=14, color="black", ha="right", va="top")

cbar = fig.colorbar(im, ax=ax, orientation="horizontal", location="top", fraction=0.045, pad=0.06, shrink=1, aspect=30)
cbar.ax.text(-0.03, 0.7, r"$\lambda_{\max}$", transform=cbar.ax.transAxes, fontsize=16, va="center", ha="right")
cbar.ax.xaxis.set_ticks_position("bottom")
cbar.ax.tick_params(axis="x", labelsize=14, direction="out")

# 9. Save figure
plt.savefig("M1L.pdf", format="pdf", bbox_inches="tight", dpi=800)
plt.show()
