"""
Simple pendulum simulation
--------------------------
Equations of motion (from the PDF, with the sign in the tension formula corrected):
    theta'' = -(g/l) sin(theta)
    T       = m (g cos(theta) + l theta'^2)
Numerical solution: scipy solve_ivp (DOP853), followed by an interactive animation.
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import ellipk
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# ---------------- Physical parameters (easy to change) ----------------
M = 1.0                     # mass [kg]
L = 1.0                     # string length [m]
G = 9.81                    # gravitational acceleration [m/s^2]
THETA0 = np.deg2rad(30.0)   # initial angle [rad]
OMEGA0 = 0.0                # initial angular velocity [rad/s]

# ---------------- Simulation parameters ----------------
T_MAX = 6.0                 # simulation duration [s] (about 3 periods)
FPS = 50                    # frames per second of simulated time


# ======================= Physical model =======================
def theta_ddot(theta):
    """Angular acceleration: theta'' = -(g/l) sin(theta)"""
    return -(G / L) * np.sin(theta)


def tension(theta, omega):
    """String tension: T = m (g cos(theta) + l theta'^2)  [N]"""
    return M * (G * np.cos(theta) + L * omega**2)


def energy(theta, omega):
    """Total energy (zero potential at the pivot height): E = 1/2 m l^2 theta'^2 - m g l cos(theta)"""
    return 0.5 * M * L**2 * omega**2 - M * G * L * np.cos(theta)


# ======================= Numerical algorithm =======================
def rhs(t, y):
    """First-order system: y = [theta, theta']"""
    return [y[1], theta_ddot(y[0])]


def solve(t_max=T_MAX, rtol=1e-10, atol=1e-12, method="DOP853"):
    return solve_ivp(rhs, (0.0, t_max), [THETA0, OMEGA0], method=method,
                     rtol=rtol, atol=atol, dense_output=True)


def measured_period(rtol=1e-10, atol=1e-12):
    """Numerical period: time between two successive theta=0 crossings in the same direction."""
    def crossing(t, y):
        return y[0]
    sol = solve_ivp(rhs, (0.0, 5.0), [THETA0, OMEGA0], method="DOP853",
                    rtol=rtol, atol=atol, events=crossing)
    t_cross = sol.t_events[0]          # crossings: 1/4, 3/4, 1 1/4 periods, ...
    return t_cross[2] - t_cross[0]     # third crossing = one full period (same direction)


def exact_period():
    """Exact period: 4 sqrt(l/g) K(k), k = sin(theta0/2). In scipy the parameter is m = k^2."""
    return 4.0 * np.sqrt(L / G) * ellipk(np.sin(THETA0 / 2.0) ** 2)


def small_angle_period():
    return 2.0 * np.pi * np.sqrt(L / G)


# ======================= Verification =======================
def run_checks():
    print("=" * 60)
    print("Verification checks")
    print("=" * 60)

    # 1. Energy conservation
    sol = solve()
    t = np.linspace(0, T_MAX, 20001)
    th, om = sol.sol(t)
    E = energy(th, om)
    drift = np.max(np.abs(E - E[0])) / np.abs(E[0])
    print(f"[Energy] maximum relative drift: {drift:.2e}")

    # 2. Period
    Tn, Te, Ts = measured_period(), exact_period(), small_angle_period()
    print(f"[Period] numerical = {Tn:.10f} s | elliptic = {Te:.10f} s | "
          f"small-angle = {Ts:.6f} s")
    print(f"         relative error numerical/elliptic: {abs(Tn-Te)/Te:.2e}")
    print(f"         nonlinear correction vs small-angle: {100*(Te-Ts)/Ts:.2f}%")

    # 3. Tension at special points
    T_edge = M * G * np.cos(THETA0)
    T_bot = M * G * (3 - 2 * np.cos(THETA0))
    i_bot = np.argmin(np.abs(th))
    print(f"[Tension] at turning point: closed form = {T_edge:.6f} N | "
          f"numerical (t=0) = {tension(th[0], om[0]):.6f} N")
    print(f"          at bottom: closed form = {T_bot:.6f} N | "
          f"numerical = {tension(th[i_bot], om[i_bot]):.6f} N (theta={th[i_bot]:.1e})")
    print(f"          weight mg = {M*G:.4f} N  (at the bottom T > mg, as required)")
    # T as a function of theta only, via energy conservation: T = mg(3cos(theta) - 2cos(theta0))
    T_energy = M * G * (3 * np.cos(th) - 2 * np.cos(THETA0))
    print(f"          max|T(numerical) - mg(3cos(theta)-2cos(theta0))| = "
          f"{np.max(np.abs(tension(th, om) - T_energy)):.2e} N")

    # 4. Convergence vs tolerance (against a tight reference solution)
    ref = solve(rtol=1e-13, atol=1e-14)
    th_ref = ref.sol(t)[0]
    print("[Convergence] max theta error vs reference solution (rtol=1e-13):")
    for rtol in (1e-4, 1e-6, 1e-8, 1e-10):
        s = solve(rtol=rtol, atol=rtol * 1e-2)
        print(f"          rtol={rtol:.0e}: {np.max(np.abs(s.sol(t)[0]-th_ref)):.2e} rad")

    # 4b. Method comparison
    print("[Method comparison] max theta error (rtol=1e-8):")
    for m in ("RK45", "DOP853", "Radau"):
        s = solve(rtol=1e-8, atol=1e-10, method=m)
        print(f"          {m:7s}: {np.max(np.abs(s.sol(t)[0]-th_ref)):.2e} rad")

    # 5. Difference from the small-angle approximation
    th_lin = THETA0 * np.cos(np.sqrt(G / L) * t)
    print(f"[Small angle] max|theta_numerical - theta_linear| over {T_MAX:.0f} s: "
          f"{np.max(np.abs(th - th_lin)):.3f} rad")
    print("=" * 60)


# ======================= Animation =======================
def animate_pendulum():
    sol = solve()
    t = np.arange(0.0, T_MAX, 1.0 / FPS)
    theta, omega = sol.sol(t)
    alpha = theta_ddot(theta)          # algebraic, no numerical differentiation
    Tens = tension(theta, omega)

    # Convention: theta measured from the downward vertical; pivot at the origin
    x = L * np.sin(theta)
    y = -L * np.cos(theta)

    fig = plt.figure(figsize=(14, 8))
    gs = fig.add_gridspec(4, 2, width_ratios=[1.2, 1], hspace=0.55, wspace=0.2)
    ax_th = fig.add_subplot(gs[0, 0])
    ax_w = fig.add_subplot(gs[1, 0], sharex=ax_th)
    ax_al = fig.add_subplot(gs[2, 0], sharex=ax_th)
    ax_T = fig.add_subplot(gs[3, 0])
    ax_p = fig.add_subplot(gs[:, 1])

    def setup(ax, data, ylabel, xlabel="t [s]", color="C0"):
        pad = 0.1 * (data.max() - data.min())
        ax.set_ylim(data.min() - pad, data.max() + pad)
        ax.set_ylabel(ylabel)
        ax.set_xlabel(xlabel)
        ax.grid(alpha=0.3)
        line, = ax.plot([], [], color=color, lw=1.8)
        dot, = ax.plot([], [], "o", color=color)
        return line, dot

    for ax in (ax_w, ax_th, ax_al):
        ax.set_xlim(0, T_MAX)
    ln_w, dt_w = setup(ax_w, omega, r"$\dot\theta$ [rad/s]", "t [s]", "C0")
    ln_th, dt_th = setup(ax_th, theta, r"$\theta$ [rad]", "t [s]", "C1")
    ln_al, dt_al = setup(ax_al, alpha, r"$\ddot\theta$ [rad/s²]", "t [s]", "C2")
    ax_T.set_xlim(-1.15 * THETA0, 1.15 * THETA0)
    ln_T, dt_T = setup(ax_T, Tens, "T [N]", r"$\theta$ [rad]", "C3")
    ax_T.set_xlim(-1.15 * THETA0, 1.15 * THETA0)
    ax_th.set_title("Real-time graphs")

    # The pendulum
    ax_p.set_aspect("equal")
    ax_p.set_xlim(-1.3 * L, 1.3 * L)
    ax_p.set_ylim(-1.3 * L, 0.2 * L)
    ax_p.grid(alpha=0.3)
    ax_p.set_xlabel("x [m]")
    ax_p.set_ylabel("y [m]")
    ax_p.plot(0, 0, "ks", ms=8)
    arc = np.linspace(-THETA0, THETA0, 200)
    ax_p.plot(L * np.sin(arc), -L * np.cos(arc), "--", color="gray", lw=0.8)
    rod, = ax_p.plot([], [], "k-", lw=2)
    bob, = ax_p.plot([], [], "o", color="C3", ms=22)
    txt = ax_p.text(0.03, 0.95, "", transform=ax_p.transAxes, va="top")

    artists = [ln_w, dt_w, ln_th, dt_th, ln_al, dt_al, ln_T, dt_T, rod, bob, txt]

    def update(i):
        ln_w.set_data(t[:i + 1], omega[:i + 1]);    dt_w.set_data([t[i]], [omega[i]])
        ln_th.set_data(t[:i + 1], theta[:i + 1]);   dt_th.set_data([t[i]], [theta[i]])
        ln_al.set_data(t[:i + 1], alpha[:i + 1]);   dt_al.set_data([t[i]], [alpha[i]])
        ln_T.set_data(theta[:i + 1], Tens[:i + 1]); dt_T.set_data([theta[i]], [Tens[i]])
        rod.set_data([0, x[i]], [0, y[i]])
        bob.set_data([x[i]], [y[i]])
        txt.set_text(f"t = {t[i]:.2f} s\ntheta = {np.rad2deg(theta[i]):.1f} deg\nT = {Tens[i]:.2f} N")
        return artists

    anim = FuncAnimation(fig, update, frames=len(t), interval=1000 / FPS,
                         blit=True, repeat=False)
    plt.show()
    return anim  # keep a reference so the animation is not garbage-collected


if __name__ == "__main__":
    run_checks()
    anim = animate_pendulum()
