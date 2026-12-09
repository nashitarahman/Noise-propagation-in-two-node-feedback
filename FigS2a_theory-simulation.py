"""Mutual activation (++): loop gain H and total noise CV^2 for X and Y.

Open this file in Spyder and use Run file (F5). It computes the analytical
linear noise approximation (LNA), simulates fresh Gillespie trajectories,
plots both, and writes two tab-separated tables in origin_data beside this file.
Each table has three columns: H, CV2_X, CV2_Y. Noise = variance / mean**2.

Dependencies: NumPy and Matplotlib. Numba, when installed in the same Python
environment as Spyder's console, accelerates the identical Gillespie loop.
Both species use the endpoints of all 50,000 trajectories at each simulated H.
Extinct trajectories contribute (0, 0) at the observation time.
The main axis displays H directly. The inset resolves small distances 1-H.
"""

from concurrent.futures import ThreadPoolExecutor
import math
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

try:
    from numba import njit
except ImportError:
    njit = None


# Fixed manuscript parameters. Only theta = beta_X * beta_Y is swept.
ALPHA_X, ALPHA_Y = 25.0, 15.0
A_TAU = 4.0                         # beta_X / beta_Y
DELTA = ALPHA_X / (A_TAU * ALPHA_Y)
K_XY = 50.0 * np.sqrt(DELTA)        # X regulates Y
K_YX = 50.0 / np.sqrt(DELTA)        # Y regulates X
THETA_REF = ALPHA_X * ALPHA_Y / (K_XY * K_YX)
SEED = 20261202
N_TRAJECTORIES = 50_000            # independent launches at each simulated H
BLOCK_SIZE = 256                   # independent random stream per block

# Each row gives (theta, observation time in minutes).
SCHEDULE = [
    (0.033, 123.05307777278823),
    (0.045000000000000005, 122.69779759766345),
    (0.06000000000000002, 136.48926647517044),
    (0.07500000000000002, 182.3481413637139),
    (0.09000000000000002, 204.129820496442),
    (0.10500000000000002, 183.17962943613114),
    (0.12, 156.49984561943506),
    (0.132, 138.53175451887236),
    (0.13950000000000007, 128.97108701217687),
    (0.14550000000000002, 122.13355114387228),
    (0.14850000000000002, 118.95785395375265),
    (0.14985, 117.57809811466349),
]


def steady_state(theta):
    """Return beta_X, beta_Y and the two deterministic fixed-point means."""
    theta = np.asarray(theta, dtype=float)
    if np.any(~np.isfinite(theta)) or np.any(theta <= 0):
        raise ValueError("theta must be finite and positive.")
    if np.any(theta >= THETA_REF):
        raise ValueError("The positive activation branch requires theta < THETA_REF.")
    beta_y = np.sqrt(theta / A_TAU)
    beta_x = A_TAU * beta_y
    scale = np.sqrt(THETA_REF / theta)
    u = scale - 1.0                  # x*/K_XY = y*/K_YX
    return beta_x, beta_y, K_XY * u, K_YX * u


def lna_noise(theta):
    """Return loop gain, Var(X)/x*² and Var(Y)/y*² from the LNA covariance."""
    beta_x, beta_y, mean_x, mean_y = steady_state(theta)
    slope_xy = ALPHA_X * K_YX / (K_YX + mean_y)**2  # d(birth of X)/dY
    slope_yx = ALPHA_Y * K_XY / (K_XY + mean_x)**2  # d(birth of Y)/dX
    gain = slope_xy * slope_yx / np.asarray(theta)
    if np.any((gain <= 0.0) | (gain >= 1.0)):
        raise ValueError("The stationary LNA needs a stable branch with 0 < H < 1.")
    cov_xy = (slope_xy * mean_y + slope_yx * mean_x) / (
        (beta_x + beta_y) * (1.0 - gain)
    )
    var_x = mean_x + slope_xy * cov_xy / beta_x
    var_y = mean_y + slope_yx * cov_xy / beta_y
    return gain, var_x / mean_x**2, var_y / mean_y**2


def theory_table():
    """701 analytical points, spaced more closely near H = 1."""
    theta_gap = np.geomspace(THETA_REF * (1.0 - 0.22), THETA_REF * 1e-4, 701)
    theta = THETA_REF - theta_gap
    return np.column_stack(lna_noise(theta))


# Gillespie draws use the xoshiro256++ generator seeded with SplitMix64.
MASK = (1 << 64) - 1
UINT = np.uint64 if njit is not None else int
WORD_MASK = UINT(MASK)
S12, S17, S19, S23, S41, S45 = map(UINT, (12, 17, 19, 23, 41, 45))


def initial_rng_state(seed):
    seed = int(seed)
    words = []
    for _ in range(4):
        seed = (seed + 0x9E3779B97F4A7C15) & MASK
        word = ((seed ^ (seed >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        word = ((word ^ (word >> 27)) * 0x94D049BB133111EB) & MASK
        words.append(UINT(word ^ (word >> 31)))
    return tuple(words)


def uniform(s0, s1, s2, s3):
    """One uniform draw strictly between 0 and 1, plus the updated state."""
    v = (s0 + s3) & WORD_MASK
    bits = (((v << S23) | (v >> S41)) + s0) & WORD_MASK
    temp = (s1 << S17) & WORD_MASK
    s2 = s2 ^ s0
    s3 = s3 ^ s1
    s1 = s1 ^ s2
    s0 = s0 ^ s3
    s2 = s2 ^ temp
    s3 = ((s3 << S45) | (s3 >> S19)) & WORD_MASK
    return ((bits >> S12) + 0.5) * (2.0**-52), s0, s1, s2, s3


def gillespie_paths(x0, y0, beta_x, beta_y, t_obs,
                    birth_x_table, birth_y_table, alpha_x, alpha_y, k_yx, k_xy, rng_state):
    """Simulate the four birth/death reactions and record (X,Y) at t_obs."""
    s0, s1, s2, s3 = rng_state
    endpoints = np.empty((len(x0), 2), dtype=np.int64)
    for i in range(len(x0)):
        x, y = int(x0[i]), int(y0[i])
        time = 0.0
        while True:
            # A lookup saves divisions. Counts beyond the table use the same Hill rate.
            birth_x = birth_x_table[y] if y < len(birth_x_table) else alpha_x * y / (k_yx + y)
            birth_y = birth_y_table[x] if x < len(birth_y_table) else alpha_y * x / (k_xy + x)
            through_x_death = birth_x + beta_x * x
            through_y_birth = through_x_death + birth_y
            total = through_y_birth + beta_y * y
            if total == 0.0:  # Joint extinction is absorbing in mutual activation.
                break
            u, s0, s1, s2, s3 = uniform(s0, s1, s2, s3)
            next_time = time - math.log(u) / total
            if next_time > t_obs:
                break
            u, s0, s1, s2, s3 = uniform(s0, s1, s2, s3)
            event = u * total
            if event < birth_x:
                x += 1
            elif event < through_x_death:
                x -= 1
            elif event < through_y_birth:
                y += 1
            else:
                y -= 1
            time = next_time
        endpoints[i, 0], endpoints[i, 1] = x, y
    return endpoints


# Compilation, when available, speeds up the same two Python functions.
if njit is not None:
    uniform = njit(inline="always")(uniform)
    gillespie_paths = njit(nogil=True)(gillespie_paths)


def one_ensemble(index, setting, pool):
    """Return one observation-time (X, Y) pair per launched trajectory."""
    theta, t_obs = setting
    if not (0.0 <= t_obs < np.inf):
        raise ValueError("The observation time must be finite and nonnegative.")
    beta_x, beta_y, mean_x, mean_y = map(float, steady_state(theta))
    # Rate tables are caches. Their lengths do not bound simulated copy numbers.
    ys = np.arange(int(mean_y + 16 * np.sqrt(mean_y) + 128), dtype=float)
    xs = np.arange(int(mean_x + 16 * np.sqrt(mean_x) + 128), dtype=float)
    birth_x_table = ALPHA_X * ys / (K_YX + ys)
    birth_y_table = ALPHA_Y * xs / (K_XY + xs)

    def run_block(block):
        n = min(BLOCK_SIZE, N_TRAJECTORIES - block * BLOCK_SIZE)
        start_seed, event_seed = np.random.SeedSequence([SEED, 0, index, block]).spawn(2)
        rng = np.random.default_rng(start_seed)
        # Independent stochastic rounding preserves both fixed-point means.
        x_floor, y_floor = math.floor(mean_x), math.floor(mean_y)
        x = x_floor + (rng.random(n) < mean_x - x_floor)
        y = y_floor + (rng.random(n) < mean_y - y_floor)
        state = initial_rng_state(event_seed.generate_state(1, dtype=np.uint64)[0])
        return gillespie_paths(x, y, beta_x, beta_y, t_obs, birth_x_table,
                               birth_y_table, ALPHA_X, ALPHA_Y, K_YX, K_XY, state)

    blocks = range((N_TRAJECTORIES + BLOCK_SIZE - 1) // BLOCK_SIZE)
    endpoints = np.concatenate(list(pool.map(run_block, blocks)), axis=0)
    if endpoints.shape != (N_TRAJECTORIES, 2):
        raise RuntimeError("Expected one (X, Y) pair per launched trajectory.")
    return endpoints


def noise_and_se(values):
    """CV² and its delete-one-trajectory jackknife SE for one species."""
    values = np.asarray(values, dtype=float)
    n = values.size
    if n < 3:
        raise ValueError("The jackknife requires at least three trajectories.")
    total = values.sum()
    if total == 0:
        return np.nan, np.nan  # CV² is undefined when every count is zero.
    mean = total / n
    variance = values.var(ddof=1)
    noise = variance / mean**2

    # Each deletion removes exactly one launched trajectory, including zeros.
    remaining_total = total - values
    if np.any(remaining_total == 0):
        return noise, np.nan  # The sole positive count has no leave-one-out CV².
    remaining_mean = remaining_total / (n - 1)
    remaining_ss = (n - 1) * variance - n / (n - 1) * (values - mean)**2
    leave_one = np.maximum(remaining_ss, 0.0) / ((n - 2) * remaining_mean**2)
    centered = leave_one - leave_one.mean()
    se = np.sqrt((n - 1) / n * np.sum(centered**2))
    return noise, se


def simulation_table():
    rows, errors = [], []
    workers = min(8, os.cpu_count() or 1) if njit is not None else 1
    if njit is None:
        print("Running the Python event loop. Numba can accelerate the full ensemble.", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, setting in enumerate(SCHEDULE):
            theta, _ = setting
            gain = float(lna_noise(theta)[0])
            print(f"H = {gain:.5g}   {N_TRAJECTORIES:,} trajectories", flush=True)
            xy = one_ensemble(index, setting, pool)
            cv_x, se_x = noise_and_se(xy[:, 0])
            cv_y, se_y = noise_and_se(xy[:, 1])
            n_active = np.count_nonzero(np.any(xy != 0, axis=1))
            print(f"  {n_active:,} of {len(xy):,} outside (0, 0) at observation", flush=True)
            rows.append((gain, cv_x, cv_y))
            errors.append((se_x, se_y))
    return np.asarray(rows), np.asarray(errors)


def draw_panel(ax, theory, simulation, errors):
    """Display feedback gain H directly, with a log-log view of the gap 1-H."""
    gap_ax = ax.inset_axes([0.105, 0.555, 0.535, 0.40])
    curves = (("X", "#a53036", "o", "-"), ("Y", "#1b6592", "s", "--"))

    # The inset uses the same observations and errors as the main panel.
    views = (
        (ax, theory[:, 0], simulation[:, 0], 5.0, 1.7),
        (gap_ax, 1.0 - theory[:, 0], 1.0 - simulation[:, 0], 3.1, 1.2),
    )
    for axis, theory_x, simulation_x, marker_size, width in views:
        for j, (node, color, marker, style) in enumerate(curves, start=1):
            axis.plot(theory_x, theory[:, j], color=color, ls=style, lw=width,
                      label=f"Stationary LNA {node}", zorder=2)
            axis.errorbar(simulation_x, simulation[:, j], yerr=errors[:, j-1],
                          fmt=marker, ms=marker_size, mfc="white", mec=color, mew=1,
                          ecolor=color, capsize=1.7, elinewidth=0.9,
                          label=f"Gillespie {node}", zorder=4 if j == 1 else 3)

    ax.set(xlim=(0.1, 1.018), yscale="log", ylim=(0.008, 1e7),
           xlabel=r"Feedback gain $H$", ylabel=r"Total noise $\eta_N^2$")
    ax.set_xticks([0.2, 0.4, 0.6, 0.8, 0.9, 1.0])
    ax.set_yticks([0.01, 1, 100, 1e4, 1e6])
    ax.axvline(1.0, color="#78848b", ls=(0, (3, 3)), lw=1.0, zorder=1)
    ax.grid(axis="y", color="#dce2e6", lw=0.65)
    ax.set_axisbelow(True)

    # A decreasing gap puts the approach to H=1 on the right in both views.
    gap_ax.set(xscale="log", yscale="log", xlim=(1.35e-1, 8e-5), ylim=(1.3, 7e6))
    gap_ax.set_xticks([1e-1, 1e-2, 1e-3, 1e-4])
    gap_ax.set_yticks([10, 1e3, 1e5])
    gap_ax.tick_params(which="major", labelsize=8, length=3, pad=1.8)
    gap_ax.minorticks_off()
    gap_ax.set_xlabel(r"Distance to unit gain $1-H$", fontsize=8.6, labelpad=0)
    # Both positive fixed-point means vanish linearly in 1-H. The LNA count
    # variances tend to positive constants, giving an inverse-square CV².
    gap_ax.text(0.046, 0.90, r"LNA $\propto (1-H)^{-2}$",
                transform=gap_ax.transAxes, fontsize=9, va="top")
    for spine in gap_ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#96a2aa")
        spine.set_linewidth(0.65)
    gap_ax.grid(axis="y", color="#e5eaed", lw=0.45)
    gap_ax.set_axisbelow(True)


def plot_noise(theory, simulation, errors):
    fig, ax = plt.subplots(figsize=(7.8, 5.55))
    fig.subplots_adjust(left=0.12, right=0.97, bottom=0.235, top=0.80)
    fig.suptitle("Mutual activation (++)", y=0.955, fontweight="bold")
    ax.set_title(
        rf"$A_\tau={A_TAU:g}$, $(\alpha_X,\alpha_Y)=({ALPHA_X:g},{ALPHA_Y:g})$, "
        rf"$(K_{{XY}},K_{{YX}})=({K_XY:.2f},{K_YX:.2f})$, Hill exponent 1",
        fontsize=10, pad=10
    )
    draw_panel(ax, theory, simulation, errors)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="center", bbox_to_anchor=(0.53, 0.093),
               ncol=4, frameon=False, fontsize=9, columnspacing=1.35)
    fig.text(0.53, 0.033, f"Gillespie points use all {N_TRAJECTORIES:,} trajectories per gain. "
             "Bars show ±1 jackknife SE.", ha="center", fontsize=8.7)
    plt.show()


def run():
    """Compute both methods, write the two tables, and show their comparison."""
    theory = theory_table()
    simulation, errors = simulation_table()
    output_dir = Path(__file__).resolve().parent / "origin_data"
    output_dir.mkdir(parents=True, exist_ok=True)
    tables = (("mutual_activation_LNA_all_trajectories.dat", theory),
              (f"mutual_activation_Gillespie_{N_TRAJECTORIES}.dat", simulation))
    for filename, table in tables:
        path = output_dir / filename
        np.savetxt(path, table, delimiter="\t", header="H\tCV2_X\tCV2_Y",
                   comments="", fmt=("%.12g", "%.16g", "%.16g"))
        print(f"Saved {path}", flush=True)
    plot_noise(theory, simulation, errors)
    return theory, simulation


if __name__ == "__main__":
    lna_data, gillespie_data = run()
