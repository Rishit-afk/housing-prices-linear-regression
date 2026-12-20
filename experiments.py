"""Experiments for the housing linear-regression project (SquareFeet only).

Run:   python experiments.py
Needs: housing_train.csv in this folder (create it with splitting_data.py).
Saves: results/lr_scaled.png and results/lr_unscaled.png

Reuses the data prep and the from-scratch functions in training.py.
"""

import os
import numpy as np
import matplotlib.pyplot as plt

from training import x, y, x_train, cost, gradient_descent

ITER_LIMIT = 15000
SWEEP_TOL = 1e-8     # tolerance used for the learning-rate sweeps (experiments 1 and 2)
RUN_SLOW_CHECK = False   # experiment 4 takes about a minute; set True to run it

os.makedirs("results", exist_ok=True)


def run_rates(x_in, y_in, rates, label):
    """Train once per learning rate. Print a table and return all the results."""
    results = {}
    print("\n" + label)
    print("alpha      iters  stop reason               w           b          cost  never rises")
    for alpha in rates:
        with np.errstate(all="ignore"):   # a diverging run overflows; we expect that
            w_, b_, hist, its, reason = gradient_descent(x_in, y_in, 0, 0, SWEEP_TOL, alpha, ITER_LIMIT)
        never_rises = bool(np.all(np.diff(hist) <= 1e-12))
        results[alpha] = (w_, b_, hist, its, reason)
        print(f"{alpha:<9}{its:>7}  {reason:<22}{w_:>10.4g}{b_:>12.4g}{hist[-1]:>14.6g}  {never_rises}")
    return results


def plot_results(results, title, filename):
    """One cost curve per learning rate, on log axes. Saves the figure to results/."""
    plt.figure()
    for alpha, (w_, b_, hist, its, reason) in results.items():
        # cap huge values so the log axis does not overflow when a run diverges
        plt.plot(np.clip(hist, None, 10), label=f"alpha={alpha} ({reason})")
    plt.xscale("log")
    plt.yscale("log")
    plt.ylim(0.004, 1)
    plt.xlabel("Iteration (log scale)")
    plt.ylabel("Cost (log scale)")
    plt.title(title)
    plt.legend(fontsize=7)
    plt.savefig(os.path.join("results", filename), dpi=150, bbox_inches="tight")


# 1. Learning-rate sweep on SCALED SquareFeet: too small, good, and diverging
scaled_rates = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 1.5, 1.8, 2, 3]
scaled_results = run_rates(x, y, scaled_rates, "1. SCALED SquareFeet")
plot_results(scaled_results, "Scaled SquareFeet", "lr_scaled.png")

# 2. The same sweep on UNSCALED (raw) SquareFeet: only tiny rates survive
unscaled_rates = [1e-4, 1e-5, 1e-6, 3e-7, 1e-7, 3e-8, 1e-8]
unscaled_results = run_rates(x_train, y, unscaled_rates, "2. UNSCALED SquareFeet")
plot_results(unscaled_results, "Unscaled SquareFeet", "lr_unscaled.png")

# 3. Does gradient descent find the same line as least squares? Vary the tolerance.
w_ref, b_ref = np.polyfit(x, y, 1)   # independent answer: no learning rate, no iterations
print("\n3. GD vs polyfit at alpha = 0.3, for different tolerances")
print(f"polyfit: w={w_ref:.6f}  b={b_ref:.6f}  cost={cost(x, y, w_ref, b_ref):.8f}")
print("tolerance  iters   w error   b error")
for tol in (1e-8, 1e-10, 1e-12):
    w_gd, b_gd, hist, its, reason = gradient_descent(x, y, 0, 0, tol, 0.3, ITER_LIMIT)
    print(f"{tol:<9}{its:>7}{abs(w_gd - w_ref) / abs(w_ref):>10.4%}{abs(b_gd - b_ref) / abs(b_ref):>10.4%}")

# 4. (slow) Is the tolerance trustworthy on unscaled data? Make it almost never fire.
if RUN_SLOW_CHECK:
    w_u, b_u = np.polyfit(x_train, y, 1)   # best line for the unscaled data
    w_gd, b_gd, hist, its, reason = gradient_descent(x_train, y, 0, 0, 1e-14, 3e-7, 100000)
    print("\n4. UNSCALED, alpha = 3e-7, tolerance 1e-14, up to 100,000 iterations")
    print(f"stopped after {its} iterations ({reason})")
    print(f"GD:      w={w_gd:.6g}  b={b_gd:.6g}  cost={hist[-1]:.6f}")
    print(f"polyfit: w={w_u:.6g}  b={b_u:.6g}  cost={cost(x_train, y, w_u, b_u):.6f}")

plt.show()