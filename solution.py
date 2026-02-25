"""
Computational Physics (SCIE6063001)
Week 4: Integrals and Derivatives - Part 1

Exercises 1.1 through 1.6 solved using:
  - Composite Trapezoidal Rule
  - Composite Simpson's 1/3 Rule

Each exercise includes:
  - A plot of the function over its integration interval
  - Numerical integration results from both methods
  - Error estimation against the known analytical solution
"""

import numpy as np
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Shared numerical integration utilities
# ---------------------------------------------------------------------------

def trapezoidal(f, a, b, n):
    """
    Composite Trapezoidal Rule.

    Parameters
    ----------
    f : callable  Function to integrate (must accept a numpy array).
    a : float     Lower bound.
    b : float     Upper bound.
    n : int       Number of sub-intervals.

    Returns
    -------
    float  Approximation of the integral.
    """
    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    y = f(x)
    return h * (y[0] / 2.0 + np.sum(y[1:-1]) + y[-1] / 2.0)


def simpsons(f, a, b, n):
    """
    Composite Simpson's 1/3 Rule.

    Parameters
    ----------
    f : callable  Function to integrate (must accept a numpy array).
    a : float     Lower bound.
    b : float     Upper bound.
    n : int       Number of sub-intervals (forced even).

    Returns
    -------
    float  Approximation of the integral.
    """
    if n % 2 != 0:
        n += 1
    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    y = f(x)
    return (h / 3.0) * (y[0] + 4.0 * np.sum(y[1:-1:2]) + 2.0 * np.sum(y[2:-2:2]) + y[-1])


def print_results(label, trap, simp, true_val, unit):
    """Print a formatted comparison table for one exercise."""
    print("=" * 60)
    print(label)
    print(f"  Trapezoidal  : {trap:.8f} {unit}")
    print(f"  Simpson's    : {simp:.8f} {unit}")
    print(f"  Analytical   : {true_val:.8f} {unit}")
    print(f"  Error (Trap) : {abs(trap - true_val):.4e}")
    print(f"  Error (Simp) : {abs(simp - true_val):.4e}")
    print()


# ---------------------------------------------------------------------------
# Exercise 1.1 - Mass of a one-dimensional rod
# ---------------------------------------------------------------------------

def exercise_1_1():
    """
    Metal rod, length 20 cm, density rho(x) = exp(x/2) gr/cm^3.

    Mass = integral from 0 to 20 of exp(x/2) dx
    Analytical: [2 * exp(x/2)]_0^20 = 2*(exp(10) - 1)
    """
    a, b, n = 0.0, 20.0, 1000

    def rho(x):
        return np.exp(0.5 * x)

    x_plot = np.linspace(a, b, 500)
    plt.figure(figsize=(7, 4))
    plt.plot(x_plot, rho(x_plot), color="steelblue", linewidth=2)
    plt.fill_between(x_plot, rho(x_plot), alpha=0.25, color="steelblue")
    plt.xlabel("x (cm)")
    plt.ylabel("rho(x)  [gr/cm^3]")
    plt.title("Exercise 1.1 -- Rod Density: rho(x) = exp(x/2)")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig("ex1_1_plot.png", dpi=120)
    plt.show()

    trap = trapezoidal(rho, a, b, n)
    simp = simpsons(rho, a, b, n)
    true_val = 2.0 * (np.exp(10.0) - 1.0)
    print_results("Exercise 1.1 -- Mass of 1D Rod", trap, simp, true_val, "gr")


# ---------------------------------------------------------------------------
# Exercise 1.2 - Mass of a two-dimensional disk
# ---------------------------------------------------------------------------

def exercise_1_2():
    """
    Disk centered at origin, radius R = 5 cm.
    Constant surface density rho = 4/5 gr/cm^2 yields mass = 20*pi.

    The disk is sliced into horizontal strips of width dy at position x:
      strip length = 2 * sqrt(R^2 - x^2)
      mass = integral from -R to R of rho * 2 * sqrt(R^2 - x^2) dx

    Analytical: rho * pi * R^2 = (4/5) * pi * 25 = 20*pi
    """
    R = 5.0
    rho = 4.0 / 5.0
    a, b, n = -R, R, 1000

    def integrand(x):
        return rho * 2.0 * np.sqrt(np.maximum(R**2 - x**2, 0.0))

    x_plot = np.linspace(a, b, 500)
    plt.figure(figsize=(7, 4))
    plt.plot(x_plot, integrand(x_plot), color="darkorange", linewidth=2)
    plt.fill_between(x_plot, integrand(x_plot), alpha=0.25, color="darkorange")
    plt.xlabel("x (cm)")
    plt.ylabel("rho * 2*sqrt(R^2 - x^2)  [gr/cm]")
    plt.title("Exercise 1.2 -- Disk Slice Integrand")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig("ex1_2_plot.png", dpi=120)
    plt.show()

    trap = trapezoidal(integrand, a, b, n)
    simp = simpsons(integrand, a, b, n)
    true_val = 20.0 * np.pi
    print_results("Exercise 1.2 -- Mass of 2D Disk", trap, simp, true_val, "gr")


# ---------------------------------------------------------------------------
# Exercise 1.3 - Work to stretch a spring
# ---------------------------------------------------------------------------

def exercise_1_3():
    """
    Spring: natural length 10 cm.
    Given: 2 J of work stretches the spring from 10 cm to 15 cm
           (extension x = 0 to x = 0.05 m).

    Hooke's law: F(x) = k * x
    W1 = integral from 0 to 0.05 of k*x dx = k * (0.05)^2 / 2 = 2 J
    => k = 2 / 0.00125 = 1600 N/m

    Work from 15 cm to 20 cm (extension 0.05 m to 0.10 m):
    W2 = integral from 0.05 to 0.10 of 1600*x dx
    Analytical: 1600 * (0.10^2 - 0.05^2) / 2 = 6 J
    """
    k = 1600.0      # N/m
    a, b, n = 0.05, 0.10, 1000

    def force(x):
        return k * x

    x_plot = np.linspace(a, b, 500)
    plt.figure(figsize=(7, 4))
    plt.plot(x_plot, force(x_plot), color="seagreen", linewidth=2)
    plt.fill_between(x_plot, force(x_plot), alpha=0.25, color="seagreen")
    plt.xlabel("Extension x  [m]")
    plt.ylabel("Force F(x)  [N]")
    plt.title("Exercise 1.3 -- Spring Force: F(x) = 1600x  (k = 1600 N/m)")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig("ex1_3_plot.png", dpi=120)
    plt.show()

    trap = trapezoidal(force, a, b, n)
    simp = simpsons(force, a, b, n)
    true_val = 6.0
    print_results("Exercise 1.3 -- Work to Stretch Spring (15 cm to 20 cm)",
                  trap, simp, true_val, "J")


# ---------------------------------------------------------------------------
# Exercise 1.4 - Work to pump water from an inverted cone
# ---------------------------------------------------------------------------

def exercise_1_4():
    """
    Inverted cone: height H = 12 m, base radius R = 4 m (at the top).
    Initially full; water is pumped out until 4 m of water remains.

    At height y from the apex, the cone radius: r(y) = (R/H) * y = y/3
    Disk cross-section area:                   A(y) = pi * (y/3)^2
    Distance each slice travels to the rim:    d(y) = H - y = 12 - y

    Work = rho_w * g * integral from 4 to 12 of A(y) * (12-y) dy
         = 1000 * 9.8 * (pi/9) * integral from 4 to 12 of y^2 * (12-y) dy

    Analytical inner integral:
      [4y^3 - y^4/4] from 4 to 12 = (6912 - 5184) - (256 - 64) = 1536
    True work = 9800 * pi/9 * 1536  J
    """
    H, R = 12.0, 4.0
    rho_w, g = 1000.0, 9.8
    a, b, n = 4.0, H, 1000

    def integrand(y):
        r = (R / H) * y
        A = np.pi * r**2
        return rho_w * g * A * (H - y)

    y_plot = np.linspace(a, b, 500)
    plt.figure(figsize=(7, 4))
    plt.plot(y_plot, integrand(y_plot), color="crimson", linewidth=2)
    plt.fill_between(y_plot, integrand(y_plot), alpha=0.25, color="crimson")
    plt.xlabel("y  [m]  (height from apex)")
    plt.ylabel("Work integrand  [J/m]")
    plt.title("Exercise 1.4 -- Pump Work Integrand: rho*g*pi*(y/3)^2*(12-y)")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig("ex1_4_plot.png", dpi=120)
    plt.show()

    trap = trapezoidal(integrand, a, b, n)
    simp = simpsons(integrand, a, b, n)
    inner = (4.0 * 12.0**3 - 12.0**4 / 4.0) - (4.0 * 4.0**3 - 4.0**4 / 4.0)
    true_val = rho_w * g * np.pi * (R / H)**2 * inner
    print_results("Exercise 1.4 -- Work to Pump Water (Inverted Cone)",
                  trap, simp, true_val, "J")


# ---------------------------------------------------------------------------
# Exercise 1.5 - Arc length of a curve
# ---------------------------------------------------------------------------

def exercise_1_5():
    """
    f(x) = (1/3) * (x^2 + 2)^(3/2),  x in [0, 1].

    f'(x) = x * sqrt(x^2 + 2)
    [f'(x)]^2 = x^2 * (x^2 + 2) = x^4 + 2*x^2
    1 + [f'(x)]^2 = x^4 + 2*x^2 + 1 = (x^2 + 1)^2
    Arc length integrand: sqrt(1 + [f'(x)]^2) = x^2 + 1

    L = integral from 0 to 1 of (x^2 + 1) dx = [x^3/3 + x]_0^1 = 4/3
    """
    a, b, n = 0.0, 1.0, 1000

    def f_curve(x):
        return (1.0 / 3.0) * (x**2 + 2.0)**1.5

    def integrand(x):
        return x**2 + 1.0

    x_plot = np.linspace(a, b, 500)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(x_plot, f_curve(x_plot), color="purple", linewidth=2)
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("f(x)")
    axes[0].set_title("f(x) = (1/3)(x^2 + 2)^(3/2)")
    axes[0].grid(True, linestyle="--", alpha=0.6)

    axes[1].plot(x_plot, integrand(x_plot), color="mediumpurple", linewidth=2)
    axes[1].fill_between(x_plot, integrand(x_plot), alpha=0.25, color="mediumpurple")
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("sqrt(1 + f'(x)^2) = x^2 + 1")
    axes[1].set_title("Arc Length Integrand")
    axes[1].grid(True, linestyle="--", alpha=0.6)

    fig.suptitle("Exercise 1.5 -- Arc Length of f(x) = (1/3)(x^2+2)^(3/2)")
    plt.tight_layout()
    plt.savefig("ex1_5_plot.png", dpi=120)
    plt.show()

    trap = trapezoidal(integrand, a, b, n)
    simp = simpsons(integrand, a, b, n)
    true_val = 4.0 / 3.0
    print_results("Exercise 1.5 -- Arc Length", trap, simp, true_val, "units")


# ---------------------------------------------------------------------------
# Exercise 1.6 - Surface area of a solid of revolution
# ---------------------------------------------------------------------------

def exercise_1_6():
    """
    Curve y = sqrt(4 - x^2), x in [0, 2], revolved around the x-axis.

    This is a quarter-circle of radius 2; revolution generates a hemisphere.

    y'(x) = -x / sqrt(4 - x^2)
    1 + [y'(x)]^2 = 4 / (4 - x^2)
    sqrt(1 + [y'(x)]^2) = 2 / sqrt(4 - x^2)

    SA integrand = 2*pi * y * sqrt(1 + y'^2)
                 = 2*pi * sqrt(4 - x^2) * 2 / sqrt(4 - x^2)
                 = 4*pi   (constant)

    SA = integral from 0 to 2 of 4*pi dx = 8*pi
    """
    a, b, n = 0.0, 2.0, 1000

    def y_curve(x):
        return np.sqrt(np.maximum(4.0 - x**2, 0.0))

    def integrand(x):
        return 4.0 * np.pi * np.ones_like(x)

    x_plot = np.linspace(a, b, 500)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(x_plot, y_curve(x_plot), color="teal", linewidth=2)
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")
    axes[0].set_title("Curve: y = sqrt(4 - x^2)")
    axes[0].set_aspect("equal")
    axes[0].grid(True, linestyle="--", alpha=0.6)

    axes[1].plot(x_plot, integrand(x_plot), color="darkcyan", linewidth=2)
    axes[1].fill_between(x_plot, integrand(x_plot), alpha=0.25, color="darkcyan")
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("2*pi*y*sqrt(1 + y'^2)")
    axes[1].set_title("SA Integrand = 4*pi  (constant)")
    axes[1].set_ylim(0, 15)
    axes[1].grid(True, linestyle="--", alpha=0.6)

    fig.suptitle("Exercise 1.6 -- Surface Area: y=sqrt(4-x^2) revolved around x-axis")
    plt.tight_layout()
    plt.savefig("ex1_6_plot.png", dpi=120)
    plt.show()

    trap = trapezoidal(integrand, a, b, n)
    simp = simpsons(integrand, a, b, n)
    true_val = 8.0 * np.pi
    print_results("Exercise 1.6 -- Surface Area of Revolution",
                  trap, simp, true_val, "units^2")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    exercise_1_1()
    exercise_1_2()
    exercise_1_3()
    exercise_1_4()
    exercise_1_5()
    exercise_1_6()

