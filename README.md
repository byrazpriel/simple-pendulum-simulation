# Simple Pendulum Simulation

A numerical solution and real-time animation of the simple (non-linear) pendulum, with the string
tension computed along the motion. The physics is derived by hand in
[`docs/theory/`](docs/theory/) and solved numerically in Python with SciPy.

![Final frame of the animation](results/snapshot_final_frame.png)

*Final frame of the animation (t = 5.98 s). Left, top to bottom: θ(t), θ̇(t), θ̈(t) and T(θ).
Right: the pendulum. The image was rendered headlessly from the animation's last frame.*

## Physical background and goal

A point mass hangs from a massless, inextensible string and swings under gravity, without friction.
The goal is to solve the equation of motion and the tension function numerically and to visualize the
motion together with the angle, the angular velocity, the angular acceleration and the string tension.

## Mathematical model

The derivation (Newton's second law in polar coordinates) gives:

```
θ''  = -(g/ℓ) sin θ                 (equation of motion)
T    =  m ( g cos θ + ℓ θ'^2 )      (string tension)
```

where θ is measured from the downward vertical, ℓ is the string length, m the mass and g the
gravitational acceleration. The full derivation is in the two documents linked
[below](#mathematical-derivation).

## Computational method

- The second-order ODE is written as a first-order system for `y = [θ, θ']`.
- It is solved with `scipy.integrate.solve_ivp` using the adaptive 8th-order Runge–Kutta method
  **DOP853** (`rtol = 1e-10`, `atol = 1e-12`) with dense output.
- θ'' and T are computed algebraically from the solution, not by numerical differentiation.

## Features

- Numerical solution of the non-linear pendulum equation (no small-angle approximation).
- Interactive animation: the pendulum on the right, and four graphs that advance in time on the left:
  θ(t), θ̇(t), θ̈(t) and T(θ).
- Built-in verification (`run_checks`) that prints energy conservation, the period compared with the
  exact elliptic-integral value, tension checks, convergence with tolerance and a method comparison.
- All physical parameters are constants at the top of `src/pendulum.py`.

### Default parameters

| Quantity | Value |
|---|---|
| Mass `m` | 1 kg |
| String length `ℓ` | 1 m |
| Gravity `g` | 9.81 m/s² |
| Initial angle `θ(0)` | 30° |
| Initial angular velocity `θ'(0)` | 0 |
| Simulated time | 6 s (about 3 periods) |

## Installation and usage

Requires Python 3. The project was developed and tested with Python 3.12.3, NumPy 2.5.4,
SciPy 1.18.1 and Matplotlib 3.11.2.

```bash
git clone <repository-url>
cd simple-pendulum-simulation
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/pendulum.py
```

Running the script first prints the verification checks and then opens the interactive animation
window (a graphical Matplotlib backend is required for the window).

## Results

The verification output below is the actual output of `run_checks()`
(also saved in [`results/verification_output.txt`](results/verification_output.txt)):

| Check | Result |
|---|---|
| Max relative energy drift | 6.5·10⁻¹¹ |
| Period, numerical vs exact (elliptic integral) | 2.0409898895 s vs 2.0409898895 s (relative error 6·10⁻¹²) |
| Period, small-angle approximation | 2.0061 s (the non-linear period is 1.74% longer) |
| Tension at the turning point | 8.495709 N, equal to the closed form `mg cos θ₀` |
| Tension at the bottom | 12.438582 N, equal to the closed form `mg(3 − 2 cos θ₀)`; larger than `mg = 9.81 N` |
| Max θ difference vs small-angle solution over 6 s | 0.156 rad |

Convergence: the maximum θ error against a tight reference solution (rtol = 1e-13) is
1.2·10⁻⁴, 1.8·10⁻⁶, 1.4·10⁻⁸ and 1.6·10⁻¹⁰ rad for `rtol` = 1e-4, 1e-6, 1e-8 and 1e-10.

## Mathematical derivation

| File | Description |
|---|---|
| [`docs/theory/derivation_handwritten.pdf`](docs/theory/derivation_handwritten.pdf) | The original handwritten derivation (unchanged). |
| [`docs/theory/derivation_typeset.pdf`](docs/theory/derivation_typeset.pdf) | The same derivation typeset with LaTeX. Source: [`derivation_typeset.tex`](docs/theory/derivation_typeset.tex). |

To rebuild the typeset PDF: `cd docs/theory && pdflatex derivation_typeset.tex` (run twice).

## Repository structure

```
simple-pendulum-simulation/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   └── pendulum.py                  # model, solver, verification, animation
├── results/
│   ├── snapshot_final_frame.png     # final frame of the animation
│   └── verification_output.txt      # output of run_checks()
└── docs/
    └── theory/
        ├── derivation_handwritten.pdf
        ├── derivation_typeset.pdf
        ├── derivation_typeset.tex
        └── figures/
            └── diagram_from_handwritten.png   # sketch used by the .tex file
```

## Limitations

- Point mass, massless inextensible string, no friction or air resistance.
- The animation is computed in advance on a fixed time grid and then played back.

## Notes

The LaTeX derivation was converted from my handwritten derivation to LaTeX using Claude, so it may have mistakes.
