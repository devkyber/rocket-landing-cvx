# A Global Lower Bound on Fuel for 6-DoF Rocket Landing via Convex Duality

[![check](https://github.com/devkyber/rocket-landing-cvx/actions/workflows/check.yml/badge.svg)](https://github.com/devkyber/rocket-landing-cvx/actions/workflows/check.yml)

Code and data for the report of the same name. Successive convexification (SCvx) returns a 6-DoF landing that is only locally optimal. The Lagrange dual of the 3-DoF point-mass problem bounds the fuel of every feasible 6-DoF landing from below, so it shows how much fuel a better landing could still save.

![Landing and 300 Monte Carlo cases](figures/fig2.png)

## Check the results

```
pip install -r requirements.txt
python check.py
```

`check.py` solves the problems again from scratch and compares each result with the number printed in the report. It takes under a minute on one core and exits with an error if any number disagrees. GitHub runs it on every push; the badge above links to the logs.

| Result | Report |
|---|---|
| Mars landing of Açıkmeşe and Ploen (2007), fuel for three cases | 388.3, 390.9, 399.9 kg (published: 387.9, 390.4, 399.5 kg) |
| 134 m divert: 6-DoF fuel, lower bound, gap | 2157.0 kg, 2138.9 kg, 0.85 % |
| Failure of the relaxation at 11.2 s: slack nodes for N = 50, 100, 200 | 28, 54, 106 |
| 300 Monte Carlo cases: median, 95th percentile and largest gap | 4.6 %, 13.5 %, 21.2 % |
| 400 m offset, 5°/s: gap with constant and time-varying cone | 31.7 %, 19.4 % |

## Test of Theorem 1

![Primer vector and slack nodes](figures/theorem1_test.png)

With zero offset the horizontal part of the primer vector is zero, and the slack nodes are exactly those with a nonpositive vertical part (case b). With an 80 m offset, the only slack node lies where the horizontal part crosses zero (case a).

## Files

| File | Content |
|---|---|
| `landing.py` | 3-DoF lossless convexification, flight-time search, dual bound (Theorem 2) |
| `scvx.py` | 6-DoF dynamics, discretization, SCvx, nonlinear simulation |
| `booster.py`, `limits.py` | vehicle parameters, constraint checks |
| `experiments.py` | `python experiments.py mc 300` and `python experiments.py sweep` |
| `relaxation.py`, `theorem1_test.py`, `restarts.py`, `verify.py` | slack nodes, Theorem 1, SCvx from other initial guesses, checks of the dynamics and the bound |
| `nominal.py`, `figdata.py`, `render.py`, `make_figures.py` | data, Blender renders (needs `pip install bpy`) and figures |
| `data/monte_carlo.csv`, `data/gap_map.csv` | every Monte Carlo case and every point of the gap map |

## SCvx settings

| Setting | Value |
|---|---|
| Intervals, control | 30, first-order hold; RK4 with 8 substeps per interval |
| Scales | mass m(0), length 500 m, velocity 50 m/s, body rate 0.3 rad/s, thrust ρ₂, time 10 s |
| Weights | final mass 20, virtual control 1000, trust region 0.02, gimbal motion 0.5 |
| Margins | minimum thrust +1 %, tilt and body rate −3 % |
| Stopping rule | virtual control below 1e-6 and fuel change below 2e-5 m(0) in two successive iterations |

## Limits of the results

- The model has no aerodynamic forces, and the inertia is constant during the burn. The booster parameters are illustrative.
- At a body-rate limit of 3°/s, SCvx did not converge for offsets of 350 m and 400 m. The report uses 4 to 20°/s.
- Refining SCvx from 30 to 60 intervals lowers the fuel by about 0.1 to 0.3 % (`restarts.py`), so a small part of each gap comes from the control grid.
- The bound is minimized over a refined grid of flight times, not over a continuum.
