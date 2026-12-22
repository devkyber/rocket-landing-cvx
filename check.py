"""Re-solve the results of the report from scratch and compare them with the printed numbers.
Nothing is read from data/ except the stored Monte Carlo table, whose entries are re-computed for a sample of seeds.
    python check.py          under a minute on one core; exits with an error if any number disagrees"""
import csv, sys, time
from experiments import *
bad = 0; t0 = time.time()
def check(name, got, want, tol):
    global bad; ok = abs(got-want) <= tol; bad += not ok
    print('%-4s %-62s report %10.4g   recomputed %10.5g' % ('ok' if ok else 'FAIL', name, want, got), flush=True)

print('\nMars landing of Acikmese and Ploen (2007)')
c = np.cos(np.radians(27)); T = 3100*6*c; M = Vehicle(1905, 1505, .3*T, .8*T, 1/(225*G0*c), 3.7114)
for name, gs, tf, kw, want in (('no surface constraint', 0, 72, dict(glideslope=False), 388.3), ('surface constraint', 0, 75, {}, 390.9), ('4 deg glideslope', 4, 81, {}, 399.9)):
    M.gs = np.radians(gs); o = solve_lcvx(M, np.array([2000., 0, 1500]), np.array([100., 0, -75]), tf, tf, **kw)
    check(name+', fuel (kg)', o['fuel'], want, .051); check('    slack nodes', (o['slack'] > 1e-3).sum(), 0, 0)

print('\nTheorem 1: failure of the relaxation at tf = 11.2 s')
V = np.array([0, 0, -90.])
for N, want in ((50, 28), (100, 54), (200, 106)):
    o = solve_lcvx(booster(), np.array([0., 0, 800]), V, 11.2, N); L = o['slack'] > 1e-3; p = o['p']
    check('slack nodes, N = %d' % N, L.sum(), want, 0)
    check('    nodes where slackness and p3 <= 0 disagree', (L != (p[:, 2] <= 1e-6)).sum(), 0, 0)
    check('    lowest thrust / minimum thrust', (np.linalg.norm(o['u'], axis=1)*o['m'][:-1]).min()/booster().rho1, .883, .001)
o = solve_lcvx(booster(), np.array([80., 0, 800]), V, 11.2, 100); L = o['slack'] > 1e-3
check('slack nodes at 80 m offset', L.sum(), 1, 0); check('    horizontal primer vector at the slack node', np.abs(o['p'][L, :2]).max(), 0, 1e-6)

print('\nLanding of Fig. 2')
P = booster(); q = run(P, R0, V0, state(P, R0, V0))
for k, n, w, t in (('fuel', '6-DoF fuel (kg)', 2157.0, .1), ('lcvx', '3-DoF fuel (kg)', 2142.1, .1), ('lb', 'lower bound (kg)', 2138.9, .1), ('gap', 'optimality gap (%)', .85, .01), ('tf', 'flight time (s)', 11.67, .01), ('it', 'SCvx iterations', 7, 1)): check(n, q[k], w, t)
check('touchdown error below 0.04 m', max(q['miss'], .04), .04, 0)

print('\nTheorem 2: random multipliers must never give a bound above the actual cost')
x0 = state(P, R0, V0); P.tilt0 = 0.; P.aware = True; o = search_tf(P, R0, V0, 6, 24, N=50, grid=37, tol=.03); r = SCvx(P).solve(x0, o)
J = -np.log(1-r['fuel']/P.m0)/P.alpha; yb = maximise_bound(P, R0, V0, r['tf'], o['y'])[1]; g = np.random.default_rng(1); s = np.r_[np.full(3, .05), np.full(3, .3), np.full(yb.size-6, .1)]
D = [dual_bound(P, R0, V0, r['tf'], yb+10**g.uniform(-3, 1)*np.abs(yb).max()*g.normal(size=yb.size)*s) for _ in range(5000)]
check('violations in 5000 random multipliers', (np.array(D) > J).sum(), 0, 0)
F = lambda n: P.m0*(1-np.exp(-P.alpha*dual_bound(P, R0, V0, r['tf'], yb, M=n))); check('change of the bound, 600 to 4800 cells (kg)', abs(F(600)-F(4800)), 0, .01)

print('\nEffect of the time-varying cone (400 m offset, 5 deg/s)')
q = sweep((5, 400.)); check('gap, constant cone (%)', q['gap0'], 31.7, .1); check('gap, time-varying cone (%)', q['gap'], 19.4, .1)

print('\nMonte Carlo: statistics of the stored table, and fresh solutions for a sample of its cases')
R = list(csv.DictReader(open('data/monte_carlo.csv'))); f = lambda k: np.array([float(z[k]) for z in R])
check('cases', len(R), 300, 0); check('median gap (%)', np.median(f('gap_percent')), 4.6, .05); check('95th percentile (%)', np.percentile(f('gap_percent'), 95), 13.5, .051); check('largest gap (%)', f('gap_percent').max(), 21.2, .05)
check('cases with bound above fuel', (f('bound_kg') > f('fuel_kg')).sum(), 0, 0)
for k in (0, 57, 123, 200, 299):
    z = mc(k); check('seed %d, fuel (kg)' % k, z['fuel'], float(R[k]['fuel_kg']), .5); check('seed %d, gap (%%)' % k, z['gap'], float(R[k]['gap_percent']), .05)
print('\n%s in %.0f s' % ('ALL CHECKS PASSED' if not bad else '%d CHECKS FAILED' % bad, time.time()-t0)); sys.exit(bool(bad))
