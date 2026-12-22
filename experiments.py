import sys, pickle, copy, warnings; warnings.filterwarnings('ignore')
from booster import *; from limits import viol
from multiprocessing import Pool

def run(P, r0, v0, x0, S=None, cert=True):
    q = x0[7:11]; P.tilt0 = np.arccos(1-2*(q[1]**2+q[2]**2)); P.aware = True
    o = search_tf(P, r0, v0, 6, 24, N=50, grid=37, tol=.03)
    if o is None: return dict(status='relaxation infeasible')
    S = S or SCvx(P); r = S.solve(x0, o)
    if r is None or not r['ok']: return dict(status='no convergence', lcvx=o['fuel'])
    te, y, u = propagate(P, x0, r['U'], r['tf'])
    d = dict(status='ok', lcvx=o['fuel'], tf3=o['tf'], fuel=r['fuel'], tf=r['tf'], it=r['it'], ts=r['tsolve'],
             miss=np.linalg.norm(y[1:4, -1]), vel=np.linalg.norm(y[4:7, -1]), loose=int((o['slack'] > 1e-3).sum()), **viol(P, y, u))
    if cert:
        lb, ts, D = certificate(P, r0, v0, r['fuel'], o['y'], o['tf']); d.update(lb=lb, gap=100*(r['fuel']-lb)/lb)
        P.aware = False; o2 = search_tf(P, r0, v0, 6, 24, N=50, grid=37, tol=.03)
        lb2 = certificate(P, r0, v0, r['fuel'], o2['y'], o2['tf'])[0]; d.update(lb0=lb2, gap0=100*(r['fuel']-lb2)/lb2); P.aware = True
        lb = max(lb, lb2); d.update(lb=lb, gap=100*(r['fuel']-lb)/lb)   # both bounds are valid
    return d

def mc(seed):
    g = np.random.default_rng(seed); P = booster(); P.m0 *= 1+g.uniform(-.03, .03); P.J = P.J*P.m0/30000
    r0 = np.array([g.uniform(-150, 150), g.uniform(-150, 150), 800+g.uniform(-50, 50)])
    v0 = np.array([g.uniform(-10, 10), g.uniform(-10, 10), -90+g.uniform(-5, 5)])
    ax, ay = np.radians(g.uniform(-5, 5, 2))
    d = run(P, r0, v0, state(P, r0, v0, ax, ay)); d.update(seed=seed, m0=P.m0, r0=r0, v0=v0, ax=ax, ay=ay); return d

def sweep(a):
    w, d = a; P = booster(); P.wmax = np.radians(w); r0 = np.array([d, 0, 800.]); v0 = np.array([0, 0, -90.])
    q = run(P, r0, v0, state(P, r0, v0)); q.update(wlim=w, d=d); return q

if __name__ == '__main__':
    if sys.argv[1] == 'sweep':
        with Pool(2) as p: R = p.map(sweep, [(w, d) for w in (5, 10, 20) for d in np.arange(0, 401, 25.)], chunksize=1)
        pickle.dump(R, open('data/sweep.pkl', 'wb'))
        for q in R: print(q['wlim'], q['d'], q['status'], *(round(float(q[k]), 3) for k in ('lcvx', 'lb', 'fuel', 'gap0', 'gap', 'it', 'w', 'tilt', 'gs', 'Tmin') if k in q))
    else:
        t = time.time()
        with Pool(2) as p: R = p.map(mc, range(int(sys.argv[2])), chunksize=4)
        pickle.dump(R, open('data/mc.pkl', 'wb')); print('time', time.time()-t)
        import collections; print(collections.Counter(q['status'] for q in R))
        ok = [q for q in R if q['status'] == 'ok']
        for k in ('fuel', 'lb', 'gap', 'gap0', 'it', 'ts', 'miss', 'vel', 'loose', 'Tmin', 'Tmax', 'tilt', 'gim', 'w', 'gs'):
            a = np.array([q[k] for q in ok]); print(k, 'min %.4g med %.4g mean %.4g p95 %.4g max %.4g'%(a.min(), np.median(a), a.mean(), np.percentile(a, 95), a.max()))
        for q in R:
            if q['status'] != 'ok': print(q['status'], q['seed'], np.round(q['r0']), np.round(q['v0']), round(q['m0']))
