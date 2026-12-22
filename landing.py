"""Fuel-optimal rocket landing: 3-DoF lossless convexification (LCvx), weak-duality
certificate, and 6-DoF successive convexification (SCvx).  z axis is up, SI units."""
import numpy as np, cvxpy as cp, time
from dataclasses import dataclass, field
from scipy.optimize import minimize
from scipy.integrate import solve_ivp

G0 = 9.80665
E3 = np.array([0., 0., 1.])

@dataclass
class Vehicle:
    m0: float; mdry: float; rho1: float; rho2: float; alpha: float; g: float
    gs: float = 0.0            # glideslope elevation angle [rad] (0: stay above ground)
    cone: float = np.pi        # max angle of inertial thrust from vertical (3-DoF)
    # 6-DoF only
    J: np.ndarray = None; arm: float = 0.0
    tilt: float = 0.0; gimbal: float = 0.0; wmax: float = 0.0
    tilt0: float = 0.0; aware: bool = False

    def cone_at(P, t, tf, pad=0.0):
        """Largest angle between inertial thrust and vertical that any 6-DoF motion can
        reach at time t: gimbal + min(tilt limit, slew from t=0, slew back to upright)."""
        t = np.asarray(t, float)
        if not P.aware: return np.full(t.shape, P.cone)
        a = np.minimum(P.tilt0+P.wmax*(t+pad), P.wmax*(tf-t+pad))
        return P.gimbal+np.minimum(P.tilt, a)

# ---------------------------------------------------------------- 3-DoF LCvx (P1)
def solve_lcvx(P, r0, v0, tf, N=60, glideslope=True, lower_bound=True, solver=cp.CLARABEL,
               vertical_end=False):
    L, V = max(np.linalg.norm(r0), 1.), 0.
    dt = tf/N; g = np.array([0, 0, -P.g]); acc = P.rho2/P.m0
    Ls = L; Vs = L/tf; As = acc                       # scales
    r = cp.Variable((N+1, 3)); v = cp.Variable((N+1, 3)); zeta = cp.Variable(N+1); KZ = 1/(P.alpha*acc*tf); z = zeta/KZ+np.log(P.m0)
    u = cp.Variable((N, 3)); s = cp.Variable(N)
    t = np.arange(N)*dt
    mlo = P.m0-P.alpha*P.rho2*t; mhi = P.m0-P.alpha*P.rho1*t
    if mlo.min() <= 0: mlo = np.maximum(mlo, P.mdry*0.9)
    z0 = np.log(np.maximum(mlo, P.mdry*0.9)); dz = z[:N]-z0
    G = np.tile(g, (N, 1))
    dyn_r = r[1:] == r[:-1]+(dt*Vs/Ls)*v[:-1]+(0.5*dt**2/Ls)*(u*As+G)
    dyn_v = v[1:] == v[:-1]+(dt/Vs)*(u*As+G)
    dyn_z = zeta[1:] == zeta[:-1]-(KZ*P.alpha*dt*As)*s
    soc = cp.norm(u, axis=1) <= s
    c = [r[0] == r0/Ls, v[0] == v0/Vs, zeta[0] == 0, r[N] == 0, v[N] == 0,
         dyn_r, dyn_v, dyn_z, soc,
         zeta[:N] <= KZ*np.log(mhi/P.m0), zeta[:N] >= KZ*(z0-np.log(P.m0)),
         zeta[N] >= KZ*np.log(P.mdry/P.m0), s <= cp.multiply(P.rho2*np.exp(-z0)/As, 1-dz)]
    if lower_bound:
        c.append(s >= cp.multiply(P.rho1*np.exp(-z0)/As, 1-dz+0.5*cp.square(dz)))
    cn = P.cone_at(t+dt/2, tf, dt/2)
    if cn.max() < np.pi/2+1e-9: c.append(u[:, 2] >= cp.multiply(np.cos(cn), s))
    gsc = None
    if glideslope:
        gsc = r[1:N, 2] >= np.tan(P.gs)*cp.norm(r[1:N, :2], axis=1); c.append(gsc)
    if vertical_end: c.append(u[N-1, :2] == 0)
    pb = cp.Problem(cp.Minimize(cp.sum(s)/N), c)
    for sv in (solver, cp.ECOS):
        try: pb.solve(solver=sv)
        except cp.SolverError: continue
        if pb.status == "optimal": break
    if pb.status != "optimal": return None
    k = dt*As*N                                            # undo objective scaling
    lr = k*dyn_r.dual_value/Ls; lv = k*dyn_v.dual_value/Vs; lz = k*dyn_z.dual_value*KZ
    p = (0.5*dt**2*lr+dt*lv)/dt                             # discrete primer vector
    out = dict(tf=tf, N=N, dt=dt, t=t, r=r.value*Ls, v=v.value*Vs, m=np.exp(z.value),
               u=u.value*As, s=s.value*As, J=pb.value*k, p=p, lz=lz,
               fuel=P.m0-np.exp(z.value[-1]), solve=pb.solver_stats.solve_time,
               slack=(s.value-np.linalg.norm(u.value, axis=1))/s.value,
               iters=pb.solver_stats.num_iters,
               gs=None if gsc is None else np.ravel(gsc.dual_value))
    # sign convention: thrust must align with +p
    if np.sum(out['p']*out['u']) < 0: out['p'] = -out['p']
    # warm start (a,b,phi) for the continuous-time dual bound
    tm = (np.arange(N)+.5)*dt; X = np.stack([tf-tm, np.ones(N)], 1)
    ab = np.linalg.lstsq(X, out['p'], rcond=None)[0]
    Phi = np.concatenate([lz, [0.]]); Phi = Phi if np.mean(Phi) < 0 else -Phi
    out['y'] = np.concatenate([ab[0], ab[1], -(np.diff(Phi))/dt])
    return out

def search_tf(P, r0, v0, tlo, thi, N=60, tol=0.05, grid=12, **kw):
    ts = np.linspace(tlo, thi, grid); f = []
    for tf in ts:
        o = solve_lcvx(P, r0, v0, tf, N, **kw); f.append(np.inf if o is None else o['fuel'])
    if not np.isfinite(min(f)): return None
    i = int(np.argmin(f)); a, b = ts[max(i-1, 0)], ts[min(i+1, grid-1)]
    gr = (np.sqrt(5)-1)/2
    F = lambda x: (lambda o: np.inf if o is None else o['fuel'])(solve_lcvx(P, r0, v0, x, N, **kw))
    c, d = b-gr*(b-a), a+gr*(b-a); fc, fd = F(c), F(d)
    while b-a > tol:
        # infeasible side is the short-time side
        if (fc <= fd and np.isfinite(fc)): b, d, fd = d, c, fc; c = b-gr*(b-a); fc = F(c)
        else: a, c, fc = c, d, fd; d = a+gr*(b-a); fd = F(d)
    for x in (0.5*(a+b), b, ts[i]):
        o = solve_lcvx(P, r0, v0, x, N, **kw)
        if o is not None: return o

# ---------------------------------------------------------------- weak-duality bound
def support(p, cone):
    """h(p)=max p'd over unit d within `cone` of vertical, and the maximiser d."""
    n = np.linalg.norm(p, axis=1)+1e-300
    ang = np.arccos(np.clip(p[:, 2]/n, -1, 1)); h = n.copy(); d = p/n[:, None]
    out = ang > cone
    if out.any():
        cone = cone[out]; ph = p[out, :2]; nh = np.linalg.norm(ph, axis=1)+1e-300
        d[out, :2] = np.sin(cone)[:, None]*ph/nh[:, None]; d[out, 2] = np.cos(cone)
        h[out] = np.sum(p[out]*d[out], axis=1)
    return h, d

def dual_bound(P, r0, v0, tf, y, M=600, rf=0, vf=0, grad=False):
    """Lower bound on J=int |T|/m dt over ALL trajectories of duration tf.
    y=(a,b,phi): multipliers of the terminal position/velocity equations and of the
    log-mass equation (phi piecewise constant).  Valid for every y (weak duality)."""
    a, b, phi = y[:3], y[3:6], y[6:]
    dt = tf/M; t = (np.arange(M)+.5)*dt; g = np.array([0, 0, -P.g])
    idx = np.minimum((t/tf*len(phi)).astype(int), len(phi)-1); ph = phi[idx]
    Phi = dt*(np.cumsum(ph[::-1])[::-1]-0.5*ph)              # int_t^tf phi
    p = b+np.outer(tf-t, a); h, d = support(p, P.cone_at(t, tf, dt/2))
    zl = np.log(np.maximum(P.m0-P.alpha*P.rho2*t, P.mdry)); zh = np.log(P.m0-P.alpha*P.rho1*t)
    c = 1+P.alpha*Phi-h
    w = np.where(c >= 0, c*P.rho1, c*P.rho2)                 # minimise over sigma
    q = lambda z: ph*z+w*np.exp(-z)                          # then over z in [zl,zh]
    with np.errstate(all='ignore'):
        zs = np.where((w > 0) & (ph > 0), np.log(np.maximum(w, 1e-300)/np.maximum(ph, 1e-300)), zl)
    Z = np.stack([zl, zh, np.clip(zs, zl, zh)]); Q = q(Z); k = Q.argmin(0)
    z = Z[k, np.arange(M)]; val = Q[k, np.arange(M)]
    ca = -(r0-rf)-v0*tf-0.5*g*tf**2; cb = vf-v0-g*tf
    D = a@ca+b@cb+dt*np.sum(val)-np.log(P.m0)*dt*np.sum(ph)
    if not grad: return D
    s = np.where(c >= 0, P.rho1, P.rho2)*np.exp(-z)
    ga = ca-dt*((tf-t)*s)@d; gb = cb-dt*s@d
    cz = P.alpha*dt*(np.cumsum(s)-0.5*s)
    gp = np.bincount(idx, weights=dt*(z-np.log(P.m0)+cz), minlength=len(phi))
    return D, np.concatenate([ga, gb, gp])

def maximise_bound(P, r0, v0, tf, y0=None, nphi=20, rf=0, vf=0, M=600):
    if y0 is None: y0 = np.zeros(6+nphi); y0[5] = 1.0
    S = np.concatenate([np.full(3, 1/tf), np.ones(3), np.full(len(y0)-6, 1/tf)])
    f = lambda x: tuple(-np.asarray(q) if i == 0 else -q*S for i, q in
                        enumerate(dual_bound(P, r0, v0, tf, x*S, M, rf, vf, True)))
    best = None; x = y0/S
    for _ in range(4):
        o = minimize(f, x, jac=True, method='L-BFGS-B', options=dict(maxiter=600, maxcor=30))
        if best is not None and -o.fun < best[0]+1e-6: break
        best = (-o.fun, o.x*S); x = o.x
    return best

def certificate(P, r0, v0, fuel_ub, y0, tf0, n=24, m0=None):
    """Global fuel lower bound: min over tf of the maximised dual bound.  Only tf up to
    fuel_ub/(alpha*rho1) matters, since longer flights burn more than fuel_ub anyway."""
    F = lambda D: P.m0*(1-np.exp(-P.alpha*D)); Yc = {}
    def val(tf):
        yn = min(Yc, key=lambda q: abs(q-tf)) if Yc else None
        c = [maximise_bound(P, r0, v0, tf, y) for y in ([y0] if yn is None else [y0, Yc[yn]])]
        b = max(c, key=lambda q: q[0]); Yc[tf] = b[1]; return F(b[0])
    hi = fuel_ub/(P.alpha*P.rho1); val(tf0)
    ts = np.linspace(0.35*tf0, hi, n); D = np.array([val(t) for t in ts])
    ts = np.append(ts, tf0); D = np.append(D, val(tf0)); o = np.argsort(ts); ts, D = ts[o], D[o]
    i = int(D.argmin()); a, b = ts[max(i-1, 0)], ts[min(i+1, len(ts)-1)]
    f = np.linspace(a, b, 21); Df = np.array([val(t) for t in f]); j = Df.argmin()
    f2 = np.linspace(f[max(j-1, 0)], f[min(j+1, 20)], 11); D2 = np.array([val(t) for t in f2])
    ts = np.concatenate([ts, f, f2]); D = np.concatenate([D, Df, D2]); o = np.argsort(ts)
    return D.min(), ts[o], D[o]
