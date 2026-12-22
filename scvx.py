"""6-DoF successive convexification with penalised trust region and virtual control."""
from landing import *

def dcm(q):   # body -> inertial, q=(w,x,y,z), batched
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                     [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                     [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])

def f6(P, x, u):
    """x=(m,r,v,q,w) shape (14,...), u=T_B shape (3,...)."""
    m, v, q, w = x[0], x[4:7], x[7:11], x[11:14]
    d = np.zeros_like(x); C = dcm(q)
    d[0] = -P.alpha*np.sqrt(u[0]**2+u[1]**2+u[2]**2)
    d[1:4] = v
    d[4:7] = np.einsum('ij...,j...->i...', C, u)/m
    d[6] = d[6]-P.g
    a, b, c = w
    d[7] = .5*(-a*q[1]-b*q[2]-c*q[3]); d[8] = .5*(a*q[0]+c*q[2]-b*q[3])
    d[9] = .5*(b*q[0]-c*q[1]+a*q[3]);  d[10] = .5*(c*q[0]+b*q[1]-a*q[2])
    Jx, Jy, Jz = P.J; l = P.arm                       # r_T=(0,0,-l)
    d[11] = (l*u[1]-(Jz-Jy)*b*c)/Jx
    d[12] = (-l*u[0]-(Jx-Jz)*a*c)/Jy
    d[13] = -(Jy-Jx)*a*b/Jz
    return d

def jac(P, x, u):                                     # complex step, exact to round-off
    n = x.shape[1]; h = 1e-30
    X = np.repeat(np.vstack([x, u])[:, None, :], 17, 1).astype(complex)
    X[np.arange(17), np.arange(17)] += 1j*h
    F = f6(P, X[:14], X[14:]).imag/h                  # (14,17,n)
    return F[:, :14], F[:, 14:]

def discretise(P, X, U, tf, sub=8):
    """First-order-hold discretisation in normalised time, exact sensitivities by RK4."""
    K = X.shape[1]-1; dt = 1/K; h = dt/sub
    x = X[:, :-1].copy(); I = np.repeat(np.eye(14)[:, :, None], K, 2)
    Z = np.zeros((14, 14+3+3+1, K)); Z[:, :14] = I
    def rhs(tau, x, Z):
        lb = tau/dt; u = (1-lb)*U[:, :-1]+lb*U[:, 1:]
        f = f6(P, x, u); A, B = jac(P, x, u)
        dZ = tf*np.einsum('ijk,jlk->ilk', A, Z)
        dZ[:, 14:17] += tf*(1-lb)*B; dZ[:, 17:20] += tf*lb*B; dZ[:, 20] += f
        return tf*f, dZ
    for i in range(sub):
        t = i*h
        k1 = rhs(t, x, Z); k2 = rhs(t+h/2, x+h/2*k1[0], Z+h/2*k1[1])
        k3 = rhs(t+h/2, x+h/2*k2[0], Z+h/2*k2[1]); k4 = rhs(t+h, x+h*k3[0], Z+h*k3[1])
        x = x+h/6*(k1[0]+2*k2[0]+2*k3[0]+k4[0]); Z = Z+h/6*(k1[1]+2*k2[1]+2*k3[1]+k4[1])
    return x, Z

class SCvx:
    def __init__(s, P, K=30, wnu=1e3, wtr=0.02, margin=0.01, tmargin=0.03, wu=0.5):
        s.P, s.K = P, K; L, V = 500., 50.
        s.Sx = np.array([P.m0]+[L]*3+[V]*3+[1]*4+[.3]*3); s.Su = P.rho2; s.St = 10.
        n = K+1
        s.x = cp.Variable((14, n)); s.u = cp.Variable((3, n)); s.t = cp.Variable()
        s.nu = cp.Variable((14, K)); s.dl = cp.Variable(n, nonneg=True); s.dt = cp.Variable(nonneg=True)
        s.A = [cp.Parameter((14, 14)) for _ in range(K)]
        s.Bm = [cp.Parameter((14, 3)) for _ in range(K)]
        s.Bp = [cp.Parameter((14, 3)) for _ in range(K)]
        s.S = cp.Parameter((14, K)); s.c = cp.Parameter((14, K))
        s.xb = cp.Parameter((14, n)); s.ub = cp.Parameter((3, n)); s.tb = cp.Parameter()
        s.uh = cp.Parameter((3, n)); s.x0 = cp.Parameter(14)
        s.kw = cp.Parameter(nonneg=True)             # mid-interval body-rate prediction
        s.wtr = cp.Parameter(nonneg=True, value=wtr)
        x, u = s.x, s.u; c = [x[:, 0] == s.x0]
        xN = np.zeros(14); xN[7] = 1; c += [x[1:, K] == xN[1:], x[0, K] >= P.mdry/P.m0]
        for k in range(K):
            c.append(x[:, k+1] == s.A[k]@x[:, k]+s.Bm[k]@u[:, k]+s.Bp[k]@u[:, k+1]
                     + s.S[:, k]*s.t+s.c[:, k]+s.nu[:, k])
        nu = cp.norm(u, axis=0)
        c += [nu <= 1, cp.sum(cp.multiply(s.uh, u), axis=0) >= (1+margin)*P.rho1/P.rho2,
              u[2] >= np.cos(P.gimbal)*nu,
              cp.norm(x[8:10], axis=0) <= np.sqrt((1-np.cos((1-tmargin)*P.tilt))/2),
              cp.norm(x[11:14], axis=0) <= (1-tmargin)*P.wmax/s.Sx[11],
              cp.norm(x[11:13, :-1]
                      + s.kw*cp.vstack([3*u[1, :-1]+u[1, 1:], -3*u[0, :-1]-u[0, 1:]]), axis=0) <= (1-tmargin)*P.wmax/s.Sx[11],
              x[3, 1:] >= np.tan(P.gs)*cp.norm(x[1:3, 1:], axis=0), s.t >= .3]
        c += [cp.norm(cp.vstack([x-s.xb, u-s.ub]), axis=0) <= s.dl, cp.abs(s.t-s.tb) <= s.dt]
        s.pb = cp.Problem(cp.Minimize(-20*x[0, K]+wnu*cp.sum(cp.abs(s.nu))
                                      + wu*cp.sum_squares(cp.diff(u[:2], axis=1))   # no gimbal chatter
                                      + s.wtr*(cp.sum_squares(s.dl)+cp.square(s.dt))), c)

    def guess(s, x0, o3):
        """Initial iterate from the 3-DoF LCvx solution (attitude along the thrust)."""
        P, n = s.P, s.K+1; ti = np.linspace(0, o3['tf'], n); T3 = np.linspace(0, o3['tf'], o3['N']+1)
        X = np.zeros((14, n)); X[0] = np.interp(ti, T3, o3['m'])
        for i in range(3):
            X[1+i] = np.interp(ti, T3, o3['r'][:, i]); X[4+i] = np.interp(ti, T3, o3['v'][:, i])
        us = np.array([np.interp(ti, o3['t']+o3['dt']/2, o3['u'][:, i]) for i in range(3)])
        d = us/np.linalg.norm(us, axis=0); ax = np.array([-d[1], d[0], 0*d[0]]); an = np.arccos(np.clip(d[2], -1, 1))
        an2 = np.minimum(an, .9*P.tilt); q = np.zeros((4, n)); q[0] = np.cos(an2/2)
        q[1:] = np.sin(an2/2)*ax/np.maximum(np.linalg.norm(ax, axis=0), 1e-9)
        X[7:11] = q; X[:, 0] = x0; X[7:11, -1] = [1, 0, 0, 0]
        U = np.zeros((3, n)); U[2] = np.linalg.norm(us, axis=0)*X[0]
        return X, U, o3['tf']

    def solve(s, x0, o3=None, guess=None, itmax=40, tol=(1e-6, 2e-5), verbose=False):
        P = s.P; X, U, tf = guess if guess is not None else s.guess(x0, o3)
        Sx = s.Sx; hist = []; s.x0.value = x0/Sx; ts = 0; t0 = time.time()
        iD = (1/Sx)[:, None]
        for it in range(itmax):
            xe, Z = discretise(P, X, U, tf)
            K = s.K; xs = np.zeros((14, K))
            for k in range(K):
                A, Bm, Bp, S = Z[:, :14, k], Z[:, 14:17, k], Z[:, 17:20, k], Z[:, 20, k]
                s.A[k].value = A*iD*Sx; s.Bm[k].value = Bm*iD*s.Su; s.Bp[k].value = Bp*iD*s.Su
                xs[:, k] = xe[:, k]-A@X[:, k]-Bm@U[:, k]-Bp@U[:, k+1]-S*tf
            s.S.value = Z[:, 20]*iD*s.St; s.c.value = xs*iD
            s.xb.value = X*iD; s.ub.value = U/s.Su; s.tb.value = tf/s.St
            s.kw.value = tf/K/8*P.arm*s.Su/P.J[0]/Sx[11]
            s.uh.value = U/np.linalg.norm(U, axis=0)
            try: s.pb.solve(solver=cp.CLARABEL)
            except cp.SolverError: return None
            if s.pb.status not in ('optimal', 'optimal_inaccurate'): return None
            ts += s.pb.solver_stats.solve_time
            X = s.x.value*Sx[:, None]; U = s.u.value*s.Su; tf = float(s.t.value)*s.St
            vc = np.abs(s.nu.value).sum(); tr = max(s.dl.value.max(), s.dt.value)
            hist.append((vc, tr, P.m0-X[0, -1], tf))
            if verbose: print(it, 'vc %.1e tr %.1e fuel %.2f tf %.3f'%hist[-1])
            # stop: dynamics satisfied and fuel stationary over two iterations
            done = len(hist) > 2 and vc < tol[0] and max(abs(hist[-1][2]-hist[-2][2]), abs(hist[-2][2]-hist[-3][2])) < tol[1]*P.m0
            if done: break
        return dict(X=X, U=U, tf=tf, hist=np.array(hist), it=it+1, ok=done,
                    fuel=x0[0]-X[0, -1], tsolve=ts, twall=time.time()-t0)

def propagate(P, x0, U, tf, n=400):
    """Single-shot integration of the nonlinear dynamics with the FOH control."""
    K = U.shape[1]-1; tk = np.linspace(0, tf, K+1)
    u = lambda t: np.array([np.interp(t, tk, U[i]) for i in range(3)])
    te = np.linspace(0, tf, n+1)
    y = [x0[:, None]]; x = x0
    for k in range(K):                                  # restart at control kinks
        m = max(n//K, 2); t = np.linspace(tk[k], tk[k+1], m+1)
        s = solve_ivp(lambda t, x: f6(P, x, u(t)), (tk[k], tk[k+1]), x, t_eval=t, rtol=1e-10, atol=1e-10)
        x = s.y[:, -1]; y.append(s.y[:, 1:])
    te = np.concatenate([[0]]+[np.linspace(tk[k], tk[k+1], m+1)[1:] for k in range(K)])
    return te, np.hstack(y), np.array([u(t) for t in te]).T
