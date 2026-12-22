"""Landing of Fig. 2 and lower-bound curve of Fig. 3(a). Writes data/nominal.pkl."""
import pickle
from booster import *
P = booster(); x0 = state(P, R0, V0); P.aware = True
o = search_tf(P, R0, V0, 6, 24, N=50, grid=37, tol=.03); S = SCvx(P); r = S.solve(x0, o); te, y, u = propagate(P, x0, r['U'], r['tf'])
lb, ts, D = certificate(P, R0, V0, r['fuel'], o['y'], o['tf']); ref = S.solve(x0, o, itmax=120, tol=(1e-6, 1e-8))['fuel']
tg = np.linspace(11.12, 14, 40); Dg = []; Y = o['y']
for t in tg:
    b = max((maximise_bound(P, R0, V0, t, q) for q in (o['y'], Y)), key=lambda q: q[0]); Y = b[1]; Dg.append(P.m0*(1-np.exp(-P.alpha*b[0])))
pickle.dump(dict(o=o, r=r, te=te, y=y, u=u, lb=lb, ts=ts, D=D, ref=ref, tg=tg, Dg=np.array(Dg)), open('data/nominal.pkl', 'wb'))
print('fuel %.1f kg, bound %.1f kg, gap %.2f %%' % (r['fuel'], lb, 100*(r['fuel']/lb-1)))
