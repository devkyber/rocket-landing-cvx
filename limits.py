"""Worst-case use of every constraint of (P6) along a simulated trajectory."""
import numpy as np
def viol(P, y, u):
    n = np.linalg.norm(u, axis=0); w = np.linalg.norm(y[11:14], axis=0); k = y[3] > .5
    til = np.degrees(np.arccos(np.clip(1-2*(y[8]**2+y[9]**2), -1, 1))).max()
    gim = np.degrees(np.arccos(np.clip(u[2]/n, -1, 1))).max()
    return dict(Tmin=n.min()/P.rho1, Tmax=n.max()/P.rho2, tilt=til, gim=gim, w=np.degrees(w.max()),
                gs=np.degrees(np.arctan2(y[3, k], np.linalg.norm(y[1:3, k], axis=0))).min())
