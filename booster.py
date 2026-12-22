from scvx import *
def booster():
    m0=30000.; L=41.; R=1.83
    Jt=m0*(3*R**2+L**2)/12; Jz=m0*R**2/2
    P=Vehicle(m0,25000.,0.40*845e3,845e3,1/(282*G0),G0,gs=np.radians(30),
      J=np.array([Jt,Jt,Jz]),arm=15.,tilt=np.radians(20),gimbal=np.radians(8),wmax=np.radians(10))
    P.cone=P.tilt+P.gimbal
    return P
def state(P,r,v,ax=0,ay=0,m=None):
    q=np.array([1.,np.tan(ax/2),np.tan(ay/2),0]);q/=np.linalg.norm(q)
    return np.concatenate([[P.m0 if m is None else m],r,v,q,[0,0,0]])
R0=np.array([120.,60.,800.]);V0=np.array([-12.,-4.,-90.])
