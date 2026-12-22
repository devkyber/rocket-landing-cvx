"""Independent checks of the theorem and the dynamics (no reuse of derived formulas)."""
from experiments import *
P=booster(); x0=state(P,R0,V0); P.aware=True
o=search_tf(P,R0,V0,6,24,N=50,grid=37,tol=.03); r=SCvx(P).solve(x0,o); te,y,u=propagate(P,x0,r['U'],r['tf'],n=6000)
T=np.linalg.norm(u,axis=0); J=np.trapezoid(T/y[0],te); print('J int |T|/m',J,' fuel check',P.m0*(1-np.exp(-P.alpha*J)),r['fuel'])
g=np.random.default_rng(0); worst=1e9; tf=r['tf']
yy=maximise_bound(P,R0,V0,tf,o['y'])[1]
for i in range(20000):
    s=10**g.uniform(-3,1); q=yy+s*np.abs(yy).max()*g.normal(size=yy.size)*np.r_[np.full(3,.05),np.ones(3)*.3,np.full(yy.size-6,.1)]
    worst=min(worst,J-dual_bound(P,R0,V0,tf,q))
print('min slack J-D over 20000 random multipliers',worst,' (must be >=0)')
for M in (300,600,1200,4800): print('quadrature M',M,P.m0*(1-np.exp(-P.alpha*dual_bound(P,R0,V0,tf,yy,M=M))))
# Lemma 1 along the simulated flight
C=dcm(y[7:11]); Ti=np.einsum('ijn,jn->in',C,u); ang=np.arccos(Ti[2]/T); print('cone margin deg',np.degrees((P.cone_at(te,tf)-ang).min()))
# dynamics: Newton-Euler checked in the inertial frame by finite differences
h=1e-6; g_=np.random.default_rng(1); e=[]
for _ in range(200):
    q=g_.normal(size=4); q/=np.linalg.norm(q); w=g_.normal(size=3)*.2; Tb=g_.normal(size=3)*3e5
    x=np.concatenate([[28000.],g_.normal(size=6)*50,q,w]); f=f6(P,x[:,None],Tb[:,None])[:,0]
    C0=dcm(q); C1=dcm(q+h*f[7:11]); wx=np.array([[0,-w[2],w[1]],[w[2],0,-w[0]],[-w[1],w[0],0]])
    a=np.abs((C1-C0)/h-C0@wx).max()
    L0=C0@(P.J*w); L1=C1@(P.J*(w+h*f[11:14])); tau=C0@np.cross([0,0,-P.arm],Tb); b=np.abs((L1-L0)/h-tau).max()/np.abs(tau).max(); e.append((a,b))
print('max attitude-kinematics err, rel. angular-momentum err',np.max(e,0), 'quat norm drift',abs(np.linalg.norm(y[7:11],axis=0)-1).max())
R=pickle.load(open('data/mc.pkl','rb')); print('MC all lb<=fuel',all(q['lb']<=q['fuel'] for q in R), 'max limit use',max(q['Tmax'] for q in R),min(q['Tmin'] for q in R),max(q['tilt'] for q in R),max(q['gim'] for q in R),max(q['w'] for q in R),min(q['gs'] for q in R))
