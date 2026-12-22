from experiments import *
def straight(P,x0,K,tf):
    n=K+1; a=np.linspace(0,1,n); X=np.zeros((14,n)); X[0]=x0[0]*(1-.07*a)
    for i in range(1,7): X[i]=x0[i]*(1-a)
    X[7]=1; X[:,0]=x0; U=np.zeros((3,n)); U[2]=X[0]*P.g*1.5
    return X,U,tf
g=np.random.default_rng(1)
for d in (0.,100.,200.,300.):
    P=booster();r0=np.array([d,0,800.]);v0=np.array([0,0,-90.]);x0=state(P,r0,v0)
    P.aware=True;o=search_tf(P,r0,v0,6,24,N=50,grid=37,tol=.03); S=SCvx(P); a=S.solve(x0,o); print(d,'warm',a['ok'],a['it'],round(a['fuel'],1))
    a=S.solve(x0,o,itmax=100,tol=(1e-6,1e-7));print('   warm, long run',a['it'],round(a['fuel'],1))
    for tf in (9,12,16,20):
        a=S.solve(x0,guess=straight(P,x0,30,tf),itmax=60); print('   straight',tf,a and (a['ok'],a['it'],round(a['fuel'],1),a['hist'][-1][0]))
    b=SCvx(P,K=60).solve(x0,o,itmax=60);print('   K=60',b['ok'],b['it'],round(b['fuel'],1))
