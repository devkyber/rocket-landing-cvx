from experiments import *
P=booster(); out=[]
for N in (25,50,100,200):
    for e in (0.,.1,1.,5.,20.):
        o=solve_lcvx(P,np.array([e,0,800.]),np.array([0,0,-90.]),11.2,N)
        if o is None: print(N,e,None); continue
        n=np.linalg.norm(o['u'],axis=1)*o['m'][:-1]; ph=np.linalg.norm(o['p'][:,:2],axis=1)
        L=o['slack']>1e-3
        pred=(ph<1e-6)&(o['p'][:,2]<0)
        out.append((N,e,L.sum(),pred.sum(),(L!=pred).sum(),n.min()/P.rho1,o['fuel'])); print(*[round(float(x),4) for x in out[-1]],'gs active',(np.abs(o['gs'])>1e-6).sum())
        if N==50 and e in(0.,5.): pickle.dump(o,open('data/tight%d.pkl'%e,'wb'))
c=np.cos(np.radians(27)); T=3100*6*c
M=Vehicle(1905,1505,.3*T,.8*T,1/(225*G0*c),3.7114); r=np.array([2000.,0,1500]);v=np.array([100.,0,-75])
for nm,gs,tf,kw in (('no surface',0,72,dict(glideslope=False)),('surface',0,75,{}),('4deg',4,81,{})):
    M.gs=np.radians(gs); o=solve_lcvx(M,r,v,tf,tf,**kw)
    b=max(maximise_bound(M,r,v,tf,o['y'],M=720)[0],0); F=M.m0*(1-np.exp(-M.alpha*b))
    al=np.sum(o['p']*o['u'],1)/np.linalg.norm(o['p'],axis=1)/np.linalg.norm(o['u'],axis=1)
    print(nm,tf,'fuel',o['fuel'],'loose',(o['slack']>1e-3).sum(),'align deg',np.degrees(np.arccos(min(1,al.min()))),'dual',F,'ms',o['solve']*1e3,'slackmax',o['slack'].max())
# nominal booster case
d=run(P,R0,V0,state(P,R0,V0)); print({k:(round(float(x),4) if k!='status' else x) for k,x in d.items()})
