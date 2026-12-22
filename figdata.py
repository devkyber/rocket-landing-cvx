"""Extra data for the figures: Monte Carlo paths (same seeds as mc.pkl), slack map, gap map."""
from experiments import *
def path(seed):
    g=np.random.default_rng(seed); P=booster(); P.m0*=1+g.uniform(-.03,.03); P.J=P.J*P.m0/30000
    r0=np.array([g.uniform(-150,150),g.uniform(-150,150),800+g.uniform(-50,50)]); v0=np.array([g.uniform(-10,10),g.uniform(-10,10),-90+g.uniform(-5,5)])
    ax,ay=np.radians(g.uniform(-5,5,2)); x0=state(P,r0,v0,ax,ay); q=x0[7:11]; P.tilt0=np.arccos(1-2*(q[1]**2+q[2]**2)); P.aware=True
    o=search_tf(P,r0,v0,6,24,N=50,grid=37,tol=.03); r=SCvx(P).solve(x0,o); te,y,u=propagate(P,x0,r['U'],r['tf'])
    k=np.linspace(0,len(te)-1,80).astype(int); return dict(seed=seed,fuel=r['fuel'],r=y[1:4,k].astype(np.float32),T=np.linalg.norm(u[:,k],axis=0)/P.rho2)
def slackrow(e):
    P=booster(); o=solve_lcvx(P,np.array([e,0,800.]),np.array([0,0,-90.]),11.2,100)
    return None if o is None else (np.linalg.norm(o['u'],axis=1)*o['m'][:-1]/P.rho1, o['slack'])
def cell(a):
    try: q=sweep(a); return dict(w=a[0],d=a[1],**{k:q.get(k,np.nan) for k in ('gap','gap0','fuel','lb')},status=q['status'])
    except Exception as ex: return dict(w=a[0],d=a[1],gap=np.nan,gap0=np.nan,status=str(ex))
if __name__=='__main__':
    t=time.time(); w=sys.argv[1]
    with Pool(1 if w=='gap' else 1) as p:
        if w=='slack': pickle.dump((np.arange(0,100.1,1.),p.map(slackrow,np.arange(0,100.1,1.))),open('data/slackmap.pkl','wb'))
        if w=='mc':
            M=[]
            for m in p.imap_unordered(path,range(300)): M.append(m); (len(M)%50==0) and print('mc',len(M),time.time()-t,flush=True)
            pickle.dump(M,open('data/mcpaths.pkl','wb'))
        if w=='gap':
            G=[]
            for q in p.imap_unordered(cell,[(w,d) for w in (3,4,6,8,12,15) for d in np.arange(0,401,50.)]): G.append(q); print(q['w'],q['d'],q['gap'],q['status'],round(time.time()-t),flush=True); pickle.dump(G,open('data/gapmap.pkl','wb'))
    print('done',time.time()-t,flush=True)
