"""SI figure: direct numerical test of Theorem 1."""
import re; src=open('make_figures.py').read(); exec(src[:src.index("which=sys.argv")])
f=plt.figure(figsize=(6.4,2.0))
for j,(e,ttl) in enumerate(((0.,'Zero offset: case (b)'),(80.,'80 m offset: case (a)'))):
    o=solve_lcvx(P,np.array([e,0,800.]),np.array([0,0,-90.]),11.2,100); p=o['p']; t=o['t']; L=o['slack']>1e-3; h=p[:,0]
    a=f.add_axes([.075+.5*j,.2,.415,.68]); a.axhline(0,color=MU,lw=.5); a.plot(t,p[:,2],color=TE,lw=1.2,label='Vertical part'); g=20 if j else 1; a.plot(t,g*h,color=BL,lw=1.2,label='Horizontal part'); a.scatter(t[L],p[L,2],s=7,color=OR,lw=0,zorder=5,label='Slack node'); 
    if j: a.scatter(t[L],h[L],s=7,color=OR,lw=0,zorder=5)
    a.set_xlim(0,11.2); a.set_xlabel('Time (s)'); a.set_ylabel('Primer vector')
    if j: a.text(10.6,4.35,'Horizontal part \u00d7 20',ha='right',va='center',fontsize=6.5) if 0 else a.text(11.1,1.75,'\u00d7 20',ha='right',va='center',fontsize=6.5); a.set_title(ttl,fontsize=7,pad=3); let(f,.0+.5*j,.99,'ab'[j]); 
    if not j: a.legend(loc='upper left',handlelength=1.4)
    k=np.where(L)[0]; print(e,L.sum(),'k',k[[0,-1]],'p3 max over slack',p[L,2].max(),'|ph| at slack',np.abs(h[L]).max(),'|ph| neighbours',np.abs(h[max(k[-1]-1,0):k[-1]+2]),'non-slack p3<=-1e-6 (if ph=0):',((~L)&(p[:,2]<-1e-6)).sum(), 'p scale',np.abs(p).max())
f.savefig('figures/theorem1_test.pdf',dpi=600); f.savefig('figures/theorem1_test.png',dpi=200)
