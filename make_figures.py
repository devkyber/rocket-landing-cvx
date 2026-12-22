"""Report figures. Blender renders (render.py) composited with matplotlib panels. python make_figures.py 1 2 3"""
import pickle, json, sys, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb; from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle
from matplotlib.ticker import FixedLocator
from booster import booster; from landing import *
BL,TE,OR,INK,MU,HA='#3B4CC0','#12A594','#E8590C','#1B2033','#5B6478','#D9DEE8'
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Liberation Sans'],'font.size':7,'axes.labelsize':7,'xtick.labelsize':6.5,'ytick.labelsize':6.5,'legend.fontsize':6.5,
 'text.color':INK,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,'axes.edgecolor':'#7A8397','axes.linewidth':.5,'xtick.major.width':.5,'ytick.major.width':.5,'xtick.major.size':2.2,'ytick.major.size':2.2,
 'xtick.direction':'out','ytick.direction':'out','legend.frameon':False,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.labelpad':2.2,'xtick.major.pad':2,'ytick.major.pad':2,
 'mathtext.fontset':'custom','mathtext.rm':'Liberation Sans','mathtext.it':'Liberation Sans:italic'})
W1,W2=3.5,7.16; P=booster(); GAP=LinearSegmentedColormap.from_list('gap',json.load(open('data/gapcmap.json')))
d=pickle.load(open('data/nominal.pkl','rb')); o,r,te,y,u,ref,tg,Dg=(d[k] for k in ('o','r','te','y','u','ref','tg','Dg'))
def tk(ax,x=None,y=None):
    f=lambda v:('%g'%v).replace('-','\u2212')
    if x is not None: ax.set_xticks(x,[f(v) for v in x])
    if y is not None: ax.set_yticks(y,[f(v) for v in y])
def let(f,x,y,s,c=INK): f.text(x,y,s,fontsize=8,fontweight='bold',va='top',ha='left',color=c,zorder=50)
def grid(ax,axis='y'): ax.grid(axis=axis,color='#E9ECF2',lw=.5); ax.set_axisbelow(True)
def sky(ax,png):
    im=plt.imread(png); H,W=im.shape[:2]; st=[(0,'#0B1130'),(.42,'#27346E'),(.70,'#5E5F9E'),(.86,'#C58F9A'),(1,'#F3C9A2')]; v=np.linspace(0,1,H); c=np.array([to_rgb(s[1]) for s in st]); g=np.stack([np.interp(v,[s[0] for s in st],c[:,k]) for k in range(3)],1)[:,None,:]
    a=im[...,3:]; out=im[...,:3]*a+g*(1-a); ax.imshow(np.clip(out,0,1),extent=(0,1,0,1),aspect='auto',interpolation='lanczos'); ax.axis('off'); ax.set_xlim(0,1); ax.set_ylim(0,1)
which=sys.argv[1:] or ['1','2','3']

if '1' in which:   # ------------------------------------------------ relaxation failure (single column)
    H=2.65; f=plt.figure(figsize=(W1,H)); A=f.add_axes([0,.425,.50,.575]); im=plt.imread('renders/r_cone.png'); h,w=im.shape[:2]; m=json.load(open('renders/r_cone.json')); A.imshow(im,extent=(0,w/h,0,1),interpolation='lanczos'); A.axis('off'); asp=w/h
    X=lambda k,dx=0,dy=0:(m[k][0]*asp+dx,m[k][1]+dy); kw=dict(arrowstyle='-',lw=.5,color=MU,shrinkA=0,shrinkB=0)
    A.set_xlim(.0,asp); A.set_ylim(.09,1.0)
    A.text(m['top'][0]*asp,.945,'Maximum thrust',ha='center',va='center',fontsize=6.5)
    A.text(m['top'][0]*asp-.108,.70,'Admissible',ha='center',va='center',fontsize=6,linespacing=1.05)
    A.annotate('Added by the\nrelaxation',xy=(m['disc'][0]*asp+.062,m['disc'][1]-.018),xytext=(asp*.70,.235),ha='left',va='center',fontsize=6.5,linespacing=1.05,arrowprops=kw)
    A.text(m['o'][0]*asp-.045,m['o'][1],'Zero thrust',ha='right',va='center',fontsize=6.5)
    q=pickle.load(open('data/tight0.pkl','rb')); t=q['t']+q['dt']/2; n=np.linalg.norm(q['u'],axis=1)*q['m'][:-1]/P.rho1; L=q['slack']>1e-3; te1=np.append(q['t'][:len(n)],q['tf'])
    B=f.add_axes([.61,.545,.385,.405]); B.axhspan(1,2.5,color='#E6E9F7',lw=0); B.axhspan(0,1,color='#F4F5F8',lw=0)
    i0=te1[L.sum()]; B.fill_between([0,i0],[n[L].min()]*2,1,color=OR,alpha=.28,lw=0); B.step(te1,np.append(n,n[-1]),where='post',color='#9AA3BC',lw=.6,zorder=3); B.scatter(t[~L],n[~L],s=6,color=BL,lw=0,zorder=4); B.scatter(t[L],n[L],s=6,color=OR,lw=0,zorder=4)
    B.set_xlim(0,11.2); B.set_ylim(0,2.75); tk(B,[0,5,10],[0,1,2]); B.set_xlabel('Time (s)'); B.set_ylabel('Thrust / minimum thrust'); B.text(3.1,1.75,'Admissible',ha='center',va='center',fontsize=6.5); B.text(3.1,.45,'Slack, below\nminimum thrust',ha='center',va='center',fontsize=6.5,linespacing=1.05); B.text(8.95,2.2,'Tight',ha='center',va='center',fontsize=6.5)
    E,S=pickle.load(open('data/slackmap.pkl','rb')); N=100; Z=np.array([np.where(s[1]>1e-3,100*(1-s[0]),np.nan) if s is not None else np.full(N,np.nan) for s in S]); bang=np.array([s[0]>1.7 for s in S])
    C=f.add_axes([.115,.115,.755,.265]); C.set_facecolor('#E6E9F7'); T=np.linspace(0,11.2,N+1); Eb=np.append(E-.5,E[-1]+.5); cm=LinearSegmentedColormap.from_list('o',['#FBC59B','#F28A3F','#D9480F','#8F2A08'])
    C.pcolormesh(T,Eb,np.where(bang,1.,np.nan),cmap=LinearSegmentedColormap.from_list('b',['#B9C2EA']*2),rasterized=True); pc=C.pcolormesh(T,Eb,Z,cmap=cm,vmin=0,vmax=12,rasterized=True)
    C.set_xlim(0,11.2); C.set_ylim(0,100); tk(C,[0,2,4,6,8,10],[0,50,100]); C.set_xlabel('Time (s)'); C.set_ylabel('Lateral offset (m)')
    C.text(2.95,22,'54 slack nodes',ha='center',va='center',color='white',fontsize=6.5,fontweight='bold'); C.annotate('One slack node',xy=(3.25,72),xytext=(1.5,72),ha='center',va='center',fontsize=6.5,arrowprops=kw); C.text(8.6,50,'Maximum\nthrust',ha='center',va='center',fontsize=6.5,linespacing=1.05)
    K=f.add_axes([.892,.115,.018,.265]); cb=f.colorbar(pc,cax=K); cb.outline.set_visible(False); cb.set_ticks([0,6,12]); cb.ax.tick_params(length=1.5); cb.set_label('Thrust deficit (%)',labelpad=2)
    let(f,.0,.995,'a'); let(f,.505,.995,'b'); let(f,.0,.42,'c'); f.savefig('figures/fig1.pdf',dpi=600); f.savefig('figures/fig1.png',dpi=300)

if '2' in which:   # ------------------------------------------------ landing + ensemble (double column)
    H=2.45; f=plt.figure(figsize=(W2,H)); wa=H*1200/2000/W2; A=f.add_axes([0,0,wa,1]); sky(A,'renders/r_nominal_d.png'); m=json.load(open('renders/r_nominal.json')); 
    alt=[y[3,int(np.argmin(abs(te-t)))] for t,_ in m['lab']]
    for i,((t,(px,py)),a) in enumerate(zip(m['lab'],alt)):
        A.text(px-.08,py+(.035 if i==len(alt)-1 else 0),('%.1f s'%t if i else '0 s'),color=('white' if i<len(alt)-1 else INK),fontsize=6.5,ha='right',va='center')
    A.text(m['lab'][0][1][0]+.06,m['lab'][0][1][1],'800 m',color='white',fontsize=6.5,ha='left',va='center')
    A.plot([.735,.80],[.52,.52],color='#93A5FF',lw=1.6,solid_capstyle='round'); A.text(.82,.52,'6-DoF',color='white',fontsize=6.5,va='center'); A.plot([.735,.80],[.475,.475],color='#4FE0CB',lw=1.3,ls=(0,(1.6,1.1))); A.text(.82,.475,'3-DoF',color='white',fontsize=6.5,va='center')
    xb=wa+.066; wb=1-2*wa-.062-.066-.03; hh=.225; gp=.085; y0=.115; rows=[y0+2*(hh+gp),y0+hh+gp-.02+.0,y0]; T=[f.add_axes([xb,yy,wb,hh]) for yy in rows]
    nu=np.linalg.norm(u,axis=0); n3=np.linalg.norm(o['u'],axis=1)*o['m'][:-1]/P.rho2; b=T[0]; b.axhspan(0,.4,color='#F1F3F8',lw=0); b.fill_between(te,.4,nu/P.rho2,color=BL,alpha=.14,lw=0); b.step(np.append(o['t'],o['tf']),np.append(n3,n3[-1]),where='post',color=TE,ls=(0,(2.4,1.3)),lw=1); b.plot(te,nu/P.rho2,color=BL,lw=1.2)
    b.set_xlim(0,12); b.set_ylim(0,1.12); tk(b,[0,4,8,12],[0,.5,1]); b.set_xticklabels([]); b.set_ylabel('Thrust /\nmaximum',linespacing=1); b.text(.25,.2,'Below minimum thrust',va='center',fontsize=6.5,color=MU)
    de=np.degrees; tl=de(np.arccos(np.clip(1-2*(y[8]**2+y[9]**2),-1,1)))/20; gm=de(np.arccos(np.clip(u[2]/nu,-1,1)))/8; wr=de(np.linalg.norm(y[11:14],axis=0))/10; c=T[1]
    for v,k in ((wr,'#A7AFC1'),(gm,'#E9A23B'),(tl,BL)): c.fill_between(te,0,v,color=k,alpha=.13,lw=0); c.plot(te,v,color=k,lw=1.1)
    c.axhline(1,color=MU,lw=.6,ls=(0,(2,1.5))); c.set_xlim(0,12); c.set_ylim(0,1.12); tk(c,[0,4,8,12],[0,.5,1]); c.set_xlabel('Time (s)',labelpad=1); c.set_ylabel('Fraction\nof limit',linespacing=1); c.text(.25,1.0,'Limit',va='center',fontsize=6.5,bbox=dict(fc='w',ec='none',pad=.8))
    c.legend([plt.Line2D([],[],color=k,lw=1.4) for k in (BL,'#E9A23B','#A7AFC1')],['Tilt','Gimbal','Body rate'],loc='lower right',bbox_to_anchor=(1.01,.60),ncol=3,handlelength=.9,columnspacing=.8,handletextpad=.35,borderaxespad=0)
    e=T[2]; h=np.abs(r['hist'][:,2]-ref); it=np.arange(1,len(h)+1); e.set_position([xb,y0-.0,wb,hh-.045]); e.vlines(it,.5,h,color=BL,alpha=.25,lw=3.2); e.semilogy(it,h,'-',lw=.8,color=BL); e.scatter(it,h,s=12,color=BL,ec='w',lw=.5,zorder=5); e.set_ylim(.5,20); e.set_xlim(.5,7.5); e.minorticks_off(); e.set_yticks([1,10],['1','10']); tk(e,range(1,8)); e.set_xlabel('SCvx iteration',labelpad=1); e.set_ylabel('Fuel error\n(kg)',linespacing=1)
    xa=1-wa-.062; D=f.add_axes([xa,0,wa,1]); sky(D,'renders/r_ensemble_d.png'); G=np.array([z['gap'] for z in pickle.load(open('data/mc.pkl','rb'))]); D.text(.5,.968,'300 landings',color='white',fontsize=6.5,ha='center',va='center')
    K=f.add_axes([xa+wa+.012,.16,.011,.68]); sm=plt.cm.ScalarMappable(plt.Normalize(0,20),GAP); cb=f.colorbar(sm,cax=K,extend='max',extendfrac=.03); cb.outline.set_visible(False); cb.set_ticks([0,5,10,15,20]); cb.ax.tick_params(length=1.5); cb.set_label('Optimality gap (%)',labelpad=2)
    let(f,.008,.985,'a','w'); let(f,wa+.012,.995,'b'); let(f,wa+.012,rows[1]+hh+.045,'c'); let(f,wa+.012,rows[2]+hh+.005,'d'); let(f,xa+.008,.985,'e','w'); f.savefig('figures/fig2.pdf',dpi=600); f.savefig('figures/fig2.png',dpi=300)

if '3' in which:   # ------------------------------------------------ bound and gap (double column)
    from scipy.interpolate import RegularGridInterpolator, PchipInterpolator
    H=1.48; f=plt.figure(figsize=(W2,H)); yb,hb=.225,.655; A=f.add_axes([.058,yb,.205,hb]); lo=2060; yy=np.linspace(0,1,200)[:,None]; im=A.imshow(np.repeat(yy,2,1),extent=(tg[0],14,lo,2300),origin='lower',aspect='auto',cmap=LinearSegmentedColormap.from_list('t',['#D3EFEB','#5CC4B7']),vmin=0,vmax=.75)
    im.set_clip_path(Polygon(np.r_[np.c_[tg,Dg],[[14,lo],[tg[0],lo]]],transform=A.transData)); A.plot(tg,Dg,color=TE,lw=1.4); A.scatter([r['tf']],[r['fuel']],s=20,color=BL,ec='w',lw=.7,zorder=6); A.set_xlim(tg[0],14); A.set_ylim(lo,2300); tk(A,[12,13,14],[2100,2200,2300]); A.set_xlabel('Flight time (s)'); A.set_ylabel('Fuel (kg)')
    A.text(12.65,2100,'No feasible landing',ha='center',va='center',fontsize=6.5); A.annotate('6-DoF landing, 0.85%\nabove the bound',xy=(r['tf'],r['fuel']+5),xytext=(11.75,2262),ha='left',va='center',fontsize=6.5,linespacing=1.05,arrowprops=dict(arrowstyle='-',lw=.5,color=MU,shrinkA=0,shrinkB=1)); A.text(12.62,2185,'Lower bound',ha='center',va='center',fontsize=6.5)
    R=[z for z in pickle.load(open('data/sweep.pkl','rb')) if z['status']=='ok']+[z for z in pickle.load(open('data/gapmap.pkl','rb')) if z['status']=='ok']; Q={}
    for z in R: Q.setdefault(z.get('wlim',z.get('w')) if 'wlim' in z else z['w'],{})[float(z['d'])]=(z['gap'],max(z['gap'],z['gap0']))
    ws=sorted(Q); dd=np.linspace(0,400,161); ok=[w for w in ws if max(Q[w])>=400 and w>=3]; print('rates',ok)
    M=[np.array([PchipInterpolator(sorted(Q[w]),[Q[w][k][j] for k in sorted(Q[w])])(dd) for w in ok]) for j in (0,1)]; wf=np.geomspace(ok[0],ok[-1],120)
    F=[np.maximum(PchipInterpolator(np.log(ok),m,axis=0)(np.log(wf)),0) for m in M]; vm=30
    ax=[f.add_axes([.323,yb,.155,hb]),f.add_axes([.488,yb,.155,hb])]
    for a,Z,s in zip(ax,(F[1],F[0]),('Constant cone','Time-varying cone')):
        cf=a.contourf(dd,wf,Z,levels=np.linspace(0,vm,61),cmap=GAP,extend='max'); cf.set_edgecolor('face'); cf.set_rasterized(True); cs=a.contour(dd,wf,Z,levels=[1,5,10,15,20,25],colors='w',linewidths=.6); a.clabel(cs,fmt=lambda v:'%g%%'%v,fontsize=5.5,inline_spacing=2); a.set_yscale('log'); a.minorticks_off(); a.set_yticks([5,10,20],['5','10','20'] if a is ax[0] else ['']*3); a.tick_params(axis='y',length=2.2 if a is ax[0] else 0); tk(a,[0,200] if a is ax[0] else [0,200,400]); a.set_xlabel('Lateral offset (m)'); a.set_title(s,fontsize=6.5,pad=2.5)
        for sp in a.spines.values(): sp.set_visible(False)
    ax[0].set_ylabel('Body-rate limit (\u00b0/s)')
    R=[z for z in pickle.load(open('data/mc.pkl','rb')) if z['status']=='ok']; x=np.array([np.linalg.norm(z['r0'][:2]+z['v0'][:2]*z['tf']/2) for z in R]); g=np.array([z['gap'] for z in R]); med=np.median(g)
    C=f.add_axes([.713,yb,.205,hb]); grid(C); C.axhline(med,color=INK,lw=.6,ls=(0,(2.5,1.5)),zorder=2); C.scatter(x,g,s=7,c=g,cmap=GAP,vmin=0,vmax=20,lw=.25,ec='w',zorder=3); C.set_xlim(0,300); C.set_ylim(0,24); tk(C,[0,100,200,300],[0,10,20]); C.set_xlabel('Effective divert distance (m)'); C.set_ylabel('Optimality gap (%)'); C.text(296,med-.7,'Median 4.6%',va='top',ha='right',fontsize=6.5)
    Hh=f.add_axes([.925,yb,.072,hb]); bins=np.arange(0,24.1,1); c,_=np.histogram(g,bins); Hh.barh(bins[:-1]+.5,c,height=.8,color=GAP(np.clip((bins[:-1]+.5)/20,0,1)),lw=0); Hh.set_ylim(0,24); Hh.axis('off'); Hh.axhline(med,color=INK,lw=.6,ls=(0,(2.5,1.5)))
    let(f,.0,.995,'a'); let(f,.283,.995,'b'); let(f,.668,.995,'c'); f.savefig('figures/fig3.pdf',dpi=600); f.savefig('figures/fig3.png',dpi=300)
