"""Blender (bpy) renders of the solver output. python render.py nominal|ensemble|cone [samples]"""
import bpy, sys, pickle, json, numpy as np
from mathutils import Vector, Matrix, Quaternion
from bpy_extras.object_utils import world_to_camera_view
what=sys.argv[1]; SPP=int(sys.argv[2]) if len(sys.argv)>2 else 48; RES=float(sys.argv[3]) if len(sys.argv)>3 else 1
hexc=lambda h:tuple(((int(h[i:i+2],16)/255+.055)/1.055)**2.4 if int(h[i:i+2],16)>10 else int(h[i:i+2],16)/255/12.92 for i in (1,3,5))+(1,)
BL,TE,OR='#3B4CC0','#12A594','#E8590C'; DARK='dark' in sys.argv; LB,LT=('#93A5FF','#4FE0CB') if DARK else (BL,TE)
bpy.ops.wm.read_factory_settings(use_empty=True); sc=bpy.context.scene
sc.render.engine='CYCLES'; cy=sc.cycles; cy.device='CPU'; cy.samples=SPP; cy.use_denoising=True; cy.transparent_max_bounces=64; cy.max_bounces=6; sc.render.threads_mode='FIXED'; sc.render.threads=2
sc.render.film_transparent=True; sc.view_settings.view_transform='Standard'; sc.render.image_settings.file_format='PNG'; sc.render.image_settings.color_mode='RGBA'
w=bpy.data.worlds.new('w'); sc.world=w; w.use_nodes=True; w.node_tree.nodes['Background'].inputs[0].default_value=(.86,.92,1,1); w.node_tree.nodes['Background'].inputs[1].default_value=(.42 if what!='cone' else .5)
def mat(name,col,rough=.45,metal=0,emit=0,alpha=1,coat=0):
    m=bpy.data.materials.new(name); m.use_nodes=True; b=m.node_tree.nodes['Principled BSDF']; c=hexc(col) if isinstance(col,str) else col
    b.inputs['Base Color'].default_value=c; b.inputs['Roughness'].default_value=rough; b.inputs['Metallic'].default_value=metal; b.inputs['Alpha'].default_value=alpha
    if emit: b.inputs['Emission Color'].default_value=c; b.inputs['Emission Strength'].default_value=emit
    if coat: b.inputs['Coat Weight'].default_value=coat
    return m
def link(o,m=None,parent=None):
    if o.name not in sc.collection.objects: sc.collection.objects.link(o)
    if m: o.data.materials.append(m)
    if parent: o.parent=parent
    return o
def lathe(prof,m,parent=None,n=64,a0=0,a1=2*np.pi,smooth=True,name='l'):
    closed=abs(a1-a0-2*np.pi)<1e-6; A=np.linspace(a0,a1,n+1)[:n if closed else None]; V=[(r*np.cos(a),r*np.sin(a),z) for a in A for r,z in prof]; k=len(prof); F=[]
    for i in range(len(A) if closed else len(A)-1):
        for j in range(k-1): p,q=i*k,((i+1)%len(A))*k; F.append((p+j,q+j,q+j+1,p+j+1))
    me=bpy.data.meshes.new(name); me.from_pydata(V,[],F); me.update()
    if smooth: me.shade_auto_smooth(angle=.6) if hasattr(me,'shade_auto_smooth') else me.polygons.foreach_set('use_smooth',[True]*len(me.polygons))
    return link(bpy.data.objects.new(name,me),m,parent)
def tube(P,r,m,rad=None):
    c=bpy.data.curves.new('c','CURVE'); c.dimensions='3D'; c.bevel_depth=r; c.bevel_resolution=4; s=c.splines.new('POLY'); s.points.add(len(P)-1); c.use_fill_caps=True
    for i,p in enumerate(P): s.points[i].co=(*map(float,p),1)
    return link(bpy.data.objects.new('t',c),m)
def ball(p,r,m):
    me=bpy.data.meshes.get('ball%g%s'%(r,m.name))
    if me is None:
        import bmesh; me=bpy.data.meshes.new('ball%g%s'%(r,m.name)); b=bmesh.new(); bmesh.ops.create_uvsphere(b,u_segments=32,v_segments=16,radius=r); b.to_mesh(me); b.free(); me.polygons.foreach_set('use_smooth',[True]*len(me.polygons)); me.materials.append(m)
    o=bpy.data.objects.new('b',me); sc.collection.objects.link(o); o.location=[float(x) for x in p]; return o
def box(sx,sy,sz,m,parent,loc,rot=(0,0,0)):
    import bmesh; me=bpy.data.meshes.new('bx'); b=bmesh.new(); bmesh.ops.create_cube(b,size=1); bmesh.ops.scale(b,vec=(sx,sy,sz),verts=b.verts); b.to_mesh(me); b.free()
    o=link(bpy.data.objects.new('bx',me),m,parent); o.location=loc; o.rotation_euler=rot; return o
def sun(d,e,ang,col=(1,1,1)):
    l=bpy.data.lights.new('s','SUN'); l.energy=e; l.angle=ang; l.color=col; o=bpy.data.objects.new('s',l); sc.collection.objects.link(o); o.rotation_euler=Vector(d).to_track_quat('-Z','Y').to_euler(); return o
def camera(target,az,el,scale,rx,ry):
    c=bpy.data.cameras.new('c'); c.type='ORTHO'; c.ortho_scale=scale; c.clip_end=1e5; o=bpy.data.objects.new('c',c); sc.collection.objects.link(o); a,e=np.radians(az),np.radians(el)
    d=Vector((np.cos(a)*np.cos(e),np.sin(a)*np.cos(e),np.sin(e))); o.location=Vector(target)+d*500; o.rotation_euler=(-d).to_track_quat('-Z','Y').to_euler(); sc.camera=o
    sc.render.resolution_x=int(rx*RES); sc.render.resolution_y=int(ry*RES); return o
def proj(p): q=world_to_camera_view(sc,sc.camera,Vector([float(x) for x in p])); return [q.x,q.y]
def plume_mat():
    m=bpy.data.materials.new('plume'); m.use_nodes=True; n=m.node_tree.nodes; l=m.node_tree.links; n.clear(); out=n.new('ShaderNodeOutputMaterial'); mix=n.new('ShaderNodeMixShader'); tr=n.new('ShaderNodeBsdfTransparent'); em=n.new('ShaderNodeEmission')
    tc=n.new('ShaderNodeTexCoord'); sp=n.new('ShaderNodeSeparateXYZ'); cr=n.new('ShaderNodeValToRGB'); ar=n.new('ShaderNodeValToRGB'); l.new(tc.outputs['Generated'],sp.inputs[0]); l.new(sp.outputs['Z'],cr.inputs[0]); l.new(sp.outputs['Z'],ar.inputs[0])
    e=cr.color_ramp.elements; e[0].position=0; e[0].color=hexc('#F0641E'); e[1].position=1; e[1].color=hexc('#FFF3C4'); x=e.new(.55); x.color=hexc('#FF9A2E')
    a=ar.color_ramp.elements; a[0].position=0; a[0].color=(0,0,0,1); a[1].position=.7; a[1].color=(1,1,1,1); x=a.new(.3); x.color=(.42,)*3+(1,)
    em.inputs[1].default_value=1.15; l.new(cr.outputs[0],em.inputs[0]); l.new(ar.outputs[0],mix.inputs[0]); l.new(tr.outputs[0],mix.inputs[1]); l.new(em.outputs[0],mix.inputs[2]); l.new(mix.outputs[0],out.inputs[0]); return m
S=.1   # 1 unit = 10 m
def rocket(pos,Rm,Tb,scale,legs,M):
    root=bpy.data.objects.new('root',None); sc.collection.objects.link(root); root.matrix_world=Matrix.Translation(Vector([float(x)*S for x in pos]))@Matrix(Rm.tolist()).to_4x4()@Matrix.Scale(scale*S,4)
    R=2.15  # drawn slightly wider than 1.83 m; body z from -15 (engine) to 26
    lathe([(0,-13.2),(R*.93,-13.2),(R,-12.2),(R,-7.6)],M['dark'],root); lathe([(R,-7.6),(R,18.6)],M['white'],root); lathe([(R*1.004,4.0),(R*1.004,4.9)],M['blue'],root); lathe([(R,18.6),(R,25.4),(R*.93,26),(0,26)],M['dark'],root)
    e=bpy.data.objects.new('eng',None); sc.collection.objects.link(e); e.parent=root; e.location=(0,0,-13.2); d=Vector([float(x) for x in Tb]).normalized(); e.rotation_mode='QUATERNION'; e.rotation_quaternion=Vector((0,0,1)).rotation_difference(d)
    lathe([(.45,0),(.55,-.6),(.95,-1.6),(1.2,-2.6)],M['metal'],e)
    f=float(np.linalg.norm(Tb))/845e3; L=30*f if not legs else .01; prof=[(1.15,0)]+[(1.15+.75*np.sin(np.pi*min(1,s*1.25))*(1-s)-1.1*s**1.7,-L*s) for s in np.linspace(.04,.97,26)]+[(0,-L)]
    o=lathe([(max(r,0),z) for r,z in prof],M['plume'],e,n=48); o.location=(0,0,-2.5); o.visible_shadow=False
    for k in range(4):
        a=np.pi/4+k*np.pi/2; c,s=np.cos(a),np.sin(a); box(2.3,.28,2.0,M['metal'],root,((R+1.25)*c,(R+1.25)*s,21.6),(0,0,a))
        if legs:
            for (r0,z0,r1,z1,w) in ((R,-11.5,8.2,-17.4,.42),(R,-4.5,8.0,-17.2,.24)):
                p,q=Vector((r0*c,r0*s,z0)),Vector((r1*c,r1*s,z1)); v=q-p; o=box(w*2,w*2,v.length,M['dark'],root,(p+q)/2); o.rotation_mode='QUATERNION'; o.rotation_quaternion=v.to_track_quat('Z','Y')
            box(1.9,1.9,.4,M['dark'],root,(8.2*c,8.2*s,-17.5),(0,0,a))
        else:
            o=box(.55,1.7,7.2,M['dark2'],root,((R+.1)*c,(R+.1)*s,-9.2),(0,0,a))
    return root
def quat(q):
    w,x,y,z=q/np.linalg.norm(q); return np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],[2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],[2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]])
def ground(rad,z=0):
    lathe([(0,z),(rad,z)],mat('gr','#33406B' if DARK else '#DDE3EE',.9),n=128,smooth=False); 
    for r in (50,100,150,200):
        if r*S<rad: lathe([(r*S-.035,z+.02),(r*S+.035,z+.02)],mat('ring%d'%r,'#7F8FC4' if DARK else '#A3AFC6',.9),n=160,smooth=False)
    lathe([(0,z+.03),(2.3,z+.03)],mat('pad','#10172E' if DARK else '#46506A',.7),n=96,smooth=False); lathe([(1.55,z+.05),(1.8,z+.05)],mat('padr','#FFFFFF',.7),n=96,smooth=False)
M=dict(white=mat('white','#ECEEF3',.32,coat=.4),dark=mat('dark','#2A2F3E',.4),dark2=mat('dark2','#3A4154',.5),blue=mat('blue',BL,.4),metal=mat('metal','#8E95A5',.3,.8),plume=plume_mat())
if what=='nominal':
    d=pickle.load(open('data/nominal.pkl','rb')); te,y,u,o=d['te'],d['y'],d['u'],d['o']; Z=2.9; ground(23); G=15*Z*S+.55   # lift so that the enlarged vehicle stands on the pad
    up=np.array([0,0,17.6*Z]); P=y[1:4].T+up; tube(P[::4]*S,.2,mat('p6',LB,.4,emit=.35)); Q=o['r']+up; 
    for i in range(0,len(Q)-1,1):
        if i%2==0: tube(Q[i:i+2]*S,.15,mat('p3%d'%i,LT,.4,emit=.35))
    tube(np.c_[y[1],y[2],np.full(len(te),.6)][::4]*S,.09,mat('gs','#7C88B8',.8))
    lab=[]
    for t in (0,2.4,4.8,7.2,te[-1]):
        i=int(np.argmin(abs(te-t))); rocket(P[i],quat(y[7:11,i]),u[:,i],Z,i==len(te)-1,M); lab.append((float(te[i]),proj if 0 else [float(v) for v in P[i]*S]))
        if i<len(te)-1: tube([(P[i][0]*S,P[i][1]*S,.06),(P[i][0]*S,P[i][1]*S,P[i][2]*S-3)],.04,mat('v%d'%i,'#7F8FC4' if DARK else '#8E9ABA',.9))
    camera((4.2,2.2,44.0),-62,13,101,1200,2000); sun((-.8,.55,-.55),2.6,.05,(1,.93,.84)); sun((.9,.2,-.4),1.0,.6,(.8,.88,1)); bpy.context.view_layer.update()
    meta=dict(lab=[(t,proj(p)) for t,p in lab],z={str(h):proj((0,0,h*S)) for h in (0,200,400,600,800)},pad=proj((0,0,0)),r=[proj((r*S*np.cos(np.radians(-62+90)),r*S*np.sin(np.radians(-62+90)),0)) for r in (50,100,200)])
elif what=='ensemble':
    from matplotlib.colors import LinearSegmentedColormap; cm=LinearSegmentedColormap.from_list('g',json.load(open('data/gapcmap.json'))); 
    R=pickle.load(open('data/mcpaths.pkl','rb')); g={z['seed']:z['gap'] for z in pickle.load(open('data/mc.pkl','rb')) if z['status']=='ok'}; ground(23); NB=24; ms=[]
    from matplotlib.colors import to_hex
    ms=[mat('c%d'%i,to_hex(cm(i/(NB-1))),.45) for i in range(NB)]
    for q in R:
        k=int(np.clip(g[q['seed']]/20*(NB-1),0,NB-1)); P=q['r'].T.astype(float).copy(); P[:,2]=np.maximum(P[:,2],1); tube(P*S,.075,ms[k]); ball(P[0]*S,.42,ms[k])
    camera((0,0,44.0),-62,13,101,1200,2000); sun((-.8,.55,-.55),2.6,.05,(1,.93,.84)); sun((.9,.2,-.4),1.0,.6,(.8,.88,1)); bpy.context.view_layer.update()
    meta=dict(z={str(h):proj((0,0,h*S)) for h in (0,200,400,600,800)},pad=proj((0,0,0)))
else:
    th=np.radians(28); r2=2.5; A0,A1=np.radians(-20),np.radians(250); K=4; a=np.linspace(0,th,40); arc=lambda r:[(K*r*np.sin(x),K*r*np.cos(x)) for x in a]
    shell=mat('shell','#A9B7DE',.35,coat=.3); cut=mat('cut','#D5DCF0',.6); orr=mat('or',OR,.4,coat=.3); lip=mat('lip','#33407F',.5)
    lathe(arc(r2),shell,n=160,a0=A0,a1=A1); lathe(arc(1),mat('inner','#8797CB',.4),n=160,a0=A0,a1=A1); lathe([(K*np.sin(th),K*np.cos(th)),(K*r2*np.sin(th),K*r2*np.cos(th))],shell,n=160,a0=A0,a1=A1)
    lathe([(0,K*np.cos(th)),(K*np.sin(th),K*np.cos(th))],orr,n=160,smooth=False)
    def face(p,m,az):
        me=bpy.data.meshes.new('f'); me.from_pydata([(r*np.cos(az),r*np.sin(az),z) for r,z in p],[],[tuple(range(len(p)))]); link(bpy.data.objects.new('f',me),m)
    cor=mat('cor','#F6B08A',.6)
    for az in (A0,A1): face(arc(1)+arc(r2)[::-1],cut,az); face([(0,K*np.cos(th))]+arc(1),cor,az)
    for az in (A0,A1):
        for p in (arc(1),arc(r2),[arc(1)[-1],arc(r2)[-1]],[arc(1)[0],arc(r2)[0]]): tube([(r*np.cos(az),r*np.sin(az),z) for r,z in p],.035,lip)
    for r in (1,r2): tube([(K*r*np.sin(th)*np.cos(b),K*r*np.sin(th)*np.sin(b),K*r*np.cos(th)) for b in np.linspace(A0,A1,120)],.035,lip)
    dk=mat('dk','#20263A',.35)
    ball((0,0,K*np.cos(th)+.05),.42,orr); ball((0,0,K*r2+.1),.36,dk); 
    for b in np.radians([-20,250,115]): 
        for i in range(0,12): 
            s0,s1=i/12,(i+.55)/12; v=np.array([K*np.sin(th)*np.cos(b),K*np.sin(th)*np.sin(b),K*np.cos(th)]); tube([v*s0,v*s1],.03,lip)
    tube([(0,0,0),(0,0,K*np.cos(th))],.05,mat('ax','#5A6484',.6)); ball((0,0,0),.2,dk)
    camera((0,0,5.1),-65,17,13.2,1400,1500); sun((-.55,.7,-.8),1.9,.15,(1,.98,.95)); sun((.8,.3,-.3),.6,.8,(.85,.9,1)); bpy.context.view_layer.update()
    n=np.radians(-65+90); meta=dict(o=proj((0,0,0)),disc=proj((0,0,K*np.cos(th))),top=proj((0,0,K*r2)),one=proj((0,0,K)),edge=proj((K*r2*np.sin(th)*np.cos(n),K*r2*np.sin(th)*np.sin(n),K*r2*np.cos(th))),disce=proj((K*np.sin(th)*np.cos(n),K*np.sin(th)*np.sin(n),K*np.cos(th))))
json.dump(meta,open('renders/r_%s.json'%what,'w')); sc.render.filepath=__import__('os').path.abspath('renders')+'/r_%s%s.png'%(what,'_d' if DARK else ''); bpy.ops.render.render(write_still=True)
