"""blender -b -P leap/scene2.py -- mode w h samples out.png fur [layer]   mode: side front kodiak profile hero ; layer: bones muscles skin fur"""
import bpy,sys,os,numpy as np
sys.path.insert(0,os.path.join(os.getcwd(),'leap'));from math import *;from mathutils import Vector,Matrix;from mathutils.bvhtree import BVHTree;from mathutils.kdtree import KDTree;import bear as B
try:import openvdb as vdb
except ImportError:import pyopenvdb as vdb
a=sys.argv[sys.argv.index('--')+1:];MODE,WID,HEI,SPP,OUT,FUR=a[0],int(a[1]),int(a[2]),int(a[3]),os.path.abspath(a[4]),float(a[5]);LAYER=a[6] if len(a)>6 else 'fur'
src=open('leap/scene.py').read();pre=src[src.index("bpy.ops.wm.read_factory"):src.index("# ------------------------------------------------------------------ BEAR")];nrm=B.nrm;exec(pre);WL=.25
study=MODE in('kodiak','profile');b=B.build('stand' if study else 'lunge',0. if study else 24.,{'kodiak':2.,'profile':0.}.get(MODE,12.))
def shell(name,prims,subs,h,m,lo=np.array([-1.2,-.6,.06]),hi=np.array([1.45,.6,1.62]),keep=False):
    g=vdb.FloatGrid(.12);g.copyFromArray(B.field(prims,subs,lo,hi,h));pt,qd=g.convertToQuads(0.);pv=np.asarray(pt)*h+lo;qd=np.asarray(qd)[:,::-1];o=mesh(name,pv,qd,m);me=o.data
    nv=np.empty(len(pv)*3,np.float32);me.vertices.foreach_get('normal',nv);nv=nv.reshape(-1,3)
    k=np.arange(0,len(pv),37);D=np.stack([B.dist(pv[k]+nv[k]*.01,q) for q in prims],1).min(1)-np.stack([B.dist(pv[k]-nv[k]*.01,q) for q in prims],1).min(1)
    if D.mean()<0:me.flip_normals();nv=-nv
    return o,pv,qd,nv
if LAYER!='fur':
    if LAYER in('bones','muscles'):shell('bones',b['B'],[],.007,mat('bone',(.72,.64,.50),.5))
    if LAYER=='muscles':shell('mus',b['M'],[],.009,mat('muscle',(.36,.055,.04),.38))
    if LAYER=='skin':shell('skin',b['S'],b['SUB'],.009,mat('hide',(.30,.20,.15),.6))
else:
    bear,pv,qd,nv=shell('bear',b['S'],b['SUB'],.0075,None);me=bear.data;_,L0,T0,pad0=B.attrs(b,pv);inm=B.dell(pv,*b['SUB'][0][:3])<.006
    c0=np.where((pad0>.5)[:,None],[.022,.017,.016],[.040,.021,.014]);c0=np.where(inm[:,None],[.26,.045,.04],c0);ca=me.color_attributes.new('Col','FLOAT_COLOR','POINT');ca.data.foreach_set('color',np.column_stack([c0,np.ones(len(c0))]).astype(np.float32).ravel());me.materials.append(mat('skin',rough=.45,attr='Col'));bvh=BVHTree.FromPolygons(pv.tolist(),qd.tolist());vk=KDTree(len(pv));[vk.insert(x,i) for i,x in enumerate(pv.tolist())];vk.balance()
    def add(o):o.parent=bear;return o
    def ball(c,r,m,n='b',R=None):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=24,ring_count=14);o=bpy.context.object;o.data.materials.append(m);bpy.ops.object.shade_smooth();o.matrix_world=Matrix.Translation(Vector(c))@(Matrix(R.tolist()).to_4x4() if R is not None else Matrix())@Matrix.Diagonal((*(r if hasattr(r,'__len__') else(r,)*3),1));return o
    def horn(p,d,bend,L,r,m,flat=1.):
        t=np.linspace(0,1,12);u=np.linspace(0,2*pi,11)[:-1];d=nrm(np.asarray(d,float));bend=np.asarray(bend,float);c=p+d*(L*np.sin(t*1.25)/1.25)[:,None]+bend*(L*(1-np.cos(t*1.25)))[:,None];s=nrm(np.cross(d,bend+[1e-4,2e-4,1e-4]));q=np.cross(d,s);rr=r*(1-t**2.2)+.0005
        v=(c[:,None]+(np.cos(u)[None,:,None]*s*flat+np.sin(u)[None,:,None]*q)*rr[:,None,None]).reshape(-1,3);return mesh('horn',v,[(i*10+j,i*10+(j+1)%10,(i+1)*10+(j+1)%10,(i+1)*10+j) for i in range(11) for j in range(10)],m)
    black=mat('nose',(.017,.014,.014),.5);eyem=mat('eye',(.050,.019,.007),.05);ivory=mat('tooth',(.80,.68,.48),.3);claw=mat('claw',(.42,.33,.25),.32);H,HJ,Rh=b['H'],b['HJ'],b['Rh'];eyes=[];hd=lambda *v:Rh@np.array(v,float)
    for s in(-1,1):
        p,n,_,_=bvh.ray_cast(Vector(H(.12,.105*s,.012)),Vector(H(-.004,.058*s,0)-H(.12,.105*s,.012)).normalized());p=np.array(p);out=nrm(H(.12,.105*s,.012)-p);eyes.append(p+out*.004);add(ball(p-out*.0040,.0138,eyem));add(ball(p+out*.0092+hd(.001,0,.0046),.0017,mat('glint',(1,1,1),.1,Emission_Color=(1,.9,.75,1),Emission_Strength=1.0)))
        add(ball(H(.0985,.0170*s,-.090),(.0050,.0115,.0085),mat('nostril',(.0015,.001,.001),.9),R=Rh))
    add(ball(H(.0840,0,-.087),(.0175,.0395,.0265),black,R=Rh))
    if b['opened']>5:
        for s in(-1,1):
            add(horn(H(.056,.029*s,-.130),hd(.1,.08*s,-1),hd(-.6,0,0),.036,.0078,ivory));add(horn(HJ(.036,.024*s,-.125),Rh@B.rotY(b['opened'])@np.array([.12,.12*s,1]),hd(-.6,0,0),.032,.0070,ivory))
            for k in range(4):add(horn(H(-.045+.024*k,.040*s,-.112-.005*k),hd(0,0,-1),hd(-.1,0,0),.013,.0068,ivory));add(horn(HJ(-.055+.022*k,.036*s,-.122),Rh@B.rotY(b['opened'])@np.array([0,0,1.]),hd(-.1,0,0),.012,.0062,ivory))
        for k in range(6):add(horn(H(.079,(k-2.5)*.0082,-.128),hd(.1,0,-1),hd(-.1,0,0),.011,.0042,ivory));add(horn(HJ(.058,(k-2.5)*.0068,-.128),Rh@B.rotY(b['opened'])@np.array([.1,0,1.]),hd(-.1,0,0),.009,.0034,ivory))
        add(ball(HJ(-.020,0,-.112),(.072,.027,.010),mat('tongue',(.42,.12,.11),.28),R=Rh@B.rotY(b['opened']+6)))
    for tips,cl,front in b['paws']:
        for i,(p,d,o,u) in enumerate(tips):add(horn(p,d*1.0+o*.10+u*.30,-u*.95,cl*(1-.05*abs(i-2)),.0088 if front else .0070,claw,.72))
    def fur(n):
        q=np.random.default_rng(3);A=pv[qd];ar=np.linalg.norm(np.cross(A[:,2]-A[:,0],A[:,3]-A[:,1]),axis=1);c=A.mean(1);Lf=L0[qd].mean(1);w=ar*np.clip(.045/np.maximum(Lf,.004),.8,5.)*(c[:,2]>.13)*(pad0[qd].mean(1)<.45);k=q.choice(len(qd),n,p=w/w.sum());u,v=q.random((2,n))[...,None]
        P=pv[qd[k,0]]*(1-u)*(1-v)+pv[qd[k,1]]*u*(1-v)+pv[qd[k,2]]*u*v+pv[qd[k,3]]*(1-u)*v;N=nrm(nv[qd[k,0]]*(1-u)*(1-v)+nv[qd[k,1]]*u*(1-v)+nv[qd[k,2]]*u*v+nv[qd[k,3]]*(1-u)*v)
        cb,L,tint,_=B.attrs(b,P);hl=(P-b['J']['E0'])@Rh;head=(hl[:,0]>-.25)&(np.abs(hl[:,2])<.26)
        L=L*np.where(head,np.interp(np.linalg.norm(hl-[.09,0,-.09],axis=1),[.05,.11,.19],[.7,.55,1]),1);ng=10000;G=P[:ng];jt=nrm(q.normal(size=(ng,3)));gs=q.uniform(.50,1.38,ng);gl=q.uniform(.78,1.22,ng);kd=KDTree(ng);[kd.insert(x,i) for i,x in enumerate(G.tolist())];kd.balance();cell=np.floor(P/.010).astype(int);uq,inv=np.unique(cell,axis=0,return_inverse=True);inv=inv.ravel();gi=np.array([kd.find(((x+.5)*.010).tolist())[1] for x in uq])[inv]
        tg=nrm(cb-(cb*N).sum(1,keepdims=True)*N);lift=np.interp(L,[.006,.02,.05,.08],[.12,.32,.42,.50])[:,None];d=nrm(N*lift+tg*.9+jt[gi]*np.interp(L,[.01,.05],[.05,.34])[:,None]+q.normal(0,.08,(n,3)));L=L*gl[gi]*q.uniform(.7,1.2,n)
        K=6;t=np.linspace(0,1,K)[None,:,None];pl=G[gi]-P;pl-=(pl*N).sum(1,keepdims=True)*N;C=P[:,None]+d[:,None]*L[:,None,None]*t-np.array([0,0,1.])*(L[:,None,None]*.20)*t**2+pl[:,None]*.45*t**1.6*np.clip((L-.02)/.05,0,1)[:,None,None]
        ed=np.min([np.linalg.norm(P-e,axis=1) for e in eyes],0);ok=(ed>.0165)&(B.dell(P,*b['SUB'][0][:3])>.005)&(np.linalg.norm((hl-[.084,0,-.087])/[.020,.038,.027],axis=1)>1);sh=np.clip(gs[gi]*q.uniform(.8,1.2,n),0,2)[:,None]*tint*np.interp(P[:,2],[WL,WL+.13],[.55,1])[:,None]
        sh=sh*np.interp(ed,[.016,.025,.037],[.07,.24,1])[:,None]                                              # dark skin patch round each eye
        ml=-.126-.022*np.clip((.075-hl[:,0])/.10,0,1)**1.5-.20*np.clip(np.abs(hl[:,1])-.030,0,.05);line=(np.abs(hl[:,2]-ml)<np.interp(hl[:,0],[-.03,.03],[.001,.0045]))&(hl[:,0]>-.03);line|=(np.abs(hl[:,1])<.0022)&(hl[:,2]<-.105)&(hl[:,2]>-.127)&(hl[:,0]>.06)&head&(b['opened']<5);sh[line]*=.12;ok&=~(line&(q.random(n)<.6))
        for c_,r_,R_,_k in b['SUB'][1::2]:sh=np.where((B.dell(P,c_,r_,R_)<.004)[:,None],sh*.45,sh)
        dn=(hl[:,0]>-.03)&(hl[:,0]<.02)&(np.abs(hl[:,1])>.040)&(hl[:,2]<0)&(hl[:,2]>-.055)&head;sh[dn]*=.55
        rad=np.interp(L,[.005,.09],[.00075,.00165])[:,None]*np.linspace(1,.12,K)[None];coat=((.13,.052,.018),(.56,.285,.105)) if study and MODE=='kodiak' else((.040,.017,.009),(.27,.128,.050))
        o=curves('fur',C[ok],rad[ok],np.ones(ok.sum()),hairmat('fur',*coat));o.data.attributes['shade'].data.foreach_set('color',np.column_stack([sh[ok],np.ones(ok.sum())]).astype(np.float32).ravel());add(o)
    fur(int(480000*FUR))
def lamp(kind,n,loc,to,en,c,size=1):
    l=bpy.data.lights.new(n,kind);l.energy=en;l.color=c;o=link(n,l);o.location=loc;o.rotation_euler=(Vector(to)-Vector(loc)).to_track_quat('-Z','Y').to_euler()
    if kind=='SUN':l.angle=radians(1.2)
    else:l.size=size
    return o
w=bpy.data.worlds.new('w');sc.world=w;w.use_nodes=True;bg=w.node_tree.nodes['Background'];cd=bpy.data.cameras.new('c');cam=link('c',cd);sc.camera=cam
def look(p,t,lens):cam.location=p;cam.rotation_euler=(Vector(t)-Vector(p)).to_track_quat('-Z','Y').to_euler();cd.lens=lens
def ortho(yaw,k,ex,ey):
    """Match a photo: yaw of camera round the head, k pixels per metre, eye midpoint at pixel (ex,ey)."""
    e=np.array(b['J']['E0']);r=radians(yaw);d=np.array([cos(r),sin(r),0]);right=np.array([-sin(r),cos(r),0]);c=e+d*5+right*((WID/2-ex)/k)-np.array([0,0,1.])*((HEI/2-ey)/k);cam.location=c;cam.rotation_euler=Vector(-d).to_track_quat('-Z','Y').to_euler();cd.type='ORTHO';cd.ortho_scale=max(WID,HEI)/k
if MODE=='hero':exec(open('leap/world2.py').read())
else:
    bg.inputs[0].default_value=(.55,.60,.66,1);bg.inputs[1].default_value=.75
    if MODE=='side':lamp('SUN','k',(2,-4,5),(0,0,0),3.2,(1,.95,.9));look((.12,-6,.78),(.12,0,.68),92)
    elif MODE=='front':lamp('SUN','k',(3,-3,5),(0,0,0),3.2,(1,.95,.9));look((3.6,-1.3,1.0),(.66,0,.86),74)
    elif MODE=='kodiak':lamp('SUN','k',(1.5,2.5,5),(0,0,0),4.4,(1,.88,.72));ortho(23,978,499,175)
    elif MODE=='profile':lamp('SUN','k',(1,-2,5),(0,0,0),3,(1,.95,.9));ortho(-90,1000,502,238)
sc.render.engine='CYCLES';c=sc.cycles;c.samples=SPP;c.use_denoising=True;c.max_bounces=6;c.transparent_max_bounces=14;c.sample_clamp_indirect=6;sc.cycles_curves.shape='RIBBONS'
pr=bpy.context.preferences.addons['cycles'].preferences;pr.compute_device_type='OPTIX';pr.get_devices()
for d_ in pr.devices:d_.use=d_.type=='OPTIX'
c.device='GPU';c.denoiser='OPTIX';sc.view_settings.view_transform='AgX' if MODE=='hero' else 'Standard';sc.view_settings.look='AgX - Medium High Contrast' if MODE=='hero' else 'None';sc.render.film_transparent=MODE!='hero'
sc.render.resolution_x=WID;sc.render.resolution_y=HEI;sc.render.filepath=OUT;bpy.ops.render.render(write_still=True)
