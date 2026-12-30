"""THE LEAP - original scene, everything modelled in code.  blender -b -P leap/scene.py -- width samples out.png"""
import bpy,sys,os,numpy as np
from math import *
from mathutils import Vector,Matrix
from mathutils.bvhtree import BVHTree
a=sys.argv[sys.argv.index('--')+1:];WID,SPP,OUT=int(a[0]),int(a[1]),os.path.abspath(a[2]);FUR=float(a[3]) if len(a)>3 else 1.
bpy.ops.wm.read_factory_settings(use_empty=True);sc=bpy.context.scene;col=sc.collection;rng=np.random.default_rng(12)
nrm=lambda v:v/(np.linalg.norm(v,axis=-1,keepdims=True)+1e-9)
def link(n,d):o=bpy.data.objects.new(n,d);col.objects.link(o);return o
def mesh(n,V,F,mat=None,smooth=True,colr=None):
    m=bpy.data.meshes.new(n);m.from_pydata(np.asarray(V,float).tolist(),[],[list(map(int,f)) for f in F]);m.update()
    if smooth:m.polygons.foreach_set('use_smooth',[True]*len(m.polygons))
    if colr is not None:
        c=m.color_attributes.new('Col','FLOAT_COLOR','POINT');c.data.foreach_set('color',np.column_stack([colr,np.ones(len(colr))]).astype(np.float32).ravel())
    if mat:m.materials.append(mat)
    return link(n,m)
def mat(n,base=(.5,.5,.5),rough=.5,attr=None,**k):
    m=bpy.data.materials.new(n);m.use_nodes=True;b=m.node_tree.nodes['Principled BSDF'];b.inputs['Base Color'].default_value=(*base,1);b.inputs['Roughness'].default_value=rough
    for q,v in k.items():b.inputs[q.replace('_',' ')].default_value=v
    if attr:
        x=m.node_tree.nodes.new('ShaderNodeAttribute');x.attribute_name=attr;m.node_tree.links.new(x.outputs['Color'],b.inputs['Base Color'])
    return m
def hairmat(n,root,tip,rough=.35):
    m=bpy.data.materials.new(n);m.use_nodes=True;N=m.node_tree;N.nodes.clear();ad=N.nodes.new;h=ad('ShaderNodeBsdfHairPrincipled');o=ad('ShaderNodeOutputMaterial')
    i=ad('ShaderNodeHairInfo');mx=ad('ShaderNodeMix');mx.data_type='RGBA';at=ad('ShaderNodeAttribute');at.attribute_name='shade';ml=ad('ShaderNodeMix');ml.data_type='RGBA';ml.blend_type='MULTIPLY';ml.inputs[0].default_value=1
    mx.inputs[6].default_value=(*root,1);mx.inputs[7].default_value=(*tip,1);l=N.links.new;l(i.outputs['Intercept'],mx.inputs[0]);l(mx.outputs[2],ml.inputs[6]);l(at.outputs['Color'],ml.inputs[7]);l(ml.outputs[2],h.inputs['Color'])
    h.inputs['Roughness'].default_value=rough;l(h.outputs[0],o.inputs[0]);return m
def curves(n,P,r,shade,mt):
    """P: (n,k,3) strand points, r: (n,k) radius, shade: (n,) brightness"""
    N,K=P.shape[:2];c=bpy.data.hair_curves.new(n);c.add_curves([K]*N);c.attributes['position'].data.foreach_set('vector',P.astype(np.float32).ravel()) if 'position' in c.attributes else c.position_data.foreach_set('vector',P.astype(np.float32).ravel())
    R=c.attributes.get('radius') or c.attributes.new('radius','FLOAT','POINT');R.data.foreach_set('value',r.astype(np.float32).ravel())
    s=c.attributes.new('shade','FLOAT_COLOR','CURVE');s.data.foreach_set('color',np.column_stack([shade]*3+[np.ones(N)]).astype(np.float32).ravel());c.materials.append(mt);return link(n,c)
# ------------------------------------------------------------------ BEAR (faces +x)
S=[]   # centre, radii, pitch
E=lambda c,r,p=0:S.append((c,r,p))
E((-.78,0,.94),(.50,.40,.47));E((-.2,0,.95),(.66,.41,.41));E((.40,0,1.05),(.46,.38,.49));E((.55,0,.82),(.38,.35,.40))
E((.86,0,1.02),(.40,.27,.31),-8);E((1.17,0,1.03),(.27,.235,.235));E((1.30,0,1.06),(.15,.165,.135));E((1.45,0,.955),(.21,.125,.112),5);E((1.575,0,.955),(.085,.098,.088));E((1.42,0,.865),(.185,.10,.062),4)
for s in(-1,1):
    E((1.12,.12*s,.94),(.18,.14,.17));E((1.04,.185*s,1.265),(.05,.092,.105))
    fx=.18 if s<0 else -.05
    for t in np.linspace(0,1,7):E((.52+fx*t,.21*s,.78-.8*t),(.185-.05*t,.155-.03*t,.16))
    hx=-.12 if s<0 else .16
    E((-.82+hx*.3,.22*s,.72),(.30,.20,.36))
    for t in np.linspace(0,1,6):E((-.88+hx*t+.05*sin(t*3),.23*s,.55-.57*t),(.16-.03*t,.135-.02*t,.14))
bpy.ops.object.select_all(action='DESELECT');parts=[]
for c,r,p in S:
    bpy.ops.mesh.primitive_uv_sphere_add(segments=28,ring_count=16);o=bpy.context.object;o.matrix_world=Matrix.Translation(c)@Matrix.Rotation(radians(-p),4,'Y')@Matrix.Diagonal((*r,1));parts.append(o)
for o in parts:o.select_set(True)
bpy.ops.object.join();bear=bpy.context.object;bpy.ops.object.transform_apply(location=True,rotation=True,scale=True)
md=bear.modifiers.new('r','REMESH');md.mode='VOXEL';md.voxel_size=.02;sm=bear.modifiers.new('s','SMOOTH');sm.factor=.5;sm.iterations=7
bpy.ops.object.modifier_apply(modifier='r');bpy.ops.object.modifier_apply(modifier='s');me=bear.data
me.materials.clear();me.materials.append(mat('skin',(.035,.018,.011),.6));me.polygons.foreach_set('use_smooth',[True]*len(me.polygons))
V=np.empty(len(me.vertices)*3,np.float32);me.vertices.foreach_get('co',V);V=V.reshape(-1,3);me.calc_loop_triangles();T=np.empty(len(me.loop_triangles)*3,np.int32);me.loop_triangles.foreach_get('vertices',T);T=T.reshape(-1,3)
VN=np.empty(len(V)*3,np.float32);me.vertices.foreach_get('normal',VN);VN=VN.reshape(-1,3);bvh=BVHTree.FromPolygons(V.tolist(),T.tolist())
black=mat('nose',(.012,.009,.008),.22);eyes=[]
def ball(c,r,m,n='b'):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24,ring_count=14);o=bpy.context.object;o.location=c;o.scale=r if hasattr(r,'__len__') else(r,)*3;o.data.materials.append(m);bpy.ops.object.shade_smooth();o.parent=bear;return o
for s in(-1,1):
    p,n,_,_=bvh.find_nearest(Vector((1.365,.19*s,1.075)));eyes.append(np.array(p));ball(p-n*.004,.031,mat('eye',(.03,.012,.005),.04),'eye')
ball((1.652,0,.985),(.044,.062,.044),black,'nose')
def warp(p):
    p=np.asarray(p,float);x=np.clip((p[...,0]-.82)/.36,0,1);w=(x*x*(3-2*x)*.17)[...,None];return p+(p-np.array([.98,0,1.0]))*w
def fur(n,seed,guide=5200):
    q=np.random.default_rng(seed);A=V[T];ar=np.linalg.norm(np.cross(A[:,1]-A[:,0],A[:,2]-A[:,0]),axis=1);c3=A.mean(1);w=ar*np.where(c3[:,0]>.95,2.6,1)*(c3[:,2]>.12)
    def samp(k):
        i=q.choice(len(T),k,p=w/w.sum());u=np.sqrt(q.random(k));v=q.random(k);b=np.column_stack([1-u,u*(1-v),u*v]);return (A[i]*b[...,None]).sum(1),nrm((VN[T[i]]*b[...,None]).sum(1))
    P,Nn=samp(n);x,y,z=P.T;L=np.interp(x,[-1.2,-.6,.1,.45,.8,1.0,1.18,1.32,1.45,1.6],[.075,.075,.068,.105,.085,.055,.034,.022,.013,.008])
    L=np.where((z<.62)&(x<.95),.036,L);L=np.where((z<.72)&(z>.62)&(x<.9),L*.95,L);ear=(z>1.23)&(x>.93)&(x<1.14)&(abs(y)>.09);L=np.where(ear,.024,L);L=np.where((x>.9)&(x<1.12)&(z>1.1),np.minimum(L,.04),L)*q.uniform(.65,1.25,n)
    comb=np.column_stack([np.interp(x,[-1,.9,1.4],[-.55,-.8,-1]),.0*x,np.interp(x,[-1,.9,1.4],[-.75,-.55,-.15])]);comb=np.where((z<.6)[:,None],np.array([-.15,0,-1.]),comb);comb=np.where(ear[:,None],np.array([-.1,0,1.]),comb)
    G=P[q.choice(n,guide,replace=False)];jit=nrm(q.normal(size=(guide,3)));gl=q.uniform(.7,1.3,guide);gs=q.uniform(.55,1.35,guide)
    cell=.09;key=lambda p:np.floor(p/cell).astype(int);from collections import defaultdict;D=defaultdict(list)     # nearest clump guide via hash grid
    for i,k in enumerate(map(tuple,key(G))):D[k].append(i)
    gi=np.zeros(n,int);kk=key(P);uq,inv=np.unique(kk,axis=0,return_inverse=True);inv=inv.ravel();od=np.argsort(inv);sp=np.split(od,np.cumsum(np.bincount(inv))[:-1])
    for u_,ix in zip(uq,sp):
        c=[g for dx in(-1,0,1) for dy in(-1,0,1) for dz in(-1,0,1) for g in D.get((u_[0]+dx,u_[1]+dy,u_[2]+dz),())]
        if c:c=np.array(c);gi[ix]=c[((P[ix][:,None]-G[c][None])**2).sum(2).argmin(1)]
    tg=comb-(comb*Nn).sum(1,keepdims=True)*Nn;d=nrm(Nn*np.interp(x,[.9,1.3],[.42,.22])[:,None]+nrm(tg)*.9+jit[gi]*.33+q.normal(0,.09,(n,3)));L=L*gl[gi]
    K=6;t=np.linspace(0,1,K)[None,:,None];pull=(G[gi]-P);pull-= (pull*Nn).sum(1,keepdims=True)*Nn
    C=P[:,None]+d[:,None]*L[:,None,None]*t+np.array([0,0,-1.])*(L[:,None,None]*.32)*t**2+pull[:,None]*.55*t**1.6*np.clip(L/.07,0,1)[:,None,None]
    ok=np.ones(n,bool)
    for e in eyes:ok&=np.linalg.norm(P-e,axis=1)>.034
    ok&=~((x>1.635))
    sh=gs[gi]*q.uniform(.75,1.25,n)*np.interp(z,[.1,.6,1.0],[.38,.62,1.05])*np.where(x>1.40,1.35,1);lip=.905-.10*(1.62-x)-.02*np.sin((x-1.35)*12);sh*=np.where((x>1.33)&(abs(z-lip)<.011),.12,1);sh*=np.where(np.min([np.linalg.norm(P-e,axis=1) for e in eyes],0)<.062,.3,1);rad=np.interp(L,[.01,.12],[.0011,.0021])[:,None]*np.linspace(1,.12,K)[None]
    o=curves('fur',warp(C[ok]),rad[ok],sh[ok],hairmat('fur',(.030,.012,.006),(.27,.122,.046)));o.parent=bear
fur(int(330000*FUR),3)
me.vertices.foreach_set('co',warp(V).astype(np.float32).ravel());me.update()
for o in list(bear.children):
    if o.type=='MESH':o.location=Vector(warp(np.array(o.location)));o.scale=o.scale*1.15
bear.rotation_euler=(0,0,radians(-17));bear.location=(-.72,.12,0)
# ------------------------------------------------------------------ SALMON, leaping towards the bear's nose
nt,nu=70,28;t=np.linspace(0,1,nt);ang=np.radians(np.interp(t,[0,.35,1],[98,122,163]));LEN=.86
sp=np.cumsum(np.column_stack([np.cos(ang),0*t,np.sin(ang)])*LEN/nt,0);nn=np.column_stack([-np.sin(ang),0*t,np.cos(ang)])*-1
hh=np.interp(t,[0,.05,.14,.35,.6,.8,.9,.96,1],[.034,.030,.033,.078,.108,.098,.074,.046,.010]);ww=hh*np.interp(t,[0,.2,.6,1],[.3,.5,.56,.62])
u=np.linspace(0,2*pi,nu,endpoint=False);FV=(sp[:,None]+nn[:,None]*(np.cos(u)[None,:,None]*hh[:,None,None])+np.array([0,1,0])*(np.sin(u)[None,:,None]*ww[:,None,None])).reshape(-1,3)
FF=[(i*nu+j,i*nu+(j+1)%nu,(i+1)*nu+(j+1)%nu,(i+1)*nu+j) for i in range(nt-1) for j in range(nu)];cu=np.tile(np.cos(u),nt);tt=np.repeat(t,nu)
up=cu if nn[40,2]>0 else -cu;C0=np.array([.055,.075,.055]);C1=np.array([.62,.17,.11]);C2=np.array([.80,.66,.52]);f1=np.clip((up+.15)/.6,0,1)[:,None];f2=np.clip((-up-.25)/.5,0,1)[:,None];fc=C1*(1-f1)+C0*f1;fc=fc*(1-f2)+C2*f2
fc=np.where((tt>.84)[:,None],fc*np.array([.45,.62,.55])+.02,fc);sc_=((np.floor(tt*90)+np.floor(np.arctan2(np.sin(np.tile(u,nt)),cu)*7))%2)[:,None];fc*=.8+.35*sc_;spot=(rng.random(len(fc))<.13)&(up>.25);fc[spot]*=.25;jaw=(tt>.945)&(np.abs(up+.18)<.13);fc[jaw]*=.08;gill=(np.abs(tt-.845-.02*up)<.007)&(up>-.7);fc[gill]*=.25
fm=mat('fish',rough=.2,attr='Col',Specular_IOR_Level=.8);fish=mesh('fish',FV,FF,fm,colr=fc);finm=mat('fin',(.42,.12,.06),.35,attr='Col',Transmission_Weight=.3);sg=1 if nn[40,2]>0 else -1
def fin(ti,side,pts,y=0,splay=0):
    i=int(ti*(nt-1));ax=np.array([cos(ang[i]),0,sin(ang[i])]);b=nn[i]*sg*side;o=sp[i]+b*hh[i]*.86+np.array([0,y,0]);vs=[o+ax*p[0]+b*p[1]+np.array([0,splay*p[1],0]) for p in pts];vs=np.array(vs);b0,b1=vs[0],vs[-1];ed=vs[1:-1];N=15;q=np.linspace(0,1,N);k=np.linspace(0,len(ed)-1,N);E1=np.stack([np.interp(k,range(len(ed)),ed[:,j]) for j in range(3)],1);B1=b0*(1-q[:,None])+b1*q[:,None]
    E1=B1+(E1-B1)*(1+.05*(np.arange(N)%2)[:,None]);M1=(B1+E1)/2+np.array([0,.006,0])*(np.arange(N)%2)[:,None];cc=np.concatenate([np.tile([.10,.05,.03],(N,1)),np.where((np.arange(N)%2)[:,None]>0,np.array([.42,.13,.06]),np.array([.16,.05,.03])),np.tile([.62,.30,.15],(N,1))])
    return mesh('fin',np.concatenate([B1,M1,E1]),[(i+N*j,i+1+N*j,i+1+N*(j+1),i+N*(j+1)) for i in range(N-1) for j in(0,1)],finm,False,cc)
fins=[fin(.56,1,[(.07,0),(.03,.075),(-.02,.085),(-.075,.02),(-.08,0)]),fin(.24,1,[(.012,0),(-.012,.03),(-.03,.032),(-.012,0)]),fin(.27,-1,[(.05,0),(.0,.075),(-.05,.05),(-.05,0)]),fin(.5,-1,[(.03,0),(-.05,.075),(-.075,.05),(-.03,0)],-.02,-.4),fin(.78,-1,[(.02,.0),(-.07,.09),(-.10,.06),(-.03,-.01)],-.04,-.7)]
ta=-np.array([cos(ang[0]),0,sin(ang[0])]);tb=nn[0];o_=sp[0]
fins.append(mesh('tail',[o_-ta*.02+tb*.03,o_+ta*.10+tb*.125,o_+ta*.145+tb*.13,o_+ta*.095,o_+ta*.145-tb*.13,o_+ta*.10-tb*.125,o_-ta*.02-tb*.03],[(0,1,2,3),(0,3,6),(3,4,5,6)],finm,False,np.array([[.12,.05,.03],[.5,.2,.1],[.6,.28,.14],[.25,.08,.05],[.6,.28,.14],[.5,.2,.1],[.12,.05,.03]])))
i=int(.93*(nt-1))
for s in(-1,1):
    for r_,m_ in((.0145,mat('fe',(.75,.55,.18),.15)),(.0095,black)):
        o=ball(sp[i]+nn[i]*sg*.018+np.array([0,s*(ww[i]*.86+(.0055 if r_<.01 else 0)),0]),r_,m_);o.parent=fish
for f in fins:f.parent=fish
FPOS=Vector((1.80,-.36,.42));fish.location=FPOS;fish.scale=(1.3,)*3;sp=sp*1.3;head=np.array(FPOS)+sp[-1]
# ------------------------------------------------------------------ WATER, splash, drops
WL=.22;gx=np.concatenate([np.linspace(-9,-3,60),np.linspace(-2.98,3.6,560),np.linspace(3.65,9,60)]);gy=np.concatenate([np.linspace(-5.5,-1.6,240),np.linspace(-1.58,1.6,300),np.linspace(1.65,9,170)]);X,Y=np.meshgrid(gx,gy);Zw=np.zeros_like(X)
for k in range(46):
    th=rng.normal(.1,.75);f=rng.uniform(2.2,17);Zw+=.020/f**.8*np.sin(f*(X*cos(th)*.55+Y*sin(th)*1.+Y*.8)+rng.uniform(0,7)+.8*np.sin(X*.9+k))
R=bear.rotation_euler.to_matrix();legs=[R@Vector((x,y,0))+bear.location for x,y in((.70,-.21),(.47,.21),(-1.0,-.23),(-.72,.23))];spx,spy=1.82,-.36
for p in legs:
    d=np.hypot(X-p.x,Y-p.y);Zw+=.020*np.sin(d*34)*np.exp(-d*3.4)*(d>.1)
d=np.hypot(X-spx,Y-spy);Zw+=.050*np.cos(d*24-1)*np.exp(-d*2.4)+.10*np.exp(-((d-.17)/.05)**2)*(1+.6*np.sin(np.arctan2(Y-spy,X-spx)*9))
idx=np.arange(X.size).reshape(X.shape);WF=np.stack([idx[:-1,:-1],idx[:-1,1:],idx[1:,1:],idx[1:,:-1]],-1).reshape(-1,4)
wm=mat('water',(.010,.034,.036),.045,IOR=1.33,Specular_IOR_Level=.75);mesh('water',np.column_stack([X.ravel(),Y.ravel(),Zw.ravel()+WL]),WF,wm)
drop=mat('drop',(1,.95,.85),.02,Transmission_Weight=.75,IOR=1.33,Emission_Color=(1,.78,.48,1),Emission_Strength=.10)
bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2);u0=bpy.context.object;UV=np.array([v.co for v in u0.data.vertices]);UF=np.array([list(p.vertices) for p in u0.data.polygons]);bpy.data.objects.remove(u0)
dv,df=[],[];nd=1500
for k in range(nd):
    if k<900:   # crown thrown up by the jump
        th=rng.uniform(0,2*pi);v=rng.gamma(2.3,.42);tm=rng.uniform(.04,.42);r0=.14+rng.random()*.06;hz=v*tm*.62;p=np.array([spx+cos(th)*(r0+hz),spy+sin(th)*(r0+hz),WL+max(.01,v*1.75*tm-4.9*tm*tm+rng.uniform(0,.10))]);s=rng.gamma(1.2,.0024)+.0012
    else:       # water streaming off the fish and flicked towards the bear
        i=int(rng.beta(1.,1.6)*(nt-1));p=np.array(FPOS)+sp[i]+np.array([rng.normal(.06,.09),rng.normal(0,.09),-abs(rng.normal(0,.16))]);s=rng.gamma(1.2,.0021)+.001
    st=rng.uniform(1,2.1);dr=nrm(rng.normal(size=3)+np.array([0,0,1.6]));W_=UV*s;W_=W_+np.outer(W_@dr,dr)*(st-1);dv.append(W_+p);df.append(UF+k*len(UV))
mesh('drops',np.concatenate(dv),np.concatenate(df),drop)
ns=420;th=rng.uniform(0,2*pi,ns);v=rng.gamma(4,.32,ns);tm=rng.uniform(.06,.30,ns);q=np.linspace(0,1,8)[None]*tm[:,None]+rng.uniform(0,.05,(ns,1));rr=.13+v[:,None]*.55*q
SP=np.stack([spx+np.cos(th)[:,None]*rr,spy+np.sin(th)[:,None]*rr,WL+v[:,None]*1.75*q-4.9*q*q],-1);SP[...,2]=np.maximum(SP[...,2],WL-.02)
curves('spray',SP,rng.gamma(1.6,.0016,(ns,1))*np.linspace(1,.25,8)[None]+.0006,np.ones(ns),drop)
# ------------------------------------------------------------------ ROCKS, grass
rk=mat('rock',(.085,.062,.048),.45)
def rock(c,r,sd):
    q=np.random.default_rng(sd);bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=5);o=bpy.context.object;v=np.array([x.co for x in o.data.vertices])
    for _ in range(26):n=nrm(q.normal(size=3));h=q.uniform(.55,.95);dd=v@n;v-=np.outer(np.clip(dd-h,0,None),n)*.92
    for f in(3,7,15):
        w=q.normal(size=(5,3))*f;v*=1+(.10/f**.7*sum(np.sin(v@a+q.uniform(0,6)) for a in w))[:,None]
    o.data.vertices.foreach_set('co',(v*np.array(r)).astype(np.float32).ravel());o.data.materials.append(rk);o.location=c;bpy.ops.object.shade_smooth();return o,v*np.array(r)+np.array(c)
RK=[((-2.02,-2.35,.06),(.62,.42,.30)),((2.42,-1.75,.05),(.40,.34,.25)),((-2.75,-1.35,.20),(.75,.55,.42)),((-2.1,-2.05,.18),(.42,.34,.22)),((2.95,.55,.22),(.70,.50,.36)),((3.35,-1.0,.2),(.42,.36,.27)),((.45,-2.5,.2),(.24,.2,.15)),((2.2,2.2,.2),(.55,.4,.3)),((-3.3,1.6,.25),(.9,.6,.55)),((1.35,-2.2,.18),(.16,.14,.15)),((-1.0,2.9,.2),(.5,.4,.3)),((4.1,2.2,.3),(.8,.6,.6))]
gp=[]
for k,(c,r) in enumerate(RK):
    _,v=rock(c,r,40+k)
    if k in(0,1,2,4,8,11):gp.append((v[v[:,2]>c[2]+r[2]*.5],{0:700,1:330,2:420,4:240,8:260,11:200}[k]))
G,Gr,Gs=[],[],[]
for v,n in gp:
    ce=v[rng.choice(len(v),9)];p=ce[rng.integers(0,9,n)]+rng.normal(0,.05,(n,3))*[1,1,.1];L=rng.uniform(.18,.62,n);b=nrm(np.column_stack([rng.normal(.12,.45,n),rng.normal(0,.35,n),np.ones(n)]));tq=np.linspace(0,1,8)[None,:,None]
    G.append(p[:,None]+b[:,None]*L[:,None,None]*tq+np.column_stack([b[:,0]*1.5+.15,b[:,1],-np.ones(n)*.75])[:,None]*(L[:,None,None]*.6)*tq**2.3);Gr.append(np.linspace(1,.15,8)[None]*rng.uniform(.0022,.0046,n)[:,None]);Gs.append(rng.uniform(.4,1.3,n))
curves('grass',np.concatenate(G),np.concatenate(Gr),np.concatenate(Gs),hairmat('grass',(.20,.11,.035),(.72,.47,.17),.45))
# ------------------------------------------------------------------ FOREST: near-black trunks, slits of dawn, amber leaves
bk=mat('bark',(.045,.028,.020),.85);tv,tf=[],[];n0=0
for k in range(150):
    y=rng.uniform(6.2,17);x=rng.uniform(-1,1)*(3.4+y*.62);r=rng.uniform(.10,.34);ln=rng.normal(0,.05,2);zz=np.linspace(-.3,11,14);q=np.linspace(0,2*pi,11)[:-1]
    for j,z in enumerate(zz):
        w=r*(1-.045*z)*(1+.9*exp(-(z+.3)*2.2));tv+= [(x+ln[0]*z+.05*sin(z*1.1+k)+w*cos(b),y+ln[1]*z+w*sin(b),z) for b in q]
    tf+=[(n0+j*10+i,n0+j*10+(i+1)%10,n0+(j+1)*10+(i+1)%10,n0+(j+1)*10+i) for j in range(13) for i in range(10)];n0+=140
mesh('trunks',tv,tf,bk)
by=np.linspace(5.2,24,70);bx=np.linspace(-20,20,160);BX,BY=np.meshgrid(bx,by);BZ=.22+np.clip((BY-5.6)*.22,0,2.2)+.10*np.sin(BX*2.1+BY)+.07*np.sin(BX*5.3-BY*2);ix=np.arange(BX.size).reshape(BX.shape)
mesh('bank',np.column_stack([BX.ravel(),BY.ravel(),BZ.ravel()]),np.stack([ix[:-1,:-1],ix[:-1,1:],ix[1:,1:],ix[1:,:-1]],-1).reshape(-1,4),mat('soil',(.040,.030,.018),.9))
def leaves(n,mt,ylo,yhi,zf,sz,seed):
    q=np.random.default_rng(seed);cl=np.column_stack([q.uniform(-1,1,150)*13,q.uniform(ylo,yhi,150),zf(q,150)]);p=cl[q.integers(0,150,n)]+q.normal(0,.55,(n,3))*[1.3,.8,.7];a1=nrm(q.normal(size=(n,3)));a2=nrm(np.cross(a1,q.normal(size=(n,3))));s=q.uniform(*sz,n)[:,None]
    v=np.stack([p-a1*s,p+a2*s*.5,p+a1*s,p-a2*s*.5],1).reshape(-1,3);mesh('leaves',v,np.arange(4*n).reshape(-1,4),mt,False)
def leafm(n,c):
    m=mat(n,c,.5);N=m.node_tree;tr=N.nodes.new('ShaderNodeBsdfTranslucent');tr.inputs[0].default_value=(*[min(1,x*1.7) for x in c],1);ad=N.nodes.new('ShaderNodeAddShader');b=N.nodes['Principled BSDF'];o=N.nodes['Material Output'];N.links.new(b.outputs[0],ad.inputs[0]);N.links.new(tr.outputs[0],ad.inputs[1]);N.links.new(ad.outputs[0],o.inputs[0]);return m
leaves(4200,leafm('l1',(.30,.12,.025)),6,15,lambda q,n:q.uniform(2.4,7,n),(.05,.13),1);leaves(15000,leafm('l2',(.028,.030,.012)),5.6,14,lambda q,n:q.uniform(2.9,8,n),(.06,.15),2);leaves(6500,leafm('l3',(.10,.052,.016)),5.4,8,lambda q,n:q.uniform(.35,1.1,n),(.04,.10),3)
def emis(n,V,fn,_=None):
    A=np.array(V,float);nu,nv=160,60;uu,vv=np.meshgrid(np.linspace(0,1,nu),np.linspace(0,1,nv));c=fn(uu,vv).reshape(-1,4);u=uu.ravel()[:,None];v=vv.ravel()[:,None]
    P=A[0]*(1-u)*(1-v)+A[1]*u*(1-v)+A[2]*u*v+A[3]*(1-u)*v;ix=np.arange(nu*nv).reshape(nv,nu);o=mesh(n,P,np.stack([ix[:-1,:-1],ix[:-1,1:],ix[1:,1:],ix[1:,:-1]],-1).reshape(-1,4),None,True,c[:,:3])
    al=o.data.attributes.new('al','FLOAT','POINT');al.data.foreach_set('value',c[:,3].astype(np.float32))
    m=bpy.data.materials.new(n);m.use_nodes=True;N=m.node_tree;N.nodes.clear();ad=N.nodes.new;ti=ad('ShaderNodeAttribute');ti.attribute_name='Col';ta_=ad('ShaderNodeAttribute');ta_.attribute_name='al';e=ad('ShaderNodeEmission');tr=ad('ShaderNodeBsdfTransparent');mx=ad('ShaderNodeMixShader');ou=ad('ShaderNodeOutputMaterial');l=N.links.new
    l(ti.outputs['Color'],e.inputs[0]);l(ta_.outputs['Fac'],mx.inputs[0]);l(tr.outputs[0],mx.inputs[1]);l(e.outputs[0],mx.inputs[2]);l(mx.outputs[0],ou.inputs[0]);o.data.materials.append(m);o.visible_shadow=False;o.visible_diffuse=False;return o
def sky(u,v):
    g=np.exp(-(((u-.70)/.20)**2+((v-.34)/.30)**2));c=np.array([.05,.033,.024])[None,None]*(1-v[...,None]*.5)+g[...,None]*np.array([3.6,2.25,1.05]);return np.dstack([c,np.ones_like(u)])
emis('sky',[(-26,25,-2),(26,25,-2),(26,25,20),(-26,25,20)],sky)
def mist(den,cx):
    def f(u,v):
        w=.6+.4*np.sin(u*17+3*np.sin(v*5))*np.sin(u*7+1);al=den*np.exp(-(v/.30)**1.6)*w*np.clip(v*14,0,1);g=np.exp(-((u-cx)/.26)**2)[...,None];return np.dstack([np.array([.040,.030,.026])+g*np.array([.50,.27,.12]),np.clip(al,0,1)])
    return f
for y,dn,h in((3.6,.30,1.9),(5.1,.42,2.6),(8.5,.5,4.0)):emis('mist%g'%y,[(-14,y,.28),(14,y,.28),(14,y,h),(-14,y,h)],mist(dn,.66))
# ------------------------------------------------------------------ LIGHT + CAMERA
def lamp(kind,n,loc,to,en,c,size=1):
    l=bpy.data.lights.new(n,kind);l.energy=en;l.color=c;o=link(n,l);o.location=loc;o.rotation_euler=(Vector(to)-Vector(loc)).to_track_quat('-Z','Y').to_euler()
    if kind=='SUN':l.angle=radians(1.2)
    else:l.size=size
    return o
sun=lamp('SUN','sun',(4.6,7.2,6.0),(0,0,.8),40,(1,.76,.48))
lc=bpy.data.collections.new('sunblock');[lc.objects.link(o) for o in bpy.data.objects if o.name.split('.')[0] in('trunks','leaves')];sun.light_linking.blocker_collection=lc
for co in lc.collection_objects:co.light_linking.link_state='EXCLUDE'
lamp('AREA','bounce',(1.2,-6,2.4),(0,0,.8),150,(1,.50,.28),4);lamp('AREA','cool',(-6,-3,3),(-.6,0,.9),40,(.45,.65,1),3)
w=bpy.data.worlds.new('w');sc.world=w;w.use_nodes=True;w.node_tree.nodes['Background'].inputs[0].default_value=(.10,.13,.17,1);w.node_tree.nodes['Background'].inputs[1].default_value=.35
cd=bpy.data.cameras.new('c');cam=link('c',cd);cam.location=(.55,-6.1,.98);cam.rotation_euler=(Vector((.26,0,.86))-cam.location).to_track_quat('-Z','Y').to_euler();cd.lens=54;cd.dof.use_dof=True;cd.dof.focus_distance=5.95;cd.dof.aperture_fstop=1.1;sc.camera=cam
sc.render.engine='CYCLES';c=sc.cycles;c.samples=SPP;c.use_denoising=True;c.max_bounces=6;c.transparent_max_bounces=12;c.sample_clamp_indirect=6;sc.cycles_curves.shape='RIBBONS'
try:
    pr=bpy.context.preferences.addons['cycles'].preferences;pr.compute_device_type='OPTIX';pr.get_devices()
    for d_ in pr.devices:d_.use=d_.type=='OPTIX'
    c.device='GPU';c.denoiser='OPTIX'
except Exception as x:print('CPU',x)
sc.view_settings.view_transform='AgX';sc.view_settings.look='AgX - Medium High Contrast';sc.render.resolution_x=WID;sc.render.resolution_y=WID*9//16;sc.render.filepath=OUT;bpy.ops.render.render(write_still=True)
