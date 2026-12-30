"""Spawning male sockeye, built from sock_a.jpg: humped back, hooked open jaws, green head, red body. x = head, z = back. metres"""
import numpy as np
L=.58;TM=.892
I=lambda t,a,b:np.interp(t,a,b)
def sm(t,a,b):
    g=np.linspace(0,1,401);v=np.interp(g,a,b);k=np.hanning(33);k/=k.sum();v=np.convolve(np.pad(v,16,mode='edge'),k,'valid');return np.interp(t,g,v)
up=lambda t:L*sm(t,[0,.1,.22,.38,.52,.62,.72,.80,.88,.95,1],[.040,.044,.066,.115,.160,.184,.168,.118,.068,.038,.019])
dn=lambda t:L*sm(t,[0,.1,.22,.38,.52,.65,.76,.84,.89,.95,1],[.040,.043,.058,.090,.108,.110,.098,.070,.022,.016,.014])
wd=lambda t:L*sm(t,[0,.1,.25,.45,.65,.76,.86,.94,1],[.014,.020,.042,.066,.074,.072,.055,.034,.016])
def centre(t,lat=0.,ver=0.):
    """body line: heading swings sideways (lat) and up-down (ver); returns points + frames"""
    g=np.linspace(0,1,401);a=lat*np.cos(pi_*g)*.5 if np.isscalar(lat) else np.interp(g,[0,.5,1],lat);b=ver*(g-.5) if np.isscalar(ver) else np.interp(g,[0,.5,1],ver);d=np.stack([np.cos(a)*np.cos(b),np.sin(a),np.sin(b)],1);p=np.cumsum(d,0)*L/400;p-=p[200]
    drop=np.clip((g-.95)/.05,0,1)**2*.018*L/.58;p[:,2]-=drop
    f=lambda A:np.stack([np.interp(t,g,A[:,i]) for i in range(3)],-1);D=f(d);D/=np.linalg.norm(D,axis=-1,keepdims=True);Y=np.stack([-D[...,1],D[...,0],0*D[...,0]],-1);Y/=np.linalg.norm(Y,axis=-1,keepdims=True);return f(p),D,Y,np.cross(D,Y)
pi_=np.pi
def surf(t,z,side,lat,ver,lift=0.):
    """point on the flank: z=-1 belly .. 1 back"""
    t=np.asarray(t,float);z=np.asarray(z,float);c,D,Y,Z=centre(t,lat,ver);h=np.where(z>0,up(t),dn(t))*z;w=wd(t)*np.sqrt(np.clip(1-np.abs(z)**2.2,0,1))+lift;return c+Z*h[...,None]+Y*(w*side)[...,None]
LAND=dict(snout=(1.,.0,-1),eye=(.848,.02,-1),gilltop=(.745,.97,-1),dorsF=(.535,1.,-1),dorsR=(.420,1.,-1),adip=(.13,1.,-1),base=(.01,.9,-1),corner=(.875,-.55,-1))
def build(mesh,mat,horn,ball,lat=.5,ver=0.,opened=26.,seed=5):
    q=np.random.default_rng(seed);nt,nu=560,240;t=np.linspace(0,1,nt);a=np.linspace(0,2*pi_,nu,endpoint=False);T,A=np.meshgrid(t,a,indexing='ij');c,D,Y,Z=centre(t,lat,ver);ca,sa=np.cos(A),np.sin(A)
    h=np.where(ca>0,up(t)[:,None],dn(t)[:,None])*np.sign(ca)*np.abs(ca)**.95;w=wd(t)[:,None]*np.sign(sa)*np.abs(sa)**.9
    bump=.0005*np.sin(T*L/.0062*pi_)*np.sin(A*34+np.floor(T*L/.0062)*pi_)*(T<.735);edge=.728+.050*np.abs(ca)**2.2;gill=np.exp(-((T-edge)/.0040)**2)*(ca>-.85)*(ca<.80);pre=np.exp(-((T-.800-.035*(ca-.1)**2)/.0035)**2)*(ca>-.6)*(ca<.35);cap_=np.sqrt(np.clip(1-(np.clip((T-.972)/.028,0,1))**2,0,1));h=h*cap_;w=w*cap_*(1-.030*gill-.018*pre)+np.sign(sa)*bump
    P=c[:,None]+Z[:,None]*h[...,None]+Y[:,None]*w[...,None];F=lambda n,m:[(i*m+j,i*m+(j+1)%m,(i+1)*m+(j+1)%m,(i+1)*m+j) for i in range(n-1) for j in range(m)]
    red=np.array([.27,.010,.014]);dred=np.array([.17,.010,.016]);pink=np.array([.48,.05,.05]);oli=np.array([.155,.165,.050]);crown=np.array([.035,.045,.034]);pale=np.array([.42,.40,.22])
    blot=.5+.5*np.sin(T*23+2.3*np.sin(A*3+1))*np.sin(A*5+3*np.sin(T*17));mix=lambda a,b,k:a*(1-k[...,None])+b*k[...,None];s=lambda x,a,b:np.clip((x-a)/(b-a),0,1)**2*(3-2*np.clip((x-a)/(b-a),0,1))
    body=mix(mix(np.broadcast_to(red,P.shape),dred,s(ca,.70,1.)*.55),pink,s(-ca,.6,1.));body=body*(.72+.5*blot+.16*q.random(P.shape[:2]))[...,None];body=body*(1.10-.42*(.5+.5*np.sin(T*L/.0062*pi_)*np.sin(A*34+np.floor(T*L/.0062)*pi_)))[...,None]
    hd=mix(mix(np.broadcast_to(oli,P.shape),crown,s(ca,.25,.75)),pale,s(-ca,.35,.9));mot=.5+.5*np.sin(T*150+3*np.sin(A*5))*np.sin(A*11+2*np.sin(T*60));hd=hd*(.62+.5*mot+.18*q.random(P.shape[:2]))[...,None];hd=mix(hd,crown*.8,s(T,.93,.98));C=mix(body,hd,s(T-edge+.010*q.random(P.shape[:2]),.000,.016));C=C*(1-.55*gill-.35*pre)[...,None]
    C=np.where(((T>TM+.012)&(ca<-.72))[...,None],np.array([.10,.018,.018]),C)
    m=mat('fish',rough=.34,attr='Col',Specular_IOR_Level=.55,Coat_Weight=.22,Coat_Roughness=.16);ob=[mesh('fish',P.reshape(-1,3),F(nt,nu),m,colr=C.reshape(-1,3))]
    # lower jaw, hinged at the mouth corner, hooked up at the tip
    n2=60;g=np.linspace(0,1,n2);hin,Dh,Yh,Zh=[x[0] for x in centre(np.array([TM-.045]),lat,ver)];o_=np.radians(opened);dj=Dh*np.cos(o_)-Zh*np.sin(o_);zj=Zh*np.cos(o_)+Dh*np.sin(o_);LJ=.148*L
    base=hin-Zh*L*.052;jc=base+dj*(g*LJ)[:,None]+zj*(L*.020*np.clip((g-.78)/.22,0,1)**2)[:,None];th=L*I(g,[0,.3,.8,.95,1],[.040,.028,.018,.017,.006]);wj=L*I(g,[0,.3,.8,1],[.046,.034,.020,.007]);B=np.linspace(0,2*pi_,40,endpoint=False);cb,sb=np.cos(B),np.sin(B)
    JP=jc[:,None]+zj*((np.where(cb>0,.42,1.)*cb)[None]*th[:,None])[...,None]+Yh*(sb[None]*wj[:,None])[...,None];G,_=np.meshgrid(g,B,indexing='ij');CB=np.broadcast_to(cb,G.shape);jcol=mix(mix(np.broadcast_to(oli*1.1,JP.shape),pale,s(-CB,.3,.9)),crown,s(G,.75,.95));jcol=np.where((CB>.35)[...,None],np.array([.20,.035,.03]),jcol);ob.append(mesh('fjaw',JP.reshape(-1,3),F(n2,40),m,colr=jcol.reshape(-1,3)))
    iv=mat('ftooth',(.75,.70,.55),.3)
    for sd in(-1,1):
        for k in range(8):
            f=k/7;i=int((.25+.72*f)*(n2-1));ob.append(horn(jc[i]+zj*th[i]*.35+Yh*sd*wj[i]*.80,zj+.1*dj,-dj*.7,.0045+.0060*(f>.8)*q.uniform(.6,1),.0013,iv));tt=TM+.02+.082*f;p=surf(tt,-.75,sd,lat,ver);ob.append(horn(p,-Zh,-Dh*.7,.0040+.0060*(f>.8)*q.uniform(.6,1),.0012,iv))
        e=surf(.848,.02,sd,lat,ver);_,De,Ye,Ze=[x[0] for x in centre(np.array([.848]),lat,ver)];nn=Ye*sd;R=np.stack([De,Ye,Ze],1)
        ob.append(ball(e-nn*.0012,(.0088,.0042,.0082),mat('iris',(.40,.24,.05),.12,Coat_Weight=1.),R=R));ob.append(ball(e+nn*.0015,(.0054,.0025,.0054),mat('pupil',(.004,.004,.004),.04),R=R));ob.append(ball(e-nn*.0032,(.0118,.0042,.0108),mat('orbit',(.025,.028,.018),.3),R=R))
    # fins: rays fanned from a base line, webbing between them
    def fin(b0,b1,tips,rays,c0,c1,c2,fray=.05,curl=0.):
        K=rays*2+1;v=np.linspace(0,1,K);tips=np.asarray(tips,float);e=np.linspace(0,1,len(tips));E=np.stack([np.interp(v,e,tips[:,i]) for i in range(3)],1);Bs=b0+(b1-b0)*v[:,None];ray=(np.arange(K)%2==0);E=Bs+(E-Bs)*(np.where(ray,1,1-fray)*(1+q.normal(0,.012,K)))[:,None];R_=9;r=np.linspace(0,1,R_);nm=np.cross(b1-b0,E.mean(0)-Bs.mean(0));nm=nm/(np.linalg.norm(nm)+1e-9);ln=np.linalg.norm(E-Bs,axis=1)
        X=Bs[None]+(E-Bs)[None]*r[:,None,None]+nm*(np.where(ray,.0011,-.0004)[None,:,None])+nm*(curl*ln[None,:]*r[:,None]**2)[...,None];cc=np.stack([np.interp(r,[0,.45,1],[c0[i],c1[i],c2[i]]) for i in range(3)],1)[:,None]*np.where(ray,.62,1.15)[None,:,None];return mesh('fin',X.reshape(-1,3),[(i*K+j,i*K+j+1,(i+1)*K+j+1,(i+1)*K+j) for i in range(R_-1) for j in range(K-1)],fm,True,np.broadcast_to(cc,X.shape).reshape(-1,3))
    fm=mat('finm',(.4,.1,.06),.35,attr='Col',Transmission_Weight=.35);fr=lambda t_:[x[0] for x in centre(np.array([t_]),lat,ver)]
    def median(t0,t1,s_,pts,*a,**k):
        z=.93*s_;b0,b1=surf(t0,z,0,lat,ver),surf(t1,z,0,lat,ver);c_,D_,Y_,Z_=fr((t0+t1)/2);return fin(b0,b1,[ (b0+b1)/2+D_*x*L+Z_*s_*y*L for x,y in pts],*a,**k)
    rd,rl,ye=(.40,.03,.03),(.50,.09,.06),(.42,.30,.12)
    ob+=[median(.535,.420,1,[(.025,.058),(-.025,.066),(-.080,.040),(-.090,.020)],11,rd,rl,(.45,.20,.12)),median(.145,.115,1,[(.005,.02),(-.02,.032),(-.04,.022)],4,rd,rl,rl),median(.27,.17,-1,[(.02,.075),(-.03,.08),(-.09,.035)],11,rd,rl,(.45,.24,.15))]
    for sd in(-1,1):
        for t0,t1,z,ln,out,c_ in((.735,.705,-.62,.125,.55,(oli,rl,ye)),(.475,.435,-.86,.105,.45,(rd,rl,ye))):
            b0,b1=surf(t0,z,sd,lat,ver),surf(t1,z,sd,lat,ver);_,D_,Y_,Z_=fr(t0);dr=-D_*.75+Y_*sd*out-Z_*.55;wv=-D_*.35-Z_*-.7;m0=(b0+b1)/2;ob.append(fin(b0,b1,[m0+(dr*(1-.45*k)+wv*(k-.35)*.55)*ln*L*1.1 for k in np.linspace(0,1,5)],9,*c_,curl=.12*sd))
    c_,D_,Y_,Z_=fr(0.);b0,b1=c_+Z_*up(0.)*.98+D_*.012,c_-Z_*dn(0.)*.98+D_*.012;ob.append(fin(b0,b1,[c_-D_*x*L+Z_*y*L for x,y in((.165,.150),(.150,.090),(.118,.040),(.108,0),(.118,-.040),(.150,-.090),(.165,-.150))],15,(.34,.05,.03),(.40,.22,.07),(.24,.21,.08),curl=.10))
    for o in ob[1:]:o.parent=ob[0]
    return ob[0]
