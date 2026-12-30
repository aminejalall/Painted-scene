"""Brown bear as a system of layers: BONES -> MUSCLES -> FAT/SKIN -> FUR.  metres, x forward, y left, z up.
Head measured from photos with eye spacing (12 cm) as the ruler; origin of head space = midpoint between the eyes."""
import numpy as np
from math import *
V=lambda *a:np.array(a,float)
nrm=lambda v:v/(np.linalg.norm(v,axis=-1,keepdims=True)+1e-9)
def rotY(d):c,s=cos(radians(d)),sin(radians(d));return np.array([[c,0,s],[0,1,0],[-s,0,c]])     # +d tips nose down
def rotZ(d):c,s=cos(radians(d)),sin(radians(d));return np.array([[c,-s,0],[s,c,0],[0,0,1]])
GOLD=V(1.25,1.08,.92);MIDB=V(.85,.72,.62);DARK=V(.36,.29,.26);CHK=V(1.18,.95,.76);PALE=V(1.25,1.20,1.15)
KB=.80
def build(pose='lunge',opened=24.,pitch=12.,yaw=0.):
    J=dict(hipL=V(-.55,.17,.92),kneeL=V(-.28,.25,.62),ankL=V(-.52,.23,.34),toeL=V(-.30,.24,.27),hipR=V(-.55,-.17,.92),kneeR=V(-.50,-.25,.53),ankR=V(-.80,-.22,.31),toeR=V(-.60,-.23,.20),
      shR=V(.38,-.20,.98),elR=V(.24,-.255,.68),wrR=V(.36,-.24,.32),toR=V(.47,-.24,.25),shL=V(.44,.20,.98),elL=V(.62,.275,.72),wrL=V(.965,.25,.82),toL=V(1.085,.245,.765),E0=V(1.10,0,1.20))
    if pose=='stand':
        J.update(kneeR=V(-.30,-.25,.62),ankR=V(-.55,-.22,.34),toeR=V(-.34,-.23,.27),shL=V(.38,.20,.98),elL=V(.24,.255,.68),wrL=V(.36,.24,.32),toL=V(.47,.24,.25),E0=V(1.08,0,1.34))
    Rh=rotZ(yaw)@rotY(pitch);H=lambda x,y,z:J['E0']+Rh@V(x,y,z);hinge=V(-.125,0,-.088);Rj=rotY(opened);HJ=lambda x,y,z:J['E0']+Rh@(hinge+Rj@(V(x,y,z)-hinge))
    B,M,S,SUB=[],[],[],[]
    def frame(d):d=nrm(d);l=np.cross([0,0,1],d);l=nrm(l) if np.linalg.norm(l)>1e-3 else V(0,1,0);return np.stack([d,l,np.cross(d,l)],1)
    def ell(Q,c,r,k,g,R=None):Q.append(dict(t='e',c=np.asarray(c,float),r=V(*r),R=np.eye(3) if R is None else R,k=k,g=g))
    def cap(Q,a,b,ra,rb,k,g,sy=1.):Q.append(dict(t='c',a=np.asarray(a,float),b=np.asarray(b,float),ra=ra,rb=rb,sy=sy,k=k,g=g))
    def mus(a,b,r,g,flat=1.,k=.03):a,b=np.asarray(a,float),np.asarray(b,float);ell(M,(a+b)/2,(np.linalg.norm(b-a)/2+.03,r*flat,r),k,g,frame(b-a))
    # G: region -> fur direction, length, tint
    G={'back':(V(-1,0,-.05),.058,GOLD),'hump':(V(-1,0,.05),.074,GOLD*1.05),'flank':(V(-.85,0,-.5),.062,MIDB*1.1),'belly':(V(-.8,0,-.6),.070,MIDB*.75),'rump':(V(-.7,0,-.75),.062,MIDB),'chest':(V(-.35,0,-.95),.070,MIDB*.8),
       'neck':(V(-1,0,-.3),.056,GOLD*.95),'throat':(V(-.6,0,-.8),.056,MIDB*.75),'foot':(V(1,0,-.3),.030,DARK*.8)}
    # ---------------- trunk
    sp=[V(-.70,0,1.04),V(-.42,0,1.14),V(-.10,0,1.17),V(.20,0,1.16),V(.42,0,1.12),V(.68,0,1.16),J['E0']+Rh@V(-.22,0,-.02)]
    for a,b in zip(sp[:-1],sp[1:]):cap(B,a,b,.026,.026,.01,'back')
    for i in range(11):
        x=-.24+.058*i;w=.17+.06*sin(pi*i/11)
        q=[V(x+.02-.05*(1-cos(t))/2,w*sin(t),.985+.175*cos(t)) for t in np.linspace(0,pi,9)]
        for s in(1,-1):[cap(B,a*V(1,s,1),b*V(1,s,1),.009,.009,.003,'flank') for a,b in zip(q[:-1],q[1:])]
    cap(B,V(-.62,.14,1.02),V(-.62,-.14,1.02),.045,.045,.02,'rump')
    ell(M,(.10,0,.985),(.43,.225,.265),.05,'flank')
    for s in(1,-1):
        mus((-.45,.055*s,1.16),(.30,.06*s,1.20),.055,'back');mus((-.28,.21*s,.98),(.30,.20*s,1.05),.085,'flank',.55);mus((.55,.07*s,.78),(.10,.09*s,.72),.085,'chest')
        mus((.05,.07*s,1.24),(.45,.06*s,1.24),.105,'hump',.85);mus((.30,.09*s,1.20),(.92,.075*s,1.23),.095,'neck');mus((.45,.12*s,1.00),(.93,.09*s,1.09),.080,'throat')
    ell(S,(-.26,0,.93),(.42,.275,.270),.10,'belly');ell(S,(.06,0,1.0),(.46,.29,.30),.10,'flank');ell(S,(-.58,0,1.0),(.27,.27,.255),.10,'rump');ell(S,(-.20,0,1.13),(.50,.19,.13),.09,'back');ell(S,(.22,0,1.23),(.28,.155,.165),.09,'hump')
    cap(S,V(.40,0,1.11),J['E0']+Rh@V(-.25,0,-.095),.245,.178,.09,'neck');cap(S,V(.45,0,.95),J['E0']+Rh@V(-.19,0,-.17),.19,.120,.08,'throat')
    # ---------------- limbs
    paws=[]
    for s,n in((1,'L'),(-1,'R')):
        sh,el,wr,to,hp,kn,an,te=[J[q+n] for q in('sh','el','wr','to','hip','knee','ank','toe')];sc=V(.20,.11*s,1.30)
        ua=nrm(el-sh);G['ua'+n]=(ua+V(-.35,0,-.2),.055,MIDB*.75);fa=nrm(wr-el);G['fa'+n]=(fa+V(-.15,0,-.35),.046,DARK*1.05);G['sc'+n]=(V(-.55,0,-.85),.070,GOLD*.85)
        th=nrm(kn-hp);G['th'+n]=(th+V(-.4,0,-.3),.056,MIDB*.75);sk=nrm(an-kn);G['sk'+n]=(sk+V(0,0,-.3),.045,DARK*1.05)
        cap(B,sc,sh,.05,.026,.015,'sc'+n,1.);cap(B,sh,el,.032,.030,.01,'ua'+n);cap(B,el+(el-wr)*.12,wr,.022,.022,.01,'fa'+n);cap(B,hp,kn,.034,.032,.01,'th'+n);cap(B,kn,an,.027,.023,.01,'sk'+n);cap(B,an,te,.022,.016,.01,'foot')
        out=V(0,.045*s,0);f=nrm(np.cross(ua,V(0,1,0)));bck=-f*np.sign((-f)@V(-1,0,.0) or 1)
        mus(sc+out,sh+out*1.2+ua*.05,.080,'sc'+n);mus(sh+out,sh+ua*.20+out,.078,'ua'+n);mus(sc+V(-.10,.03*s,-.14),el+V(-.03,0,.03),.088,'ua'+n);mus(sh+V(.05,0,0),el+fa*.05+V(.03,0,.02),.055,'ua'+n)
        mus(el+out*.4,el+fa*.27+out*.4,.062,'fa'+n);mus(el-out*.3,el+fa*.28-out*.2,.056,'fa'+n)
        mus(V(-.68,.12*s,1.08),hp+th*.15+out,.125,'th'+n);mus(hp+V(.05,.02*s,0),kn+out*.3,.110,'th'+n);mus(V(-.72,.13*s,.98),kn+sk*.10+V(-.05,0,0),.098,'th'+n);mus(kn-sk*.02+V(-.02,0,0),kn+sk*.24+V(-.03,0,0),.064,'sk'+n)
        cap(S,sh,el,.120,.095,.06,'ua'+n);cap(S,el,wr,.084,.066,.05,'fa'+n);cap(S,hp,kn,.165,.108,.08,'th'+n);cap(S,kn,an,.090,.062,.05,'sk'+n)
        for a,b,w,hi,cl,front in((wr,to,.088,.058,.082,True),(an,te,.076,.050,.050,False)):
            d=nrm(b-a);R=frame(d);l,u=R[:,1],R[:,2];g='p'+n+('f' if front else 'h');G[g]=(d-u*.55,.036,DARK*.72)
            c=a+d*(.055 if front else .10);ell(S,c+u*.004,(.105 if front else .15,w,hi),.04,g,R);G[g+'s']=(V(0,0,-1),0.,DARK)
            tips=[];sp_=.0365 if front else .031
            for i in range(5):
                o=(i-2);fwd=(.142 if front else .215)-.010*abs(o)**1.7;tc=a+d*fwd+l*o*sp_-u*(.012+.003*o*o);ell(S,tc,(.042,.0215,.034),.016,g,R);tips.append((tc+d*.026+u*.006,d,l*o,u))
                ell(S,tc-u*.026-d*.004,(.022,.0155,.013),.006,'pad',R)
            ell(S,a+d*(.068 if front else .10)-u*(hi*.74),(.050 if front else .125,w*.80,.022),.008,'pad',R);paws.append((tips,cl,front))
    # the running and charging photos: head = 1/4 of the body length, so the body shrinks around a full-size head
    for Q in(B,M,S):
        for o in Q:
            for q in('c','r','a','b','ra','rb','k'):
                if q in o:o[q]=o[q]*KB
    for q in list(J):J[q]=J[q]*KB
    paws=[([(p*KB,d,o*KB,u) for p,d,o,u in t],cl,f) for t,cl,f in paws]
    # ---------------- head: broad cranium + heavy temporalis and masseter, short deep wedge muzzle
    hd=lambda v:Rh@V(*v)
    G['crown']=(hd((-1,0,.28)),.028,CHK);G['muz']=(hd((-1,0,.35)),.0065,PALE);G['lip']=(hd((-1,0,-.25)),.007,PALE*.8);G['chin']=(hd((-1,0,-.35)),.013,CHK*.8);G['pad']=(V(0,0,-1),0.,DARK)
    ell(B,H(-.125,0,-.005),(.112,.078,.068),.02,'crown',Rh);cap(B,H(-.03,0,-.05),H(.055,0,-.10),.046,.032,.02,'muz')
    for s in(1,-1):cap(B,H(-.16,.085*s,-.05),H(-.03,.085*s,-.055),.012,.012,.01,'crown');cap(B,HJ(-.125,.085*s,-.09),HJ(.05,.022*s,-.145),.020,.014,.01,'chin')
    ell(S,H(-.128,0,.006),(.122,.130,.086),.05,'crown',Rh);cap(S,H(-.032,0,-.052),H(.048,0,-.099),.064,.049,.035,'muz',1.04);ell(S,H(.054,0,-.100),(.042,.047,.038),.02,'muz',Rh)
    cap(S,HJ(-.125,0,-.115),HJ(.036,0,-.149),.072,.035,.03,'chin',1.15)
    for s,n in((1,'L'),(-1,'R')):
        G['chk'+n]=(hd((-.80,.70*s,-.45)),.047,CHK);G['jwl'+n]=(hd((-.70,.60*s,-.65)),.060,CHK*.92);G['tmp'+n]=(hd((-.85,.55*s,.30)),.034,CHK);G['ear'+n]=(hd((-.25,.25*s,1)),.024,CHK*.95);G['brow'+n]=(hd((-1,.25*s,.75)),.011,CHK)
        a,b=H(-.15,.075*s,.05),H(-.06,.095*s,-.04);mus(a,b,.060,'tmp'+n);mus(H(-.055,.105*s,-.055),HJ(-.115,.100*s,-.150),.058,'chk'+n)
        ell(S,H(-.120,.100*s,-.075),(.092,.078,.098),.05,'chk'+n,Rh);ell(S,H(-.175,.108*s,-.125),(.090,.080,.100),.06,'jwl'+n,Rh);ell(S,H(-.036,.047*s,.012),(.044,.034,.023),.028,'brow'+n,Rh);ell(S,H(.032,.034*s,-.130),(.048,.027,.027),.016,'lip',Rh)
        a=radians(-30*s);Re=Rh@np.array([[1,0,0],[0,cos(a),-sin(a)],[0,sin(a),cos(a)]]);ell(S,H(-.186,.146*s,.088),(.027,.043,.047),.022,'ear'+n,Re)
        SUB.append((H(-.160,.153*s,.097),V(.020,.027,.031),Re,.010));SUB.append((H(.016,.072*s,-.001),V(.014,.012,.009),Rh,.010))
    if opened>5:
        mid=Rh@rotY(opened*.5+17);SUB.insert(0,(J['E0']+Rh@(hinge+rotY(opened*.5)@V(.125,0,-.040)),V(.112,.040,.006+.105*sin(radians(opened))),mid,.010))
    else:SUB.insert(0,(H(5,5,5),V(.01,.01,.01),Rh,.01))
    return dict(J=J,Rh=Rh,H=H,HJ=HJ,B=B,M=M,S=M+S,SUB=SUB,G=G,paws=paws,opened=opened)
def dell(p,c,r,R):
    q=(p-c)@R;k0=np.linalg.norm(q/r,axis=-1);k1=np.linalg.norm(q/(r*r),axis=-1);return k0*(k0-1)/np.maximum(k1,1e-6)
def dist(p,o):
    if o['t']=='e':return dell(p,o['c'],o['r'],o['R'])
    a,b=o['a'],o['b'];d=b-a;t=np.clip(((p-a)@d)/(d@d),0,1)[...,None];q=p-a-d*t
    if o['sy']!=1:l=nrm(np.cross([0,0,1],d));q=q-(q@l)[...,None]*l*(1-1/o['sy'])
    return np.linalg.norm(q,axis=-1)-(o['ra']+(o['rb']-o['ra'])*t[...,0])
def field(prims,subs,lo,hi,h):
    n=np.ceil((hi-lo)/h).astype(int);F=np.full(n,.12,np.float32);ax=[lo[i]+h*np.arange(n[i]) for i in range(3)]
    def box(c0,c1,m):
        s=[slice(max(0,int((c0[i]-m-lo[i])/h)),max(0,min(n[i],int((c1[i]+m-lo[i])/h)+2))) for i in range(3)];return tuple(s),np.stack(np.meshgrid(*[ax[i][s[i]] for i in range(3)],indexing='ij'),-1)
    for o in prims:
        if o['t']=='e':r=np.sqrt(((o['R']*o['r'])**2).sum(1));c0,c1=o['c']-r,o['c']+r
        else:rr=max(o['ra'],o['rb'])*max(1,o['sy']);c0,c1=np.minimum(o['a'],o['b'])-rr,np.maximum(o['a'],o['b'])+rr
        s,g=box(c0,c1,min(.11,.02+o['k']));
        if not g.size:continue
        d=dist(g,o);f=F[s];k=o['k'];q=np.clip(.5+.5*(f-d)/k,0,1);F[s]=np.minimum(.12,f*(1-q)+d*q-k*q*(1-q))
    for c,r,R,k in subs:
        s,g=box(c-r.max(),c+r.max(),.03)
        if not g.size:continue
        d=-dell(g,c,r,R);f=F[s];q=np.clip(.5+.5*(d-f)/k,0,1);F[s]=f*(1-q)+d*q+k*q*(1-q)
    return F
def attrs(b,p):
    D=np.stack([dist(p,o) for o in b['S']],1);w=np.exp(-(D-D.min(1,keepdims=True))/.012);w/=w.sum(1,keepdims=True);g=[b['G'][o['g']] for o in b['S']]
    pad=w@np.array([1.*(o['g']=='pad') for o in b['S']]);return nrm(w@nrm(np.stack([x[0] for x in g]))),w@np.array([x[1] for x in g]),w@np.stack([x[2] for x in g]),pad
