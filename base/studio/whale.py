"""The Breach: the mixed method. Whale, boat and men are sculpted in metres, the bridge gives light and position, everything you see is painted.   python whale.py out.png"""
import sys, cv2
from clay import *; from coat import *; from bridge import *; from score import scale_check
# everything in metres. humpback 13.5 m, boat 4.4 m, people 1.7 m, all 24-26 m from the camera
XS=np.array([0,.25,.8,1.7,3,4.5,6,8,10,12,13]);TOP=np.array([-.02,.14,.36,.62,.95,1.22,1.28,1.08,.72,.38,.28]);BOT=np.array([-.16,-.55,-.98,-1.42,-1.75,-1.82,-1.62,-1.12,-.60,-.14,.02]);W=np.array([.16,.52,.92,1.28,1.52,1.60,1.48,1.10,.66,.32,.16])
ip=lambda A,x:np.interp(x,np.linspace(0,13,200),spline(np.column_stack([XS,A]),2000)[np.searchsorted(spline(np.column_stack([XS,A]),2000)[:,0],np.linspace(0,13,200)).clip(0,1999),1])
def skinpt(x,a,s=1,out=0.):x=np.asarray(x,float);t,b,w=ip(TOP,x),ip(BOT,x),ip(W,x);m,h=(t+b)/2,(t-b)/2;return np.column_stack([x,s*(w+out)*np.sin(a),m-(h+out)*np.cos(a)])   # a: 0 belly, pi back
c=Clay();c.rails(np.column_stack([XS,0*XS,TOP]),np.column_stack([XS,0*XS,BOT]),W,.3,2.1)
c.lump((8.1,0,1.12),(.75,.16,.26),.35)
mouth=np.array([(.02,1.62),(.6,1.66),(1.5,1.62),(2.4,1.50),(3.0,1.34),(3.35,1.10)])
for s in(1,-1):
    c.stroke(skinpt(mouth[:,0],mouth[:,1],s),.16,-.10,1.1);c.stroke(skinpt(mouth[:,0],mouth[:,1]-.12,s),.22,.05)
    c.lump(skinpt([3.45],[1.62],s)[0],(.30,.16,.20),.15)
    for k in range(13):a=.06+k*.112;x=np.linspace(.35+.05*k,7.4-.12*k-.035*k*k*.6,22);c.stroke(skinpt(x,a+0*x+.02*np.sin(x*1.3+k),s),.075,-.055,.8,taper=True)
    r=np.random.default_rng(4)
    for x,a in[(.35,2.2),(.6,2.65),(.75,2.0),(1.05,2.4),(1.2,2.9),(1.5,2.1),(1.7,2.6),(2.1,2.9),(.5,1.35),(.9,1.3),(1.35,1.36),(1.8,1.3)]:c.lump(skinpt([x],[a],s)[0],(.10*r.uniform(.8,1.2),)*3,.10)
c.stroke([(1.6,0,.60),(2.4,0,.80),(3.0,0,.95)],.25,.06)
bp,bf=c.mesh(.055,2)
def flip(s,lift):
    # knobbly leading edge, long and slightly curved: a third of the body
    t=np.linspace(0,1,12);u=t*4.3;le=np.column_stack([.55*t**2*1.5-.30*np.sin(t*2.6),u,0*t]);ch=.95*(1-t)**.55*(1-.25*t)+.10;tr=le+np.column_stack([ch,0*t,0*t]);f=Clay().rails(le,tr,.13*(1-.7*t)+.02,.05,2.,side=(0,0,1))
    for i,y in enumerate((.9,1.4,1.85,2.3,2.7,3.1,3.45,3.8)):j=np.interp(y,u,np.arange(12));l=np.array([np.interp(j,np.arange(12),le[:,k]) for k in range(3)]);f.lump(l+V(.04,0,0),(.13-.008*i,.15,.08),.10)
    p,q=f.mesh(.04,1);a,b=lift;Rx=np.array([[1,0,0],[0,np.cos(a),-np.sin(a)],[0,np.sin(a),np.cos(a)]]);Rz=np.array([[np.cos(b),-np.sin(b),0],[np.sin(b),np.cos(b),0],[0,0,1]]);p=p@Rx.T@Rz.T
    if s<0:p=p*[1,-1,1];q=q[:,::-1]
    return p+skinpt([4.1],[1.12],s,-.12)[0],q
FL=[flip(1,(-.10,-.55)),flip(-1,(.22,-.22))]
ROLL=0.
def pose(p):
    x=p[:,0];k=.055;th=k*x;cx=np.where(True,np.sin(th)/k,0);cz=(1-np.cos(th))/k;q=np.column_stack([cx+p[:,2]*-np.sin(th)*-1,p[:,1],-cz+p[:,2]*np.cos(th)])          # arched back
    a=np.radians(ROLL);q=np.column_stack([q[:,0],q[:,1]*np.cos(a)-q[:,2]*np.sin(a),q[:,1]*np.sin(a)+q[:,2]*np.cos(a)])   # roll
    b=np.radians(66);d=V(-np.cos(b)*.80,np.cos(b)*.15,np.sin(b));d=nrm(d);f=-d;y=nrm(np.cross(V(-.80,.15,0)[[0,1,2]]*0+V(0,0,1),f));z=np.cross(f,y);return q[:,:1]*f+q[:,1:2]*y+q[:,2:]*z
O=V(-3.6,25,8.9);want=nrm(V(-.62,-.75,.1));ROLL=max(range(-180,180,5),key=lambda k:(globals().__setitem__('ROLL',k),float(np.diff(pose(np.array([[0,0,0.],[0,0,-1.]])),axis=0)[0]@want))[1])
def whale_col(p,x,a):
    n=noise(p,1.1,3,4);belly=1-smooth(.75,1.35,a+n*.45);sc=noise(p*[1,3,1],4,9,3);col=np.array([44,46,52.])+(np.array([214,204,190])-[44,46,52])*(belly*smooth(9,6,x)*np.clip(.75+.5*n,0,1))[:,None];return np.clip(col*(1+.12*sc)[:,None],8,240)
aa=np.arccos(np.clip(-(bp[:,2]-(ip(TOP,bp[:,0])+ip(BOT,bp[:,0]))/2)/((ip(TOP,bp[:,0])-ip(BOT,bp[:,0]))/2+1e-6),-1,1));bc=whale_col(bp,bp[:,0],aa)
wp=[Part('whale',pose(bp)+O,bf,bc,.1,0,None,1.)]
for p,q in FL:n=noise(p,1.6,5,3);wp.append(Part('whale',pose(p)+O,q,np.where((n>.18)[:,None],(70,68,70),(206,198,186)),.1,.3,None,.8))
# boat, clinker built, and two people
def at(p,o,yaw):c_,s_=np.cos(yaw),np.sin(yaw);return np.asarray(p)@np.array([[c_,s_,0],[-s_,c_,0],[0,0,1]])+o
BO=V(4.6,23.5,-.02);BY=np.radians(196);t=np.linspace(-1,1,9);bx=t*2.2;ht=.50+.20*t**2+.10*np.clip(t,0,1)**2;hb=-.16+.30*np.abs(t)**4;hw=.78*np.clip(1-np.abs(t)**2.6,0,1)**.7+.05
h=Clay().rails(np.column_stack([bx,0*t,ht]),np.column_stack([bx*.94,0*t,hb]),hw,.02,2.4);h.rails(np.column_stack([bx*.86,0*t,ht+.5]),np.column_stack([bx*.80,0*t,hb+.10]),np.maximum(hw*np.clip(1.25-np.abs(t)**2*.75,0,1)-.07,.05),.01,2.4,cut=True)
hp,hf=h.mesh(.03,1);k=((hp[:,2]-np.interp(hp[:,0],bx,hb))/(np.interp(hp[:,0],bx,ht)-np.interp(hp[:,0],bx,hb))*5)%1;hc=np.array([126,78,48])*(.72+.5*k)[:,None]*(1+.2*noise(hp*[1,4,6],3,2,3))[:,None]
bt=[Part('boat',at(hp,BO,BY),hf,hc,.1,0,None,.35)]
for x in(-1.1,.1,1.1):p,q=box((x,0,.30),(.13,.66,.02));bt.append(Part('boat',at(p,BO,BY),q,(120,78,50),.1))
def man(x,lean,coat,hat,arms):
    P=Clay();P.loft([(x,0,.34,.20,.17,.17),(x+lean*.15,0,.60,.19,.14,.15),(x+lean*.35,0,.86,.22,.13,.14),(x+lean*.45,0,.98,.10,.08,.08)],.05,up=(1,0,0));P.loft([(x,.10,.36,.09,.08,.08),(x+.45,.13,.40,.075,.07,.07),(x+.52,.14,.10,.06,.06,.06)],.04,mirror=True)
    for a in arms:P.loft([(*q,r_,r_,r_) for q,r_ in zip(a,(.075,.062,.05))],.03)
    o=[(*P.mesh(.02,1),coat)];hd=V(x+lean*.52,0,1.14);o.append((*Clay().lump(hd,(.095,.078,.118),.01).lump(hd+[.09,0,-.01],(.022,.018,.03),.02).mesh(.01),(196,128,92)));o.append((*Clay().lump(hd+[-.01,0,.07],(.115,.10,.075),.02).lump(hd+[.01,0,.045],(.17,.15,.014),.01).mesh(.01),hat))
    for a in arms:o.append((*Clay().lump(a[-1],(.045,.04,.05),.01).mesh(.01),(196,128,92)))
    return [Part('men',at(p,BO,BY),q,k_,.25,.3) for p,q,k_ in o]
bt+=man(-.95,-.25,(58,96,108),(70,52,40),[[(-1.02,.22,.84),(-.80,.42,.66),(-.62,.62,.62)],[(-1.02,-.22,.84),(-.80,-.42,.66),(-.62,-.62,.62)]])+man(.45,.05,(150,92,48),(52,44,42),[[(.46,.22,.86),(.44,.44,1.00),(.42,.50,1.34)],[(.46,-.22,.84),(.62,-.40,.72),(.66,-.56,.62)]])
for s in(1,-1):p,q=tube([(-.62,s*.62,.62),(-.55,s*.95,.50),(-.30,s*2.1,.10),(-.25,s*2.4,-.05)],[.022,.022,.022,.07],8);bt.append(Part('boat',at(p,BO,BY),q,(170,116,72),.1))
CAMS=Cam((0,0,1.7),(0,10,1.7),35,1280,720,0,0,(0,.115));f=Frame(1280,720,1.5,seed=8);A=np.ones((f.H,f.W),np.float32);r=f.r;HZ=360+.115*1280
SUN=nrm(V(.62,.95,.42));g=Guide(f,CAMS,wp+bt,SUN,key=(5.6,4.0,2.3),sky=(.42,.38,.36),ground=(.16,.20,.20),fill=(V(-.6,-1,.5),(.42,.30,.22)),soft=.02)
# sky: one burst of light in heavy cloud, behind the boat side
sx,sy=930,330;d=np.hypot((f.X-sx)/330,(f.Y-sy)/170);n=f.noise((300,70),5,3)+.35*f.noise((90,26),4,9);cl=np.clip(.5+.55*n+.35*(d-1),0,1);gl=np.exp(-d**2*1.1);base=np.stack([30+250*gl,26+205*gl,25+140*gl],-1)*(1-.80*cl[...,None])+np.float32((40,33,31))*cl[...,None]*.9;e=np.exp(-((cl-.45)/.10)**2)*np.exp(-d*.9);base+=e[...,None]*np.float32((120,80,44));f.C[:]=np.clip(f._flat(np.clip(base,3,252).astype(np.float32),7),0,250);f.strokes(A*(f.Y<HZ),1500,(90,13),lambda x,y:-6+12*np.sin(x/200),9,.5,hue=(1,.8,.6))
# sea: flat perspective, marks shrink towards the horizon
sea=(f.Y>HZ).astype(np.float32);dep=np.clip((f.Y-HZ)/(720-HZ),0,1);sw=f.noise((420,40),3,4)*.5+.5;S=np.stack([20+18*sw,40+20*sw,44+18*sw],-1)*(1-.35*dep[...,None]);path=np.exp(-((f.X-sx)/(90+330*dep))**2)*(1-.55*dep);S+=path[...,None]*np.float32((150,104,56));f.C+=(S.astype(np.float32)-f.C)*sea[...,None]
def waves(y0,y1,n):
    for y in np.sort(r.uniform(y0,y1,n)):
        t=(y-HZ)/(720-HZ);x=r.uniform(-40,1320);l=(10+150*t)*r.uniform(.4,1.5);h=(1+13*t)*r.uniform(.5,1.3);p=np.exp(-((x-sx)/(80+300*t))**2);k=r.random();c=(250,206,140) if k<.55*p else (96,116,112) if k<.30 else (12,24,28) if k<.75 else (52,74,74);f.line([(x-l/2,y+h*.2),(x-l*.2,y-h*.3),(x+l*.15,y-h*.1),(x+l/2,y+h*.35)],[.2,h*.7,h,.2],c,r.uniform(.35,.8))
waves(HZ+1,720,2600)
WY=lambda dist:HZ+1.7/dist*1280*35/36
# reflections, broken by the waves
for i in range(420):
    a=r.random();x,y=(r.normal(425,70),WY(25)+abs(r.normal(0,60))) if a<.6 else (r.normal(712,75),WY(23.5)+abs(r.normal(0,16)));l=r.uniform(20,70);f.line([(x-l/2,y),(x,y-1.5),(x+l/2,y+.8)],[.3,r.uniform(1.5,5),.3],(18,22,25) if a<.9 else (84,54,36),.7)
g.under('whale',planes=4.5);g.under('boat','men',planes=4)
wm=g.mask('whale');f.strokes(wm,900,(26,4),lambda x,y:-66+.05*(x-400),9,.45,hue=(1,.95,.9));scale_check(CAMS,dict(whale_above_water=((-3.6,25,0),8.9),rower=((4.6,23.5,.3),1.0)))
# throat grooves and the long mouth line: drawn on the body, so they bend with it
L3=lambda x,a,s,o=.01:pose(skinpt(x,a,s,o))+O
for s in(1,-1):
    for k in range(14):
        a=.055+k*.105;x=np.linspace(.30+.06*k,7.6-.10*k-.022*k*k,60);w=a+.02*np.sin(x*1.3+k);g.line(L3(x,w,s),[.004,.030,.038,.030,.004],(66,56,54),.62,.25,tol=.12);g.line(L3(x,w+.030,s),[.004,.022,.026,.018,.004],(236,216,190),.40,.3,tol=.12)
    mx=np.linspace(.02,3.35,60);ma=np.interp(mx,mouth[:,0],mouth[:,1]);g.line(L3(mx,ma,s),[.02,.06,.07,.08,.03],(20,18,20),.9,.3,tol=.15);g.line(L3(mx,ma-.05,s),[.01,.05,.05,.01],(180,164,148),.5,.5,tol=.15)
# eye, scars, barnacles
e_=pose(skinpt([3.45],[1.60],1,.05))[0]+O;e2=pose(skinpt([3.45],[1.60],-1,.05))[0]+O
for e in(e_,e2):
    if g.seen(e[None],.15)[0]:x,y=g.px(e[None])[0,:2];f.line([(x-6,y+1),(x,y-3),(x+6,y+1)],[.5,3,.5],(18,16,17),.9);f.line([(x-3,y),(x+2,y-.4)],[2.6,2.6],(8,7,8),.95);f.line([(x-.5,y-1),(x+.6,y-1.2)],[1,1],(236,214,184),.9)
q_=r.integers(0,len(bp),260);bn=pose(bp[q_])+O;v=g.seen(bn,.1)
for b,o in zip(g.px(bn),v):
    if o and r.random()<.35:f.line([(b[0]-1,b[1]),(b[0]+1,b[1]+.5)],[1.6,1.6],(196,178,154),.7)
    elif o:a=r.uniform(0,3.1);l=r.uniform(4,14);f.line([(b[0],b[1]),(b[0]+l*np.cos(a),b[1]+l*np.sin(a))],[.2,.9,.2],(150,142,136),.4)
# water: base, pouring sheets, crown of the splash, then sea in front of everything
wy=WY(25);cx=np.average(f.X[0],weights=wm[int((wy-6)*1.5)]+1e-6)
def drops(x,y,vx,vy,n,s,a=.8,sp=1.):
    for i in range(n):k=min(r.gamma(1.6,s*.8),3.2);X=x+r.normal(0,1)*vx;Y=y-abs(r.normal(0,1))*vy;f.line([(X,Y),(X+r.normal(0,1.2)*sp,Y+k*r.uniform(1,3))],[k*.6,k],(255,232,190) if X>cx else (206,196,184),a*r.uniform(.4,1))
fl=[g.px(pose(p)+O) for p,_ in FL]
for F_ in fl+[g.px(pose(bp[(bp[:,0]<7)])+O)]:
    lo=F_[r.integers(0,len(F_),150)]
    for x,y,_ in lo:
        if y<wy and f.r.random()<.55:l=r.gamma(2,13);f.line([(x,y),(x+l*.05,y+l*.5),(x+l*.12,y+l)],[.3,r.uniform(.5,1.6),.2],(236,218,190),r.uniform(.1,.4))
for i in range(150):
    a=r.normal(0,1);x=cx+a*78;h=r.gamma(2.2,26)*np.exp(-a*a*.3);w_=r.uniform(3,13);f.line([(x,wy+8),(x+a*10,wy-h*.6),(x+a*24+r.normal(0,5),wy-h)],[w_,w_*.7,.4],[(232,220,204),(190,184,178),(255,238,206),(150,150,150)][r.integers(4)],r.uniform(.25,.7),.6)
drops(cx,wy,105,95,1500,.8);drops(cx,wy,190,40,500,.6)
fg=f.shape([(-10,wy+9)]+[(x,wy+9+3.5*np.sin(x/37)+2*np.sin(x/13+1)) for x in np.linspace(cx-240,cx+260,40)]+[(1300,WY(23.5)+3),(1300,740),(-10,740)],1,smooth=False);keep=f.C.copy();f.fill(fg,S.astype(np.float32),a=.93);waves(wy+6,720,1500)
for i in range(420):a=r.normal(0,1);x=cx+a*125;y=wy+4+abs(r.normal(0,11));l=r.uniform(8,44);f.line([(x-l/2,y),(x,y-1.6),(x+l/2,y+1)],[.3,r.uniform(1.5,5.5),.3],(238,226,206) if r.random()<.6 else (172,176,174),r.uniform(.3,.85))
for i in range(60):x=r.uniform(588,832);f.line([(x-9,WY(23.5)+2+r.normal(0,1.5)),(x+9,WY(23.5)+2)],[.3,2,.3],(226,204,170),.6)
f.C+=gl[...,None]*np.float32((26,16,7));f.save(sys.argv[1] if len(sys.argv)>1 else 'whale.png')
