"""Light the new view (sun rim on whatever edge now faces the sun), add loose strands, then repaint in brush strokes."""
import cv2,numpy as np,json,sys
from concurrent.futures import ProcessPoolExecutor
def paint_tile(a):
    T0,dep,seed=a;rng=np.random.default_rng(seed);H,W=T0.shape[:2];C=cv2.GaussianBlur(T0,(0,0),30);n=0
    for w,grid,seg,passes in[(40,16,5,1),(20,9,6,2),(10,5,7,2),(5,3,7,3),(3,2,7,3),(2,1.6,6,2),(1,1.3,5,4)]:
        T=T0 if w<=5 else cv2.GaussianBlur(T0,(0,0),w/6);sig=w/3;g=cv2.GaussianBlur(T0@np.float32([.3,.59,.11]),(0,0),max(.6,sig*.4));J=0
        for im,k in((g,1.),(cv2.GaussianBlur(dep,(0,0),2),.5)):
            x=cv2.Sobel(im,cv2.CV_32F,1,0);y=cv2.Sobel(im,cv2.CV_32F,0,1);J=J+k*np.dstack([x*x,y*y,x*y])
        J=cv2.GaussianBlur(J,(0,0),max(1.2,sig));th=.5*np.arctan2(2*J[...,2],J[...,0]-J[...,1])+np.pi/2;step=max(2,w*.9);tol=900 if w>5 else 420
        for _ in range(passes):
            es=cv2.blur(((C-T)**2).sum(2),(max(1,w//2*2-1),)*2);gy,gx=np.mgrid[0:H:grid,0:W:grid];m_=gx.size
            xs=np.clip(gx.ravel()+rng.uniform(0,grid,m_),0,W-1);ys=np.clip(gy.ravel()+rng.uniform(0,grid,m_),0,H-1);ev=es[ys.astype(int),xs.astype(int)];kp=np.where(ev>max(40,np.percentile(ev,35)))[0]
            for i in rng.permutation(kp):
                x0,y0=xs[i],ys[i];c0=T[int(y0),int(x0)];pts=[(x0,y0)]
                for sg in(1,-1):
                    x,y=x0,y0;a0=None;sd=[]
                    for _k in range(seg if sg==1 else seg//2):
                        an=th[int(y),int(x)]
                        if a0 is None:a0=an+(np.pi if sg<0 else 0)
                        if np.cos(an-a0)<0:an+=np.pi
                        a0=an;x+=step*np.cos(an);y+=step*np.sin(an)
                        if not(0<=x<W and 0<=y<H):break
                        d=T[int(y),int(x)]-c0
                        if d@d>tol:break
                        sd.append((x,y))
                    pts=pts+sd if sg==1 else sd[::-1]+pts
                q=np.array(pts,np.float32);r=w//2+2;xa,ya=np.maximum(q.min(0).astype(int)-r,0);xb,yb=q.max(0).astype(int)+r+1;xb=min(xb,W);yb=min(yb,H)
                m=np.zeros((yb-ya,xb-xa),np.uint8);qi=np.round((q-(xa,ya))*16).astype(np.int32)
                if len(qi)==1:qi=np.vstack([qi,qi+1])
                cv2.polylines(m,[qi.reshape(-1,1,2)],False,255,w,cv2.LINE_AA,4);m=m[...,None].astype(np.float32)*(.94/255);s=m.sum()
                if s<.3:continue
                t=T[ya:yb,xa:xb];c=C[ya:yb,xa:xb];new=c+((t*m).sum((0,1))/s-c)*m
                if((new-t)**2).sum()<((c-t)**2).sum():C[ya:yb,xa:xb]=new;n+=1
    return C,n
def lit():
    rng=np.random.default_rng(11);A=cv2.imread('view_new.png')[...,::-1].astype(np.float32);I=cv2.imread('view_ids.png')[...,::-1];names=json.load(open('mesh/ids.json'));H,W=A.shape[:2]
    idm=np.round(I[...,0]/10).astype(int)-1;AL={'head':['head','hairs'],'hawk':['hawk','feathers','down']};M=lambda *n:np.isin(idm,[names.index(j) for k in n for j in AL.get(k,[k])]).astype(np.float32);dep=I[...,1].astype(np.float32)
    gb=lambda a,s:cv2.GaussianBlur(a.astype(np.float32),(0,0),s);sh=lambda a,dx,dy:cv2.warpAffine(a,np.float32([[1,0,-dx],[0,1,-dy]]),(W,H),borderMode=cv2.BORDER_REPLICATE)
    k5=np.ones((5,5),np.uint8);solid=lambda m:cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((9,9),np.uint8))
    yy,xx=np.mgrid[0:H,0:W];fg=np.clip(M('head','neck','shirt','sleeve','knee','arm','hawk','legs','back'),0,1)
    # close paint nicks: dark gap under the jaw, stray forehead streak
    L0=A@np.float32([.3,.59,.11]);nk=np.zeros((H,W),np.uint8);gap=np.zeros((H,W),np.float32);gap[362:392,540:600]=1-fg[362:392,540:600];gap=gb(cv2.dilate(gap,np.ones((3,3))),.8)[...,None];A=A*(1-gap)+np.array([84,46,33],np.float32)*gap;nk[530:547,490:508]=((L0<85)&(M('arm')>0))[530:547,490:508];nk[244:255,492:521]=(L0>112)[244:255,492:521]
    nk=cv2.dilate(nk,np.ones((3,3),np.uint8));A=cv2.inpaint(A.astype(np.uint8),nk,5,cv2.INPAINT_TELEA).astype(np.float32)
    # soft contact shadow on straw/floor/shelf, and gloom deeper into the barn
    env=1-fg;A*=(1-.45*env*np.clip(gb(solid(fg),16)-.12,0,1)*(yy>560))[...,None]
    lum=A@np.float32([.3,.59,.11])
    def rim(A,m,width,s,col,rough,occl):
        m=gb(solid(m),.8)
        out=np.zeros((H,W),np.float32);d=np.array([.62,-.78]);n=10
        for i in range(1,n+1):
            q=d*width*i/n;out+=(1-np.clip(sh(occl,*q),0,1))/n
        nz=lum-gb(lum,5);nz=np.clip(nz/(nz.std()+1e-3),-2,2)+.4*gb(rng.normal(0,1,(H,W)),.8)*3;a=np.clip(gb(out,.7)*(1+rough*nz)*s,0,1)*m;return A*(1-a[...,None])+np.array(col,np.float32)*a[...,None]
    hd=solid(M('head'));hair=hd*((yy<265)|(xx>610));hair*=1-((xx<475)&(yy>225))
    A=rim(A,hair,34,.75,(246,220,172),.75,hd);A=rim(A,hair,13,.9,(255,242,212),.6,hd)
    body=solid(np.clip(M('shirt','sleeve')+M('head','neck','knee','arm'),0,1));A=rim(A,M('shirt')*(yy<420)*(xx>670),6,1.1,(250,232,205),.6,body)
    A=rim(A,M('sleeve')*(xx<560),5,.55,(235,200,165),.6,body)
    hk=solid(np.clip(M('hawk')+M('arm'),0,1));A=rim(A,M('hawk')*(yy<330),7,.9,(240,220,186),.6,hk);A=rim(A,M('hawk')*(yy>=330)*(xx>270),10,.7,(255,244,224),.3,hk)
    # loose hair strands growing out of the new outline
    c=max(cv2.findContours(hd.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0],key=len)[:,0].astype(float);cen=np.array([560.,170.])
    for i in range(140):
        k=int(rng.integers(len(c)));p=c[k];
        if p[1]>300 or(p[0]<470 and p[1]>225)or(p[1]>225 and p[0]<655):continue
        t=c[(k+6)%len(c)]-c[k-6];t/=np.linalg.norm(t)+1e-6;nr=np.array([t[1],-t[0]]);nr*=np.sign(nr@(p-cen)) or 1
        t*=np.sign(t@np.array([-1. if p[0]<560 else 1.,.9])) or 1;L=rng.gamma(3,6)+10;q=p-nr*rng.uniform(4,16);dr=nr*rng.uniform(.05,.5)+t*rng.uniform(.6,1.2);dr/=np.linalg.norm(dr);pts=[q]
        for _ in range(6):dr=dr+np.array([0,.09])+rng.normal(0,.05,2);pts.append(pts[-1]+dr*L/6+0)
        sun=np.clip(((p-cen)/np.linalg.norm(p-cen))@np.array([.62,-.78])*.6+.55,.12,1);col=np.array([120,84,50])*(1-sun)+np.array([252,232,190])*sun
        m=np.zeros((H,W),np.uint8);cv2.polylines(m,[np.round(np.array(pts)*16).astype(np.int32).reshape(-1,1,2)],False,255,1,cv2.LINE_AA,4);x,y,w,h=cv2.boundingRect(m)
        if w: r=(slice(y,y+h),slice(x,x+w));a=m[r][...,None]/255*rng.uniform(.5,.95);A[r]=A[r]*(1-a)+col*a
    # dust in the sunlight
    for _ in range(70):cv2.circle(A,(int(rng.integers(W)),int(rng.integers(60,H))),0,tuple(float(q) for q in np.array([200,160,120])*rng.uniform(.4,1)),-1)
    A=np.clip(A,0,255);A=A+.55*(A-cv2.GaussianBlur(A,(0,0),1.2));return np.clip(A,0,255).astype(np.float32),dep*2
def details(A):
    """Last touches a painter does by hand: eye, catch-lights, freckles, paint flecks."""
    rng=np.random.default_rng(4);H,W=A.shape[:2];q=6
    Lm=A@np.float32([.3,.59,.11]);k=np.zeros((H,W),np.uint8);k[533:544,493:503]=Lm[533:544,493:503]<88
    A=cv2.inpaint(np.clip(A,0,255).astype(np.uint8),cv2.dilate(k,np.ones((3,3),np.uint8)),4,cv2.INPAINT_TELEA).astype(np.float32)
    j=np.zeros((H,W),np.float32);yy,xx=np.mgrid[0:H,0:W];j[(Lm<75)&(xx>555)&(xx<590)&(yy>368)&(yy<379-.12*(xx-555))]=1;j=cv2.GaussianBlur(j,(0,0),.7)[...,None]*.8;A=A*(1-j)+np.array([112,58,38],np.float32)*j
    def region(x0,y0,w,h,fn):
        nonlocal A;b=cv2.resize(A[y0:y0+h,x0:x0+w],None,fx=q,fy=q,interpolation=cv2.INTER_CUBIC);P=lambda x,y:(int((x-x0+.5)*q),int((y-y0+.5)*q));fn(b,P);A[y0:y0+h,x0:x0+w]=cv2.resize(b,(w,h),interpolation=cv2.INTER_AREA)
    def soft(b,f,*a):
        z=b.copy();f(z,*a);d=cv2.GaussianBlur(z-b,(0,0),2.6);b+=d
    def eye(b,P):
        B0=b.copy();al=np.array([P(509,267),P(511,262.6),P(515,260.3),P(520,260.2),P(525,262),P(529,265.3),P(524,268),P(518,270),P(512,269.8)],np.int32)
        msk=np.zeros(b.shape[:2],np.uint8);cv2.fillPoly(msk,[al],255);e=np.zeros_like(b);e[:]=(196,154,120);e[:int((263-250)*q)]*=.72
        cv2.ellipse(e,P(514.2,265),(int(3.5*q),int(4.9*q)),0,0,360,(74,48,30),-1);cv2.ellipse(e,P(514.4,266.4),(int(2.6*q),int(2.8*q)),0,0,360,(122,82,46),-1);cv2.ellipse(e,P(513.6,264.8),(int(1.6*q),int(2.4*q)),0,0,360,(24,15,12),-1);cv2.circle(e,P(515.6,262.9),int(.8*q),(236,214,186),-1)
        a=cv2.GaussianBlur(msk,(0,0),3.2)[...,None]/255.*.86;e=cv2.GaussianBlur(e,(0,0),2.2);b[:]=B0*(1-a)+e*a
        cv2.polylines(b,[np.array([P(508.6,266.4),P(511,262.2),P(515,259.8),P(520,259.6),P(525,261.4),P(530,265.4)])],False,(88,46,30),int(1.0*q),cv2.LINE_AA)
        cv2.polylines(b,[np.array([P(512,270.4),P(518,270.8),P(525,268.4)])],False,(146,74,48),int(.7*q),cv2.LINE_AA)
        cv2.polylines(b,[np.array([P(512,257.4),P(518,256),P(525,257),P(531,260.4)])],False,(136,66,42),int(.8*q),cv2.LINE_AA)
    E0=A.copy();region(495,250,45,30,eye);A[250:280,495:540]=cv2.GaussianBlur(A[250:280,495:540],(0,0),.55)*.9+E0[250:280,495:540]*.1
    for _ in range(120):
        x,y=rng.normal(520,24),rng.normal(302,13);ix,iy=int(x),int(y)
        if not(462<x<585 and 278<y<335):continue
        c=A[iy,ix]
        if c[0]-c[2]<70:continue
        rr=rng.uniform(.5,1.25);f=np.array([.87,.77,.74])*rng.uniform(.94,1.06) if rng.random()<.8 else np.array([1.1,1.16,1.18])
        region(ix-4,iy-4,9,9,lambda b,P,c=c,rr=rr,f=f,x=x,y=y:soft(b,cv2.ellipse,P(x,y),(int(rr*q*1.25),int(rr*q)),rng.uniform(0,180),0,360,tuple(float(v) for v in np.clip(c*f,0,255)),-1))
    for _ in range(150):
        x,y=int(rng.integers(470,800)),int(rng.integers(60,740))
        if 455<x<660 and 235<y<400:continue
        c=A[y,x];rr=rng.uniform(.25,.8);col=c*.45+np.array([175,150,120])*.55*rng.uniform(.6,1.1)
        region(x-4,y-4,9,9,lambda b,P:cv2.circle(b,P(x,y),max(1,int(rr*q)),tuple(float(v) for v in col),-1,cv2.LINE_AA)) if 5<x<W-6 and 5<y<H-6 else None
    return np.clip(A,0,255)
if __name__=='__main__':
    if 'details' in sys.argv:cv2.imwrite('new_view.png',details(np.load('mesh/painted.npy'))[...,::-1]);sys.exit()
    T,dep=lit();cv2.imwrite('new_view_lit.png',T[...,::-1])
    if 'lit' in sys.argv:sys.exit()
    H,W=T.shape[:2];o=40;xs=[W*i//4 for i in range(5)];ys=[0,H//2,H];B=[(max(ys[j]-o,0),min(ys[j+1]+o,H),max(xs[i]-o,0),min(xs[i+1]+o,W)) for j in(0,1) for i in range(4)]
    out=np.zeros_like(T);ws=np.zeros((H,W,1),np.float32);tot=0
    with ProcessPoolExecutor(min(8,max(2,(__import__('os').cpu_count() or 4)-2))) as ex:
        for(a,b,c,d),(C,n) in zip(B,ex.map(paint_tile,[(T[a:b,c:d].copy(),dep[a:b,c:d].copy(),k) for k,(a,b,c,d) in enumerate(B)])):
            r=lambda n,lo,hi:np.minimum(np.where(lo,np.clip((np.arange(n)+1)/(2*o),0,1),1),np.where(hi,np.clip((n-np.arange(n))/(2*o),0,1),1));w=(r(b-a,a>0,b<H)[:,None]*r(d-c,c>0,d<W)[None])[...,None].astype(np.float32)
            out[a:b,c:d]+=C*w;ws[a:b,c:d]+=w;tot+=n
    np.save('mesh/painted.npy',(out/ws).astype(np.float32));cv2.imwrite('new_view.png',details((out/ws).astype(np.float32).copy())[...,::-1]);print('strokes',tot)
