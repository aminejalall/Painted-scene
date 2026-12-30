# The chase. World: water z=0, camera near the origin looking along +y.  FOREGROUND salmon 1.3 m, MIDDLE bear 2.7 m, BACKGROUND forest 7-20 m
import fish as FI
SRC = open('leap/scene.py').read(); rng = np.random.default_rng(12)
def part(a, b):
    i = SRC.index(a); return SRC[i:SRC.index(b, i)]
# ---- BEAR: life size, charging towards us and to the right
SC = 1.15; yaw = radians(-58); bear.scale = (SC,)*3; bear.rotation_euler = (0, radians(5), yaw); head = np.array([-.36, 2.62]); hx = 1.02*SC
bear.location = (head[0]-hx*cos(yaw), head[1]-hx*sin(yaw), -WL*SC+.06); bpy.context.view_layer.update(); BM = np.array(bear.matrix_world); W_ = lambda p: (BM@np.append(p, 1))[:3]
# ---- SALMON: 65 cm, true size, bursting out of the water
fo = FI.build(mesh, mat, horn, ball, .55, -.75, 22.); x_ = nrm(np.array([.60, -.20, .76])); z_ = np.array([-.78, .0, .60]); z_ = nrm(z_-x_*(z_@x_)); y_ = np.cross(z_, x_)
M = np.eye(4); M[:3, :3] = np.stack([x_, y_, z_], 1); FP = np.array([.47, 1.30, .40]); M[:3, 3] = FP; fo.matrix_world = Matrix(M.tolist()); tail = FP-x_*.30
# ---- WATER surface, finer near the camera
gy = np.concatenate([np.geomspace(.25, 5, 620), np.linspace(5.02, 12, 120)]); gx = np.linspace(-1, 1, 560); X = gx[None]*(gy[:, None]*.95+.25); Y = np.repeat(gy[:, None], 560, 1); Z = np.zeros_like(X)
for k in range(110):
    th = rng.normal(1.5, .75); f = 4*24**rng.random(); Z += .0125/f**.80*np.sin(f*(X*cos(th)*.6+Y*sin(th))+rng.uniform(0, 7)+.9*np.sin(X*1.3+k)+.6*np.sin(Y*1.1+2*k))
J_ = b['J']; src_ = [(W_(J_['toR']), .13, 1.), (W_(J_['ankL']), .16, .8), (W_(J_['ankR']), .16, .8), (tail, .05, .34)]; foam = np.zeros_like(X)
nz = sum(np.sin(X*f*cos(a)+Y*f*sin(a)+p) for f, a, p in zip(rng.uniform(9, 60, 16), rng.uniform(0, 6.3, 16), rng.uniform(0, 6.3, 16)))/4
for p, r0, pw in src_:
    d = np.hypot(X-p[0], Y-p[1]); an = np.arctan2(Y-p[1], X-p[0])
    Z += pw*(.030*np.sin(d*30)*np.exp(-d*3)*(d > .06)+.030*np.exp(-((d-r0*1.4)/.04)**2)*(1+.5*np.sin(an*9+p[0])*np.sin(an*4+1))); foam += pw*1.5*np.exp(-(d/(r0*3.6))**2)
foam = np.clip(foam+nz*.33-.42, 0, 1); Z += foam*.012*nz; wc = np.array([.0010, .0062, .0076])*(1-foam.ravel()[:, None])+np.array([.62, .62, .58])*foam.ravel()[:, None]
def quads(A):
    ix = np.arange(A.size).reshape(A.shape); return np.stack([ix[:-1, :-1], ix[:-1, 1:], ix[1:, 1:], ix[1:, :-1]], -1).reshape(-1, 4)
wm = mat('water', rough=.05, attr='Col', IOR=1.33, Specular_IOR_Level=.8); mesh('water', np.column_stack([X.ravel(), Y.ravel(), Z.ravel()]), quads(X), wm, colr=wc)
# ---- SPLASH as a system: crown -> ligaments -> drops -> spray
drop = mat('drop', (.95, .95, .92), .03, Transmission_Weight=.7, IOR=1.33); bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2); u0 = bpy.context.object; u0.hide_render = True
UV = np.array([v.co for v in u0.data.vertices]); UF = np.array([list(p.vertices) for p in u0.data.polygons]); dv, df, LG, LR = [], [], [], []; cnt = 0
def fly(p, v, t): return p+v*t[..., None]-np.array([0, 0, 4.9])*(t**2)[..., None]
def splash(c, r0, pw, lean, nd, nl):
    global cnt
    for nn_, lig in ((nd, 0), (nl, 1)):
        th = rng.uniform(0, 2*pi, nn_); sp_ = pw*np.minimum(rng.gamma(3.0, .27, nn_), 1.7); out = np.column_stack([np.cos(th), np.sin(th), np.zeros(nn_)]); jet = 1+.5*np.sin(th*7+c[0]*9)
        v = out*(sp_*.55)[:, None]+np.array([0, 0, 1.])*(sp_*1.65*jet)[:, None]+np.asarray(lean)*(sp_*.5)[:, None]; p = np.array([c[0], c[1], 0])+out*r0*rng.uniform(.8, 1.3, (nn_, 1)); tm = rng.uniform(.03, .34, nn_)
        if lig:
            q = np.linspace(0, 1, 8)[None]*rng.uniform(.010, .034, (nn_, 1))+tm[:, None]*.6; Q = fly(p[:, None], v[:, None], q); Q[..., 2] = np.maximum(Q[..., 2], -.02)
            LG.append(Q); LR.append(rng.gamma(2., .0011, (nn_, 1))*np.sin(np.linspace(.25, pi, 8))[None]+.0004)
        else:
            Q = fly(p, v, tm); s = rng.gamma(1.0, .0011, nn_)+.0005
            for a_, w_, z in zip(Q, v, s):
                if a_[2] < .004: continue
                dr = nrm(w_); V_ = UV*z; V_ = V_+np.outer(V_@dr, dr)*rng.uniform(0, 1.3); dv.append(V_+a_); df.append(UF+cnt*len(UV)); cnt += 1
to = np.array([cos(yaw), sin(yaw), .1])
splash(W_(J_['toR']), .13, 1.15, to*.9, 5200, 1500); splash(W_(J_['ankL']), .17, 1.05, -to*.2, 2200, 700); splash(W_(J_['ankR']), .17, 1.0, -to*.3, 900, 400)
splash(W_(np.array([.45, 0, .2])), .30, .95, to*.6, 3600, 1000); splash(tail, .06, .62, x_*.7, 2000, 700)
for k in range(420):     # water shed from the salmon and flung from the paw
    if k < 240: a_ = FP+x_*rng.uniform(-.34, .24)-z_*rng.uniform(.02, .11)+rng.normal(0, .035, 3)-np.array([0, 0, abs(rng.normal(0, .08))])
    else: a_ = W_(J_['toL'])+rng.normal(0, .11, 3)-np.array([0, 0, abs(rng.normal(0, .16))])
    z = rng.gamma(1.1, .0010)+.0006; V_ = UV*z; V_[:, 2] *= rng.uniform(1, 2.2); dv.append(V_+a_); df.append(UF+cnt*len(UV)); cnt += 1
mesh('drops', np.concatenate(dv), np.concatenate(df), drop); curves('lig', np.concatenate(LG), np.concatenate(LR), np.ones(sum(map(len, LG))), drop)
# ---- ROCKS + river bank + FOREST
rk = mat('rock', (.012, .010, .0085), .55); exec(part("def rock(", "RK=["))
for k, (c_, r_) in enumerate([((-1.18, 1.75, -.02), (.34, .26, .20)), ((-.92, 1.32, -.05), (.17, .14, .11)), ((1.75, 3.6, .0), (.55, .45, .32)), ((-2.9, 4.6, .05), (.8, .6, .5)), ((2.9, 5.4, .1), (.9, .7, .55)), ((-1.5, 2.3, -.02), (.22, .2, .13)), ((.9, 6.3, .05), (.7, .5, .3)), ((-.9, 6.8, .05), (.6, .4, .32))]): rock(c_, r_, 60+k)
bk = mat('bark', (.030, .021, .016), .9); tv, tf, n0 = [], [], 0
def tube(P, R, m=9):
    global n0
    a = np.linspace(0, 2*pi, m, endpoint=False); d = nrm(P[-1]-P[0]); s = nrm(np.cross(d, [.31, .87, .13])); t = np.cross(d, s)
    for p, r in zip(P, R): tv.extend((p+r*(np.cos(a)[:, None]*s+np.sin(a)[:, None]*t)).tolist())
    tf.extend([(n0+j*m+i, n0+j*m+(i+1) % m, n0+(j+1)*m+(i+1) % m, n0+(j+1)*m+i) for j in range(len(P)-1) for i in range(m)]); n0 += len(P)*m
for k in range(170):
    y = 7.4+rng.beta(1.1, 1.5)*15; x = rng.uniform(-1, 1)*(1.5+y*.72)
    if abs(x-y*.10) < .35: x += .8
    r = rng.uniform(.07, .21); z = np.linspace(-.2, 14, 12); ln = rng.normal(0, .025, 2); P = np.column_stack([x+ln[0]*z+.05*np.sin(z*.9+k), y+ln[1]*z, z]); tube(P, r*(1-.045*z)*(1+.7*np.exp(-(z+.2)*2)))
    for _ in range(int(rng.integers(9, 20))):
        h = rng.uniform(1., 9); th = rng.uniform(0, 2*pi); l = rng.uniform(.2, 1.3)*(.4+h/9); p = np.array([x+ln[0]*h, y+ln[1]*h, h]); d = np.array([cos(th), sin(th)*.6, rng.normal(.0, .25)])
        tube(np.array([p, p+d*l*.5, p+d*l+[0, 0, -.12*l]]), [.022, .014, .004], 5)
mesh('trunks', tv, tf, bk); by = np.linspace(6.6, 26, 70); bx = np.linspace(-22, 22, 170); BX, BY = np.meshgrid(bx, by); BZ = -.15+np.clip((BY-6.8)*.30, 0, 1.5)+.09*np.sin(BX*2.1+BY)+.06*np.sin(BX*5.3-BY*2)
mesh('bank', np.column_stack([BX.ravel(), BY.ravel(), BZ.ravel()]), quads(BX), mat('soil', (.030, .024, .015), .9))
exec(part("def leaves(", "leaves(4200")); leaves(26000, leafm('l2', (.005, .0055, .003)), 7.5, 17, lambda q, n: q.uniform(3.6, 9, n), (.03, .08), 2)
leaves(9000, leafm('l3', (.012, .0065, .0025)), 6.9, 9, lambda q, n: q.uniform(.2, .8, n), (.02, .05), 3); leaves(1600, leafm('l1', (.060, .026, .007)), 8, 15, lambda q, n: q.uniform(2.2, 6, n), (.02, .05), 1)
exec(part("def emis(", "def sky(")); SU, SV = .553, .40
def sky(u, v):
    d2 = ((u-SU)*52)**2+((v-SV)*22)**2; g = np.exp(-d2/6)*13+np.exp(-d2/34)*1.5+np.exp(-d2/190)*.20
    return np.dstack([np.array([.014, .0105, .009])[None, None]+g[..., None]*np.array([1, .74, .43]), np.ones_like(u)])
emis('sky', [(-26, 25, -2), (26, 25, -2), (26, 25, 20), (-26, 25, 20)], sky)
def mist(den, cx):
    def f(u, v):
        w = .65+.35*np.sin(u*17+3*np.sin(v*5))*np.sin(u*7+1); al = den*np.exp(-(v/.42)**1.5)*w*np.clip(v*12, 0, 1); g = np.exp(-((u-cx)/.16)**2)[..., None]
        return np.dstack([np.array([.011, .009, .008])+g*np.array([.17, .100, .048]), np.clip(al, 0, 1)])
    return f
for y, dn, h in ((5.6, .30, 1.7), (9.5, .42, 4.), (13.5, .5, 7.)): emis('mist%g' % y, [(-14, y, .02), (14, y, .02), (14, y, h), (-14, y, h)], mist(dn, .5+.10*y/28))
# ---- LIGHT: one low sun behind them, warm bounce from the front, cool sky from the left
sun = lamp('SUN', 'sun', (1.9, 9, 4.6), (0, 1, .5), 46, (1, .77, .50)); lc = bpy.data.collections.new('sunblock')
for o in list(bpy.data.objects):
    if o.name.split('.')[0] in ('trunks', 'leaves'): lc.objects.link(o)
sun.light_linking.blocker_collection = lc; rc = bpy.data.collections.new('sunlit')
for o in list(bpy.data.objects):      # the canopy shades the bank and the trunks: the low sun only reaches the river
    if o.type in ('MESH', 'CURVES') and o.name.split('.')[0] not in ('trunks', 'leaves', 'bank', 'sky', 'Icosphere') and not o.name.startswith('mist'): rc.objects.link(o)
sun.light_linking.receiver_collection = rc
for co in lc.collection_objects: co.light_linking.link_state = 'EXCLUDE'
lamp('AREA', 'bounce', (1.3, -1.6, 1.9), (0, 2.4, .5), 25, (1, .54, .30), 2.2); lamp('AREA', 'cool', (-3.2, .6, 2.2), (-.4, 2.6, .6), 40, (.62, .78, 1), 2)
bg.inputs[0].default_value = (.10, .14, .18, 1); bg.inputs[1].default_value = .28
look((0, 0, .33), (.03, 3, .56), 29); cd.dof.use_dof = True; cd.dof.focus_distance = 2.15; cd.dof.aperture_fstop = 9.; cd.clip_start = .02
