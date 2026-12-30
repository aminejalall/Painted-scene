"""Bridge: sculpt once in 3D, paint every picture by hand-like strokes. No Blender needed; a view takes about a second.
The sculpt never appears in the picture. It only tells the painter, for every spot: which form, which colour, how much light, which way the hair runs, what hides what.
g = Guide(frame, cam, [Part(P, F, colour, ...)], sun=..., ...) ; g.under(name) lays the colour planes ; g.fur(name, ...) / g.hair(...) paint strands ; g.line(P3, ...) / g.shape(P3, ...) draw features that are fixed to the model"""
import numpy as np, cv2, numba as nb
from clay import Cam, _raster, vnormals, nrm, V
from frame import Frame, curve
lin = lambda c: (np.clip(np.asarray(c, float), 0, 255)/255)**2.2
def srgb(c):
    """linear -> 0..255 with a soft shoulder: strong light goes to cream, not to yellow or flat white"""
    c = np.maximum(np.asarray(c, float), 0); m = c.max(-1, keepdims=True); t = np.where(m > .55, .55+.42*(1-np.exp(-(m-.55)/.42)), m); w = np.clip((m-.55)/2.2, 0, .75); return ((c/np.maximum(m, 1e-9)*(1-w)+np.array([1, .90, .72])*w)*t).clip(0, 1).__pow__(1/2.2).__mul__(255).astype(np.float32)
class Part:
    """name, quad mesh, colour (RGB 0..255, one or per point). gloss: 0 dry, 1 wet skin, polished wood. glow: light passing through thin parts (ears, skin edges). wrap: 0 hard matter, .4 skin and fur"""
    def __init__(s, name, P, F, col, wrap=.25, glow=0., N=None, gloss=0.): s.gloss = gloss; s.name, s.P, s.F, s.wrap, s.glow = name, np.asarray(P, float), np.asarray(F), wrap, glow; s.C = np.broadcast_to(lin(col), (len(P), 3)); s.N = vnormals(s.P, s.F) if N is None else N
class Guide:
    def __init__(s, f, cam, parts, sun=(1, 1, 1), key=(3., 2.2, 1.4), sky=(.30, .22, .18), ground=(.5, .28, .14), fill=None, casters=(), soft=.004):
        """sun: direction TOWARDS the light. key, sky, ground, fill=(direction, colour): light colours, linear. casters: extra meshes that only throw shadow"""
        s.f, s.parts = f, parts; k = f.k; s.cam = Cam(cam.loc, cam.to, cam.lens, f.W, f.H, cam.roll, cam.ortho*1., cam.shift); s.R = cam.R; s.L = nrm(sun); n = 0; Ps, Ts, Ns, Cs, K, W, G = [], [], [], [], [], [], []
        for i, p in enumerate(parts): T = np.concatenate([p.F[:, [0, 1, 2]], p.F[:, [0, 2, 3]]])+n; Ps.append(p.P); Ts.append(T); Ns.append(p.N); Cs.append(p.C); K.append(np.full(len(T), i)); W.append(np.full(len(p.P), p.wrap)); G.append(np.full(len(p.P), p.glow)); n += len(p.P)
        P, T, N, C, K = map(np.concatenate, (Ps, Ts, Ns, Cs, K)); s.key, s.sky, s.ground, s.fill = (np.asarray(x, float) if x is not None else None for x in (key, sky, ground, None)); s.fill = fill; s._sun(P, T, casters, soft); lit = s.light(P, N, np.concatenate(W)[:, None], np.concatenate(G)[:, None]); s.lit = np.split(lit, np.cumsum([len(p.P) for p in parts])[:-1])
        s.Z, I, B = _raster(s.cam.px(P), T.astype(np.int32), f.W, f.H); m = I >= 0; t = T[I[m]]; b = B[m][..., None]; s.id = np.full(I.shape, -1, np.int16); s.id[m] = K[I[m]]; s.under_ = np.zeros((f.H, f.W, 3), np.float32); s.under_[m] = srgb((C[t]*b).sum(1)*(lit[t]*b).sum(1)); s.N = np.zeros_like(s.under_); s.N[m] = nrm((N[t]*b).sum(1))
        if any(p.gloss for p in parts): e = -s.cam.R[2]; h = nrm(s.L+e); n = s.N[m]; gl = np.array([p.gloss for p in parts])[s.id[m]][:, None]; sh = (lit[t]*b).sum(1).max(1, keepdims=True); sp = np.clip(n@h, 0, 1)[:, None]**45*2.5+(1-np.clip(n@e, 0, 1)[:, None])**4*(n[:, 2:]*.5+.5)*.35; s.under_[m] = srgb((s.under_[m]/255.)**2.2+gl*sp*np.asarray(key, float)*.3*np.clip(sh, .1, 1))
    def _sun(s, P, T, casters, soft):
        A, B = [P], [T]; n = len(P)
        for p, q in casters: q = np.asarray(q); A.append(p); B.append(np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])+n); n += len(p)
        P, T = np.concatenate(A), np.concatenate(B); c = (P.min(0)+P.max(0))/2; r = np.linalg.norm(np.ptp(P, 0)); s.sc = Cam(c+s.L*r*2, c, w=1400, h=1400, ortho=r); s.sz = _raster(s.sc.px(P), T.astype(np.int32), 1400, 1400)[0]; s.bias = r/1400*3; s.soft = soft*1400/r
    def shade(s, P):
        """1 in the sun, 0 in shadow"""
        q = s.sc.px(P); o = 0
        for a, b in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (.7, .7), (-.7, .7), (.7, -.7), (-.7, -.7)): x = np.clip(q[..., 0]+a*s.soft, 0, 1399).astype(int); y = np.clip(q[..., 1]+b*s.soft, 0, 1399).astype(int); o = o+(q[..., 2] < s.sz[y, x]+s.bias+abs(s.soft)*s.bias*.15)
        return o/9.
    def light(s, P, N, wrap=.25, glow=0.):
        d = (N@s.L)[:, None]; sh = s.shade(P+N*s.bias*.7)[:, None]; k = np.clip((d+wrap*.35)/(1+wrap*.35), 0, 1)*sh; v = nrm(s.cam.loc-P); edge = (1-np.clip((N*v).sum(1), 0, 1)[:, None])**3; u = N[:, 2:]*.5+.5; o = k*s.key+u*s.sky+(1-u)*s.ground+glow*edge*np.clip(-d+.5, 0, 1)*s.key*V(.22, .09, .05)
        if s.fill: o = o+np.clip((N@nrm(s.fill[0]))[:, None]*.6+.4, 0, 1)*np.asarray(s.fill[1])
        return o
    def mask(s, *names): i = [k for k, p in enumerate(s.parts) if p.name in names]; m = np.isin(s.id, i).astype(np.float32); return cv2.GaussianBlur(m, (0, 0), .7)
    def under(s, *names, planes=6., a=1.):
        """colour planes from form and light"""
        m = s.mask(*names); h = np.isin(s.id, [k for k, p in enumerate(s.parts) if p.name in names]); F = s.under_.copy(); w = cv2.GaussianBlur(h.astype(np.float32), (0, 0), 3)+1e-4; b = cv2.GaussianBlur(F*h[..., None], (0, 0), 3)/w[..., None]; F[~h] = b[~h]; F = s.f._flat(F, planes) if planes else F; s.f.C += (F-s.f.C)*(m*a)[..., None]
    def learn(s, name, guides, mirror=True, lo=.02, hi=.85, keep=.45):
        """paint -> model. guides: [(x, y, (r, g, b)), ...] = the colours wanted at places in THIS picture. Divides out the light there and returns pigment rows (x, y, z, r, g, b) for coat.tint(), good from every angle. keep: how far odd hues are pulled to the usual one"""
        p = [q for q in s.parts if q.name == name][0]; q = s.px(p.P); v = s.seen(p.P); out = []; lit = s.lit[[q.name for q in s.parts].index(name)]
        for x, y, c in guides:
            d = np.hypot(q[:, 0]-x, q[:, 1]-y)+1e3*~v; i = np.argsort(d)[:12]
            if d[i[0]] < 9: a = np.clip(lin(c)/np.maximum(np.median(lit[i], 0), .02), lo, hi); w = p.P[i].mean(0); out.append([*w, *(a**(1/2.2)*255)])
        o = np.array(out); l = o[:, 3:]@[.3, .59, .11]; m = np.median(o[:, 3:]/l[:, None], 0); o[:, 3:] = o[:, 3:]*(1-keep)+l[:, None]*m*keep; return np.concatenate([o, o*[1, -1, 1, 1, 1, 1]]) if mirror else o
    def px(s, P): q = s.cam.px(P); q[..., :2] /= s.f.k; return q
    def seen(s, P, tol=.0025): q = s.cam.px(P); x = q[..., 0].astype(int); y = q[..., 1].astype(int); ok = (x >= 0) & (x < s.f.W) & (y >= 0) & (y < s.f.H); r = np.zeros(ok.shape, bool); r[ok] = q[..., 2][ok] < s.Z[y[ok], x[ok]]+tol; return r
    def line(s, P, w, col, a=1., soft=0., inside=None, tol=.003):
        """a line fixed to the model; the hidden part is not drawn. w in metres"""
        P = np.asarray(P, float); q = s.px(P); k = s.f.w*s.cam.lens/36/q[:, 2].mean(); w = np.interp(np.linspace(0, 1, len(P)), np.linspace(0, 1, np.size(w)), np.atleast_1d(w))*k; v = s.seen(P, tol); i = 0
        while i < len(P):
            if not v[i]: i += 1; continue
            j = i
            while j+1 < len(P) and v[j+1]: j += 1
            if j-i >= 1: s.f.line(q[i:j+1, :2], w[i:j+1], col, a, soft, inside)
            i = j+1
    def shape(s, P, soft=0., inside=None): return s.f.shape(s.px(np.asarray(P, float))[:, :2], soft, inside=inside, smooth=False)
    def strands(s, C, R, col, N=None, vary=.12, tol=.004, wrap=.5, rim=1., light=None):
        """hair curves (n, K, 3), radii (n, K), colours (n, 3) or one -> painted, far ones first, each with the light of its own place"""
        n, K, _ = C.shape; q = s.px(C.reshape(-1, 3)).reshape(n, K, 3); k = s.f.w*s.cam.lens/36/q[..., 2]; mid = C[:, K//2]; T = nrm(C[:, -1]-C[:, 0]); N = nrm(mid-C.mean((0, 1))) if N is None else N; r = s.f.r; col = np.broadcast_to(lin(col), (n, 3))
        sh = s.shade(C[:, -1]+N*.004)[:, None]; L = s.light(mid, N, wrap) if light is None else light; sp = np.sqrt(np.clip(1-(T@s.L)**2, 0, 1))[:, None]**6*sh; e = (1-np.abs((N*nrm(s.cam.loc-mid)).sum(1)))[:, None]**2; c = srgb(col*L+sp*e*rim*s.key*.16)*(1+r.normal(0, vary, (n, 1))); vis = s.seen(C[:, 1:].reshape(-1, 3), tol).reshape(n, K-1).mean(1) > .5; lay = s.f.C.copy(); al = np.zeros((s.f.H, s.f.W), np.float32)
        for i in np.argsort(-q[:, K//2, 2]):
            if vis[i] and q[i, :, 2].min() > 0: s.f._ribbon(lay, al, q[i, :, 0], q[i, :, 1], np.maximum(R[i]*2*k[i], .25/s.f.k), c[i])
        s.f.C += (lay-s.f.C)*al[..., None]
