"""Paint a frame directly: PNG out, no 3D. Draw the way a gouache painter does: big shape, colour planes inside it, edges, then the few fine strokes that matter.
All coordinates are in picture units (default 720 wide) whatever the output size. Colours RGB 0..255.
f = Frame(720, 720, up=2);  m = f.shape(points);  f.fill(m, guides);  f.strokes(m, ...);  f.line(...);  f.hair(...);  f.save('x.png')"""
import cv2, numpy as np
def curve(p, n=24, closed=True):
    """smooth curve through points; give a point twice for a sharp corner"""
    p = np.asarray(p, float); m = len(p); out = []
    for i in range(m if closed else m-1):
        a, b, c, d = (p[(i+k) % m] if closed else p[np.clip(i+k, 0, m-1)] for k in (-1, 0, 1, 2)); t = np.linspace(0, 1, n, endpoint=False)[:, None]; l = np.linalg.norm(c-b); T1 = (c-a)*min(1, l/(np.linalg.norm(c-a)+1e-9))*.9; T2 = (d-b)*min(1, l/(np.linalg.norm(d-b)+1e-9))*.9; T1 = T1 if np.linalg.norm(a-b) > 1e-6 else (c-b); T2 = T2 if np.linalg.norm(d-c) > 1e-6 else (c-b)
        out.append((2*t**3-3*t**2+1)*b+(t**3-2*t**2+t)*T1+(-2*t**3+3*t**2)*c+(t**3-t**2)*T2)
    return np.vstack(out+([] if closed else [p[-1:]]))
class Frame:
    def __init__(s, w=720, h=720, up=2, bg=(0, 0, 0), seed=1): s.w, s.h, s.k = w, h, up; s.W, s.H = int(w*up), int(h*up); s.C = np.zeros((s.H, s.W, 3), np.float32)+np.float32(bg); s.r = np.random.default_rng(seed); s.Y, s.X = np.mgrid[0:s.H, 0:s.W].astype(np.float32)/up
    def noise(s, size, octv=3, seed=None):
        """smooth noise -1..1; size = blob size in picture units, or (x, y)"""
        r = s.r if seed is None else np.random.default_rng(seed); sx, sy = (size, size) if np.isscalar(size) else size; o = 0
        for i in range(octv): o = o+cv2.resize(r.normal(0, 1, (int(s.h/sy*2**i)+3, int(s.w/sx*2**i)+3)).astype(np.float32), (s.W, s.H), interpolation=cv2.INTER_CUBIC)*.55**i
        return o/1.6
    def shape(s, pts, soft=0., rag=0., inside=None, smooth=True):
        """closed shape -> mask 0..1. soft = lost edge, rag = dry-brush edge. inside = clip to another mask"""
        q = curve(pts) if smooth else np.asarray(pts, float); m = np.zeros((s.H, s.W), np.uint8); cv2.fillPoly(m, [np.round(q*s.k*16).astype(np.int32)], 255, cv2.LINE_AA, 4); m = m.astype(np.float32)/255
        if soft: m = cv2.GaussianBlur(m, (0, 0), soft*s.k)
        if rag: b = cv2.GaussianBlur(m, (0, 0), rag*s.k); m = np.clip((b-.5+s.noise(rag*2.2, 2)*.16)*max(rag*s.k*1.2, 3)+.5, 0, 1)
        return m if inside is None else m*inside
    def field(s, guides, spread=1.6):
        """colour at a few places [(x, y, (r,g,b)), ...] -> colour everywhere, like mixing on the picture itself"""
        g = np.array([[a, b] for a, b, c in guides], np.float32); c = np.array([c for a, b, c in guides], np.float32); q = int(6*s.k); x, y = s.X[::q, ::q], s.Y[::q, ::q]; d = (x[..., None]-g[:, 0])**2+(y[..., None]-g[:, 1])**2; w = 1/(d+60)**spread; return cv2.resize((w@c/w.sum(-1, keepdims=True)).astype(np.float32), (s.W, s.H), interpolation=cv2.INTER_CUBIC)
    def fill(s, m, col, planes=0., size=40, a=1.):
        """col: colour, guides or a picture. planes > 0 breaks it into flat, hard-edged patches of paint"""
        F = np.broadcast_to(np.float32(col), s.C.shape) if np.isscalar(col[0]) else (col if isinstance(col, np.ndarray) else s.field(col))
        if planes: v = s.noise(size, 3)*planes; F = F*(1+np.stack([v, v*1.05, v*1.1], -1)/100); F = s._flat(F, planes)
        s.C += (F-s.C)*(m*a)[..., None]; return s
    def _flat(s, F, step):
        # posterise the lightness along wobbling contours: patches with edges, not a gradient
        l = F@np.float32([.3, .59, .11])+1e-3; g = max(step*.8, 2.5); v = l/g+s.noise(26, 3)*.35; b = np.floor(v); e = v-b; n = (b+np.clip((e-.5)*7+.5, 0, 1))*g; return F*np.clip(n/l, .6, 1.5)[..., None]
    def strokes(s, m, n, size, flow, vary=10, a=.8, col=None, hue=(1, 1, 1), at=None):
        """n brush marks inside a mask. size (length, width). flow: angle in degrees, or f(x, y) -> degrees. col None = pick up the wet paint beneath and shift it a little"""
        w = m*(at if at is not None else 1); p = np.cumsum(cv2.resize(w, (s.w, s.h), interpolation=cv2.INTER_AREA).ravel().astype(np.float64)); i = np.searchsorted(p, s.r.random(n)*p[-1]); x, y = i % s.w+s.r.random(n), i//s.w+s.r.random(n); base = s.C.copy(); lay = s.C.copy(); al = np.zeros((s.H, s.W), np.float32)
        for j in range(n):
            t = np.radians(flow(x[j], y[j]) if callable(flow) else flow)+s.r.normal(0, .12); L, w_ = size[0]*s.r.uniform(.5, 1.4), size[1]*s.r.uniform(.6, 1.3); u = np.linspace(-.5, .5, 7); b = s.r.normal(0, .12)*L; cx, cy = x[j]+u*L*np.cos(t)-b*(u*u*4)*np.sin(t), y[j]+u*L*np.sin(t)+b*(u*u*4)*np.cos(t); c = np.float32(col) if col is not None else base[min(int(y[j]*s.k), s.H-1), min(int(x[j]*s.k), s.W-1)]; c = c+np.float32(hue)*s.r.normal(0, vary); s._ribbon(lay, al, cx, cy, w_*np.array([.35, .8, 1, 1, .95, .7, .25]), c)
        q = (al*m*a)[..., None]; s.C += (lay-s.C)*q; return s
    def _ribbon(s, img, al, x, y, w, c):
        d = np.stack([np.gradient(x), np.gradient(y)], 1); d /= np.linalg.norm(d, axis=1, keepdims=True)+1e-9; n = np.stack([-d[:, 1], d[:, 0]], 1)*np.asarray(w)[:, None]/2; p = np.stack([x, y], 1); q = np.round(np.vstack([p+n, (p-n)[::-1]])*s.k*16).astype(np.int32); cv2.fillPoly(img, [q], tuple(float(v) for v in np.clip(c, 0, 255))[:1 if img.ndim == 2 else 3], cv2.LINE_AA, 4)
        if al is not None: cv2.fillPoly(al, [q], 1., cv2.LINE_AA, 4)
    def line(s, pts, w, col, a=1., soft=0., inside=None):
        """one drawn line; w = width, or widths along it (thin-thick-thin reads as a brush, constant reads as a computer)"""
        q = curve(pts, 16, False); w = np.interp(np.linspace(0, 1, len(q)), np.linspace(0, 1, np.size(w)), np.atleast_1d(w)); e = (w.max()+soft*4+2); x0, y0 = np.maximum(((q.min(0)-e)*s.k).astype(int), 0); x1, y1 = ((q.max(0)+e)*s.k).astype(int)+1; x1, y1 = min(x1, s.W), min(y1, s.H)
        if x1 <= x0 or y1 <= y0: return s
        al = np.zeros((y1-y0, x1-x0), np.float32); s._ribbon(al, None, q[:, 0]-x0/s.k, q[:, 1]-y0/s.k, w, (1, 1, 1)); al = cv2.GaussianBlur(al, (0, 0), soft*s.k) if soft else al; al = al if inside is None else al*inside[y0:y1, x0:x1]; c = s.C[y0:y1, x0:x1]; c += (np.float32(col)-c)*(al*a)[..., None]; return s
    def hair(s, guides, n, w, cols, spread=6., wave=2., cut=.25, inside=None, clump=0):
        """guides: drawn locks (each a list of the same number of points). Strands are mixed from neighbouring locks. cols: f(u across, t random) -> colour, or a list to pick from"""
        G = np.stack([curve(g, 8, False) for g in guides]); k = G.shape[1]; lay = s.C.copy(); al = np.zeros((s.H, s.W), np.float32); U = np.sort(s.r.random(n)*(len(G)-1)) if len(G) > 1 else np.zeros(n); U = U[s.r.permutation(n)]
        if clump: U = np.where(s.r.random(n) < .75, np.round(U*clump)/clump+s.r.normal(0, .1/clump, n), U).clip(0, len(G)-1)
        for u in U:
            i = min(int(u), max(len(G)-2, 0)); f = u-i; g = G[i]*(1-f)+G[min(i+1, len(G)-1)]*f; t = np.linspace(0, 1, k); a0 = s.r.uniform(0, .25); a1 = 1-s.r.random()**2*cut*2; v = np.interp(np.linspace(a0, a1, k), t, np.arange(k)); j = np.clip(v.astype(int), 0, k-2); e = (v-j)[:, None]; g = g[j]*(1-e)+g[j+1]*e
            o = s.r.normal(0, spread, 2)+np.outer(t**2, s.r.normal(0, spread*.8, 2))+wave*np.sin(t[:, None]*s.r.uniform(2, 5)+s.r.uniform(0, 6, 2)); c = cols(u, s.r.random()) if callable(cols) else cols[s.r.integers(len(cols))]; s._ribbon(lay, al, g[:, 0]+o[:, 0], g[:, 1]+o[:, 1], w*s.r.uniform(.5, 1.5)*np.sin(np.pi*np.clip(t*.93+.05, 0, 1))**.6, np.float32(c)*s.r.uniform(.88, 1.12))
        if inside is not None: al = al*inside
        s.C += (lay-s.C)*al[..., None]; return s
    def fur(s, m, n, coat, vary=12, tip=1.12, hue=(1, .95, .85), a=1., light=None, clump=.0):
        """a coat: hairs planted inside a mask. coat = [(x, y, angle, length, width), ...]: fur is short on a nose and long on a neck, so say it where it changes. Colour comes from the paint beneath the root, so paint the forms first. light(x, y) -> 0..1 adds rim light. Angle 0 = right, 90 = down"""
        g = np.array(coat, float); p = np.cumsum(cv2.resize(m, (s.w, s.h), interpolation=cv2.INTER_AREA).ravel().astype(np.float64)); i = np.searchsorted(p, s.r.random(n)*p[-1]); x, y = i % s.w+s.r.random(n), i//s.w+s.r.random(n); w = 1/((x[:, None]-g[:, 0])**2+(y[:, None]-g[:, 1])**2+200)**1.7; w /= w.sum(1, keepdims=True); t = np.radians(g[:, 2]); c, q = w@np.cos(t), w@np.sin(t); th = np.arctan2(q, c); L, W = w@g[:, 3], w@g[:, 4]; o = np.argsort(-(x*np.cos(th)+y*np.sin(th))+s.r.normal(0, 25, n)); base = cv2.GaussianBlur(s.C, (0, 0), 1.2*s.k); lay = s.C.copy(); al = np.zeros((s.H, s.W), np.float32); N = s.noise(26, 2)
        for j in o:
            X, Y = min(int(x[j]*s.k), s.W-1), min(int(y[j]*s.k), s.H-1); a_ = th[j]+N[Y, X]*.28+s.r.normal(0, .09); l = L[j]*s.r.uniform(.6, 1.3); u = np.linspace(0, 1, 6); b = s.r.normal(0, .10)*l; e = s.r.random() < .10; col = (base[Y, X]+np.float32(hue)*(s.r.normal(0, vary)+N[Y, X]*vary*.8))*(tip if s.r.random() < .4 else .94)
            if light is not None: k = light(x[j], y[j])*s.r.uniform(.6, 1); col = col*(1-k)+np.float32((250, 218, 168))*k
            s._ribbon(lay, al, x[j]+u*l*np.cos(a_)-b*u*u*np.sin(a_), y[j]+u*l*np.sin(a_)+b*u*u*np.cos(a_), W[j]*(.45 if e else s.r.uniform(.7, 1.3))*np.array([.5, 1, 1, .8, .5, .1]), col)
        s.C += (lay-s.C)*(al*a)[..., None]; return s
    def glaze(s, m, k): """transparent colour over dry paint: k < 1 darkens, > 1 lights, (r, g, b) tints. Groups many small marks into one value"""; s.C *= 1+(np.float32(k)*np.ones(3, np.float32)-1)*m[..., None]; return s
    def blur(s, m, r): b = cv2.GaussianBlur(s.C, (0, 0), r*s.k); s.C += (b-s.C)*m[..., None]; return s
    def image(s, size=None): i = np.clip(s.C, 0, 255).astype(np.uint8); return i if size is None else cv2.resize(i, size, interpolation=cv2.INTER_AREA)
    def save(s, path, size=None): cv2.imwrite(path, s.image(size)[..., ::-1]); return s
