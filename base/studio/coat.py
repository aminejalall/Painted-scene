"""Coat: hair, fur and feathers that change over the body, driven by a few guides placed by hand.
A guide = point on the skin + direction + length + width + density + lift. Everything between guides is blended, so no two areas match."""
import numpy as np
from clay import nrm, noise, smooth, vnormals

def flow(P, G, power=3., near=6):
    """G rows: x, y, z, dx, dy, dz, length, width, density[, lift]. Returns direction, length, width, density, lift at P"""
    from scipy.spatial import cKDTree
    G = np.asarray(G, float); G = np.column_stack([G, np.full(len(G), .15)]) if G.shape[1] == 9 else G; k = min(near, len(G)); d, i = cKDTree(G[:, :3]).query(P, k=k); d = d.reshape(len(P), k); i = i.reshape(len(P), k); w = 1/(d+d.mean()*.05)**power; w /= w.sum(1, keepdims=True); q = (G[i]*w[..., None]).sum(1); return nrm(q[:, 3:6]), q[:, 6], q[:, 7], q[:, 8], q[:, 9]
def scatter(P, F, n, dens=None, seed=1):
    """n roots on a quad mesh; dens = weight per vertex. Returns points, normals"""
    q = np.random.default_rng(seed); N = vnormals(P, F); A = P[F]; a = np.linalg.norm(np.cross(A[:, 2]-A[:, 0], A[:, 3]-A[:, 1]), axis=1)
    if dens is not None: a = a*np.maximum(np.asarray(dens)[F].mean(1), 0)
    k = q.choice(len(F), n, p=a/a.sum()); u, v = q.random((2, n))[..., None]; f = lambda X: X[F[k, 0]]*(1-u)*(1-v)+X[F[k, 1]]*u*(1-v)+X[F[k, 2]]*u*v+X[F[k, 3]]*(1-u)*v; return f(P), nrm(f(N))
def tangent(D, N): return nrm(D-(D*N).sum(-1, keepdims=True)*N)
def strands(P, N, D, L, W, lift=.2, K=6, clump=0., size=.01, droop=.1, messy=.12, seed=2, tip=.12):
    """hair curves (n, K, 3) and radii. clump 0..1 pulls neighbours into locks of about `size` metres"""
    from scipy.spatial import cKDTree
    q = np.random.default_rng(seed); n = len(P); lift = np.broadcast_to(lift, n)[:, None]; D = tangent(D, N); g = None
    if clump:
        m = max(8, min(n//12, 60000)); c = P[q.choice(n, m, replace=False)]; r, g = cKDTree(c).query(P); cl = q.normal(0, messy*1.6, (m, 3))[g]; L = L*q.uniform(.72, 1.25, m)[g]
    else: cl = 0
    d = nrm(D+N*lift+cl+q.normal(0, messy, (n, 3))); d = nrm(d+N*np.maximum(.04-(d*N).sum(1, keepdims=True), 0)); L = (L*q.uniform(.7, 1.15, n))[:, None, None]; t = np.linspace(0, 1, K)[None, :, None]; C = P[:, None]+d[:, None]*L*t-N[:, None]*L*lift[:, None]*.75*t**2-np.array([0, 0, 1.])*L*droop*t**2
    if clump: pl = c[g]-P; pl = pl-(pl*N).sum(1, keepdims=True)*N; pl *= np.minimum(1, size/np.maximum(np.linalg.norm(pl, axis=1), 1e-9))[:, None]; C = C+pl[:, None]*clump*t**1.5
    return C, np.broadcast_to(W, n)[:, None]*.5*np.linspace(1, tip, K)[None]**.8*q.uniform(.7, 1.3, (n, 1))
def feathers(P, N, D, L, W, colour, lift=.12, curl=.16, K=9, asym=0., rag=.10, tipw=.5, seed=3, cup=.25):
    """vanes as one mesh. colour(root index, t along 0..1, s across -1..1) -> rgb. tipw: 0 pointed, 1 blunt. Returns P, F, C"""
    q = np.random.default_rng(seed); n = len(P); D = tangent(D, N); S = np.cross(N, D); L = np.broadcast_to(L, n); W = np.broadcast_to(W, n); lift = np.broadcast_to(lift, n); t = np.linspace(0, 1, K); s = np.array([-1, -.55, 0, .55, 1.])
    pr = smooth(-.12, .28, t)*np.clip(1-np.clip((t-.45)/.56, 0, 1)**(1.6+2.4*tipw), 0, 1)**.55
    X = P[:, None]+D[:, None]*(L[:, None]*t)[..., None]+N[:, None]*(L[:, None]*(lift[:, None]*t-curl*lift[:, None]/.12*t**2*.6))[..., None]; X += S[:, None]*(L[:, None]*q.normal(0, .06, (n, 1))*t**2)[..., None]; w = W[:, None]*.5*pr[None]
    j = 1+rag*q.uniform(-1, 1, (n, K, 5))*np.abs(s); Vv = X[:, :, None]+S[:, None, None]*(w[..., None]*s*(1+asym*np.sign(s))*j)[..., None]-N[:, None, None]*(w[..., None]*cup*s**2)[..., None]-D[:, None, None]*(w[..., None]*.7*np.abs(s)*t[None, :, None]*j)[..., None]
    i = np.repeat(np.arange(n), K*5); C = np.asarray(colour(i, np.tile(np.repeat(t, 5), n), np.tile(s, n*K)), float); C = C*q.uniform(.9, 1.1, (n, 1)).repeat(K*5, 0); ix = np.arange(n*K*5).reshape(n, K, 5); F = np.stack([ix[:, :-1, :-1], ix[:, 1:, :-1], ix[:, 1:, 1:], ix[:, :-1, 1:]], -1).reshape(-1, 4); return Vv.reshape(-1, 3), F, np.clip(C, 0, 1)
def tube(P, R, nu=10, ends=True):
    """round-ish wire, stem, finger or bar through points"""
    P = np.asarray(P, float); R = np.broadcast_to(R, len(P)); D = nrm(np.gradient(P, axis=0)); s = nrm(np.cross(D, [.13, .37, .92])); t = np.cross(D, s); u = np.linspace(0, 2*np.pi, nu, endpoint=False); v = P[:, None]+(np.cos(u)[None, :, None]*s[:, None]+np.sin(u)[None, :, None]*t[:, None])*R[:, None, None]; ix = np.arange(len(P)*nu).reshape(-1, nu); nx = np.roll(ix, -1, 1); return v.reshape(-1, 3), np.stack([ix[:-1], nx[:-1], nx[1:], ix[1:]], -1).reshape(-1, 4)
def box(c, r, R=None, chip=0., seed=0, cuts=1):
    """beam or board; chip roughens it so no edge is ruler-straight"""
    n = [max(1, int(k)) for k in np.broadcast_to(cuts, 3)]; Vs, Fs, m = [], [], 0
    for a in range(3):
        b, d = (a+1) % 3, (a+2) % 3
        for sg in (-1, 1):
            u, v = np.meshgrid(np.linspace(-1, 1, n[b]+1), np.linspace(-1, 1, n[d]+1), indexing='ij'); p = np.empty(u.shape+(3,)); p[..., a] = sg; p[..., b] = u; p[..., d] = v; ix = np.arange(u.size).reshape(u.shape)+m; f = np.stack([ix[:-1, :-1], ix[1:, :-1], ix[1:, 1:], ix[:-1, 1:]], -1).reshape(-1, 4); Vs.append(p.reshape(-1, 3)); Fs.append(f if sg > 0 else f[:, ::-1]); m += u.size
    p = np.concatenate(Vs)*r
    if chip: p = p+np.stack([noise(p, 9, seed+k) for k in range(3)], 1)*chip+np.stack([noise(p, 2.1, seed+9+k) for k in range(3)], 1)*chip*1.6
    return p@(np.eye(3) if R is None else np.asarray(R))+c, np.concatenate(Fs)
def join(L):
    """[(P, F, C)] -> one mesh"""
    n = 0; A, B, C = [], [], []
    for p, f, c in L: A.append(p); B.append(np.asarray(f)+n); C.append(np.broadcast_to(np.asarray(c, float), (len(p), 3))); n += len(p)
    return np.concatenate(A), np.concatenate(B), np.concatenate(C)
def tint(P, G, power=4., near=5, ragged=0., f=60., seed=4):
    """colour guides: rows x, y, z, r, g, b. ragged = metres of noise that breaks the borders between colours"""
    from scipy.spatial import cKDTree
    G = np.asarray(G, float); P = np.asarray(P, float)
    if ragged: P = P+ragged*np.stack([noise(P, f, seed+k, 3) for k in range(3)], 1)
    d, i = cKDTree(G[:, :3]).query(P, k=near); w = 1/(d+1e-5)**power; w /= w.sum(1, keepdims=True); return (G[i, 3:6]*w[..., None]).sum(1)
def solve(render, target, px, albedo, near=9, r=6, lo=.004, hi=.9):
    """inverse rendering: seen = pigment x light. Light changes slowly over a body, so take it as the median of the neighbours, then pigment = wanted / light.
    render, target: RGB 0..255 pictures (target may be an (n, 3) list of colours); px = where the colour guides land; albedo = present pigment (linear)"""
    from scipy.spatial import cKDTree
    f = lambda A: np.array([np.median(A[max(0, int(y)-r):int(y)+r+1, max(0, int(x)-r):int(x)+r+1].reshape(-1, 3), 0) for x, y in px]) if A.ndim == 3 else A
    a, b = (np.maximum(f(np.asarray(render, float)), 3)/255)**2.2, (np.maximum(f(np.asarray(target, float)), 3)/255)**2.2; i = cKDTree(px).query(px, k=min(near, len(px)))[1]; return np.clip(b/np.median((a/np.asarray(albedo))[i], 1), lo, hi)
def body_normals(N, K=9, own=None, mix=.8):
    """one body direction per feather, repeated over its K x 5 points; own = the vane's own normals to keep some relief"""
    B = np.repeat(N, K*5, 0); return B if own is None else nrm(B*mix+own*np.where((own*B).sum(1, keepdims=True) < 0, -1, 1)*(1-mix))
def comb(P, F, roots, way, L, K=9, lift=.004, tip=.004, fall=.5, messy=.12, clump=.0, size=.01, seed=2):
    """long hair or fur laid ALONG a body: each strand walks over the skin and hangs free where the skin turns away. way(points) -> direction. lift/tip: height above the skin in the middle / at the end. Returns curves (n, K, 3), root normals"""
    from scipy.spatial import cKDTree
    q = np.random.default_rng(seed); N = vnormals(P, F); T = cKDTree(P); n = len(roots); L = np.broadcast_to(L, n)*q.uniform(.75, 1.15, n); lift = lift*q.uniform(.3, 1.4, n)[:, None]; s = (L/(K-1))[:, None]; p = np.array(roots, float); N0 = N[T.query(p)[1]]; C = [p+N0*.0003]; w = q.normal(0, messy, (n, 3)); c = None
    if clump: m = max(6, n//14); k = q.choice(n, m, replace=False); g = cKDTree(p[k]).query(p)[1]; w = w*.6+q.normal(0, messy*1.3, (m, 3))[g]
    def near(p): r, j = T.query(p, k=6); w_ = 1/(r+r.mean()*.3); w_ /= w_.sum(1, keepdims=True); return (P[j]*w_[..., None]).sum(1), nrm((N[j]*w_[..., None]).sum(1))
    d = None
    for i in range(1, K):
        t = i/(K-1); nn = near(p)[1]; D = tangent(way(p), nn)+w; d = nrm(D if d is None else d*.45+D*.75-np.array([0, 0, 1.])*fall*t); p = p+d*s; c0, nn = near(p); h = ((p-c0)*nn).sum(1, keepdims=True); want = lift*np.sin(np.pi*min(t*1.1, 1))+tip*t; p = p+nn*np.maximum(want-h, 0); C.append(p.copy())
    C = np.stack(C, 1)
    if clump: C = C+(C[k][g]-C)*(np.linspace(0, 1, K)**1.4*clump)[None, :, None]*np.minimum(1, size/np.maximum(np.linalg.norm(C[k][g][:, -1]-C[:, -1], axis=1), 1e-9))[:, None, None]**.5
    return C, N0
