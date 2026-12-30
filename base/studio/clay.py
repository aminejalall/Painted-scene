"""Clay: sculpt in code the way a sculptor does, and look at it without starting Blender.

1. loft()    one continuous skin pulled over measured stations: centre, half width, up, down (= front + side profile)
2. stroke()  a tool drawn along a path that ADDS clay (h > 0) or CARVES it (h < 0); sharp > 0 makes a crease or an edge
3. lump()    a mass that swells out of the skin or bites into it. Use few: a body made only of lumps looks glued
4. mesh()    skin -> quads, melted where you allow it
5. view()    clay render from any camera in a fraction of a second; sheet() = front, side, three-quarter, top
Units are metres. x forward, y left, z up. Steps apply in order, so a stroke shapes everything placed before it."""
import numpy as np, numba as nb

def V(*a): return np.array(a, float)
def nrm(a): a = np.asarray(a, float); return a/np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)
def smooth(a, b, x): t = np.clip((np.asarray(x, float)-a)/(b-a), 0, 1); return t*t*(3-2*t)
def spline(p, n=40, closed=False):
    """Catmull-Rom through the rows of p (any number of columns)"""
    p = np.asarray(p, float); m = len(p); k = np.linspace(0, m-1, n); i = np.clip(k.astype(int), 0, m-2); f = (k-i)[:, None]
    q = np.concatenate([[2*p[0]-p[1]], p, [2*p[-1]-p[-2]]]); a, b, c, d = q[i], q[i+1], q[i+2], q[i+3]
    return .5*(2*b+(c-a)*f+(2*a-5*b+4*c-d)*f**2+(3*b-a-3*c+d)*f**3)
def noise(P, f=1., s=0, octv=1):
    """smooth 3D noise, about -1..1"""
    P = np.asarray(P, float); return sum(_noise(np.ascontiguousarray(P.reshape(-1, 3)*f*2.03**k+(s+k)*17.31+1000)) * .5**k for k in range(octv)).reshape(P.shape[:-1])/(2-.5**(octv-1))
@nb.njit(parallel=True, fastmath=True, cache=True)
def _noise(P):
    out = np.empty(len(P))
    for a in nb.prange(len(P)):
        r = 0.
        ix, iy, iz = int(np.floor(P[a, 0])), int(np.floor(P[a, 1])), int(np.floor(P[a, 2])); x, y, z = P[a, 0]-ix, P[a, 1]-iy, P[a, 2]-iz; x = x*x*(3-2*x); y = y*y*(3-2*y); z = z*z*(3-2*z)
        for c in range(8):
            i, j, k = c & 1, c >> 1 & 1, c >> 2 & 1; h = ((ix+i)*73856093) ^ ((iy+j)*19349663) ^ ((iz+k)*83492791); h = (h ^ (h >> 13))*1274126177; h = (h ^ (h >> 16)) & 0xffff
            r += h/65535.*(x if i else 1-x)*(y if j else 1-y)*(z if k else 1-z)
        out[a] = r*2-1
    return out

@nb.njit(fastmath=True, cache=True)
def _dist(px, py, pz, O, S):
    d = 1e3
    for o in range(len(O)):
        T = O[o]; ty = int(T[0]); mode = T[1]; k = T[2]; m = T[5] if ty != 2 else 0.
        if px < T[6]-m or px > T[9]+m or py < T[7]-m or py > T[10]+m or pz < T[8]-m or pz > T[11]+m:
            if ty != 2 and mode > 0:      # far away: a cheap lower bound keeps the field continuous
                e = 0.
                for a, p in ((0, px), (1, py), (2, pz)): q = max(T[6+a]-m-p, p-T[9+a]-m, 0.); e += q*q
                d = min(d, np.sqrt(e)+m)
            continue
        i0, i1 = int(T[3]), int(T[4])
        if ty == 1:                        # lump
            x, y, z = px-T[12], py-T[13], pz-T[14]; a = (x*T[18]+y*T[19]+z*T[20])/T[15]; b = (x*T[21]+y*T[22]+z*T[23])/T[16]; c = (x*T[24]+y*T[25]+z*T[26])/T[17]
            r = np.sqrt(a*a+b*b+c*c); g = np.sqrt((a/T[15])**2+(b/T[16])**2+(c/T[17])**2); e = r*(r-1)/g if g > 1e-9 else -min(T[15], T[16], T[17])
        else:
            best = 1e9; bj = i0; bt = 0.
            for j in range(i0, i1-1):
                ax, ay, az = S[j, 0], S[j, 1], S[j, 2]; dx, dy, dz = S[j+1, 0]-ax, S[j+1, 1]-ay, S[j+1, 2]-az; L = dx*dx+dy*dy+dz*dz+1e-18
                t = min(1., max(0., ((px-ax)*dx+(py-ay)*dy+(pz-az)*dz)/L)); q = (px-ax-t*dx)**2+(py-ay-t*dy)**2+(pz-az-t*dz)**2
                if q < best: best = q; bj = j; bt = t
            A = S[bj]; B = S[bj+1]; t = bt; u = 1-t
            if ty == 2:                    # stroke: move the surface along itself
                r = A[3]*u+B[3]*t; q = np.sqrt(best)/r
                if q < 1:
                    f = (1-q*q)**2 if T[5] <= 0 else (1-q)**T[5]; d -= (A[4]*u+B[4]*t)*f
                continue
            x, y, z = px-(A[0]*u+B[0]*t), py-(A[1]*u+B[1]*t), pz-(A[2]*u+B[2]*t)
            sx, sy, sz = A[3]*u+B[3]*t, A[4]*u+B[4]*t, A[5]*u+B[5]*t; ux, uy, uz = A[6]*u+B[6]*t, A[7]*u+B[7]*t, A[8]*u+B[8]*t
            a = x*sx+y*sy+z*sz; b = x*ux+y*uy+z*uz; ax2 = x*x+y*y+z*z-a*a-b*b; w = A[9]*u+B[9]*t; h = (A[10]*u+B[10]*t) if b > 0 else (A[11]*u+B[11]*t); ex = A[12]*u+B[12]*t
            rho = (abs(a/w)**ex+abs(b/h)**ex)**(1/ex); m = min(w, h); ln = np.sqrt(a*a+b*b); e = ln*(1-1/rho) if rho > .3 else -m*(1-rho)
            e = max(e, -m)
            if (bt <= 0 and bj == i0) or (bt >= 1 and bj == i1-2):
                if ax2 > 1e-12: e = np.sqrt(max(e, 0.)**2+ax2)
        if mode > 0: h = max(k-abs(d-e), 0.)/k; d = min(d, e)-h*h*h*k/6
        else: e = -e; h = max(k-abs(d-e), 0.)/k; d = max(d, e)+h*h*h*k/6
    return d
@nb.njit(parallel=True, fastmath=True, cache=True)
def _field(P, O, S):
    r = np.empty(len(P))
    for i in nb.prange(len(P)): r[i] = _dist(P[i, 0], P[i, 1], P[i, 2], O, S)
    return r
@nb.njit(parallel=True, fastmath=True, cache=True)
def _grid(lo, h, n, O, S):
    B = 8; nx, ny, nz = n; G = np.full((nx, ny, nz), np.float32(1e3)); bx, by, bz = (nx+B-1)//B, (ny+B-1)//B, (nz+B-1)//B; R = h*B*.87*1.6
    for q in nb.prange(bx*by*bz):
        i, j, k = q//(by*bz), q//bz % by, q % bz; c = _dist(lo[0]+(i*B+B/2)*h, lo[1]+(j*B+B/2)*h, lo[2]+(k*B+B/2)*h, O, S); on = abs(c) < R
        for x in range(i*B, min(nx, i*B+B)):
            for y in range(j*B, min(ny, j*B+B)):
                for z in range(k*B, min(nz, k*B+B)): G[x, y, z] = _dist(lo[0]+x*h, lo[1]+y*h, lo[2]+z*h, O, S) if on else c
    return G
@nb.njit(cache=True)
def _nets(G, lo, h):
    nx, ny, nz = G.shape; I = np.full((nx, ny, nz), -1, np.int32); Vv = []; F = []
    for x in range(nx-1):
        for y in range(ny-1):
            for z in range(nz-1):
                m = 0
                for c in range(8): m |= (G[x+(c & 1), y+(c >> 1 & 1), z+(c >> 2 & 1)] < 0) << c
                if m == 0 or m == 255: continue
                s0 = s1 = s2 = 0.; w = 0
                for a in range(8):
                    for b in (1, 2, 4):
                        if a & b: continue
                        e = a | b; p, q = G[x+(a & 1), y+(a >> 1 & 1), z+(a >> 2 & 1)], G[x+(e & 1), y+(e >> 1 & 1), z+(e >> 2 & 1)]
                        if (p < 0) == (q < 0): continue
                        t = p/(p-q); s0 += (a & 1)+(t if b == 1 else 0); s1 += (a >> 1 & 1)+(t if b == 2 else 0); s2 += (a >> 2 & 1)+(t if b == 4 else 0); w += 1
                I[x, y, z] = len(Vv); Vv.append((lo[0]+(x+s0/w)*h, lo[1]+(y+s1/w)*h, lo[2]+(z+s2/w)*h))
    for x in range(1, nx-1):
        for y in range(1, ny-1):
            for z in range(1, nz-1):
                a = G[x, y, z] < 0
                if a != (G[x+1, y, z] < 0): q = (I[x, y-1, z-1], I[x, y, z-1], I[x, y, z], I[x, y-1, z]); F.append(q if a else q[::-1])
                if a != (G[x, y+1, z] < 0): q = (I[x-1, y, z-1], I[x-1, y, z], I[x, y, z], I[x, y, z-1]); F.append(q if a else q[::-1])
                if a != (G[x, y, z+1] < 0): q = (I[x-1, y-1, z], I[x, y-1, z], I[x, y, z], I[x-1, y, z]); F.append(q if a else q[::-1])
    return np.array(Vv), np.array(F, np.int32)
@nb.njit(cache=True)
def _relax(P, F, W, n):
    for it in range(n):
        A = np.zeros_like(P); c = np.zeros(len(P))
        for q in F:
            for a in range(4): i, j = q[a], q[(a+1) % 4]; A[i] += P[j]; A[j] += P[i]; c[i] += 1; c[j] += 1
        s = .5 if it % 2 == 0 else -.52
        for i in range(len(P)): P[i] += (A[i]/c[i]-P[i])*W[i]*s
    return P

class Clay:
    def __init__(s): s.O = []; s.S = []; s.n = 0
    def _add(s, ty, mode, k, st, lo, hi, sharp=0., extra=()):
        r = np.zeros(27); r[:6] = ty, mode, k, s.n, s.n+(0 if st is None else len(st)), sharp; r[6:9] = lo; r[9:12] = hi
        if len(extra): r[12:27] = extra
        s.O.append(r)
        if st is not None: s.S.append(st); s.n += len(st)
    def loft(s, st, k=.02, mirror=False, cut=False, n=None, up=(0, 0, 1)):
        """stations: x, y, z, half_width, up, down[, squareness 2=ellipse 3=boxy 1.6=keeled]"""
        st = np.asarray(st, float); st = np.column_stack([st, np.full(len(st), 2.)]) if st.shape[1] == 6 else st; q = spline(st, n or max(12, 7*len(st))); q[:, 3:6] = np.maximum(q[:, 3:6], 1e-4); q[:, 6] = np.clip(q[:, 6], 1.2, 6)
        for fl in ((1, -1) if mirror else (1,)):
            p = q[:, :3]*[1, fl, 1]; T = nrm(np.gradient(p, axis=0)); U = nrm(np.asarray(up, float)*[1, fl, 1]-T*(T@(np.asarray(up, float)*[1, fl, 1]))[:, None]); Sd = np.cross(U, T); r = q[:, 3:6].max()+k
            s._add(0, -1 if cut else 1, k, np.column_stack([p, Sd, U, q[:, 3:7]]), p.min(0)-r, p.max(0)+r)
        return s
    def rails(s, top, bot, w, k=.02, ex=2., mirror=False, cut=False, n=None, side=(0, 1, 0)):
        """a form pulled between two measured outlines (top and bottom rail of the same length) with half width w: beaks, claws, jaws, skulls, limbs"""
        top, bot = np.asarray(top, float), np.asarray(bot, float); m = len(top); n = n or max(14, 8*m); q = spline(np.column_stack([top, bot, np.broadcast_to(w, m), np.broadcast_to(ex, m)]), n)
        for fl in ((1, -1) if mirror else (1,)):
            f = np.array([1, fl, 1]); a, b = q[:, :3]*f, q[:, 3:6]*f; c = (a+b)/2; h = np.maximum(np.linalg.norm(a-b, axis=1)/2, 1e-4); U = nrm(a-b); T = nrm(np.gradient(c, axis=0)); Sd = np.cross(U, T); Sd = nrm(Sd*np.where(Sd@(np.asarray(side, float)*f) < 0, -1, 1)[:, None]); wd = np.maximum(q[:, 6], 1e-4); r = max(h.max(), wd.max())+k
            s._add(0, -1 if cut else 1, k, np.column_stack([c, Sd, U, wd, h, h, np.clip(q[:, 7], 1.2, 6)]), c.min(0)-r, c.max(0)+r)
        return s
    def on(s, cam, xy, near, far, depth=0.):
        """draw on the clay from a view: pixels -> points on the skin (depth > 0 sinks them in)"""
        xy = np.asarray(xy, float); t = np.linspace(near, far, 260); P = np.stack([cam.ray(xy[:, 0], xy[:, 1], a) for a in t], 1); d = s.d(P).reshape(len(xy), -1); hit = d < 0; i = np.where(hit.any(1), hit.argmax(1), d.argmin(1)); j = np.maximum(i-1, 0); r = np.arange(len(xy)); a, b = d[r, j], d[r, i]; f = np.where(a-b > 1e-9, a/np.maximum(a-b, 1e-9), 0); f = np.where(hit.any(1), f, 1); z = t[j]+(t[i]-t[j])*f+depth
        return np.array([cam.ray(x, y, q) for (x, y), q in zip(xy, z)])
    def lump(s, c, r, k=.02, mirror=False, cut=False, R=None):
        """r = three radii; R = rows are the three axes of the mass"""
        c = np.asarray(c, float); r = np.ones(3)*r; R = np.eye(3) if R is None else nrm(R)
        for fl in ((1, -1) if mirror else (1,)): f = np.array([1, fl, 1]); s._add(1, -1 if cut else 1, k, None, c*f-r.max()-k, c*f+r.max()+k, 0, np.concatenate([c*f, r, (R*f).ravel()]))
        return s
    def stroke(s, path, r, h, sharp=0., mirror=False, taper=None, n=None):
        """drag a tool: path rows x, y, z; r = tool radius, h = clay added (+) or removed (-); numbers or one per point"""
        p = np.asarray(path, float); m = len(p); q = spline(np.column_stack([p, np.broadcast_to(r, m), np.broadcast_to(h, m)]), n or max(10, 6*m)); q[:, 3] = np.maximum(q[:, 3], 1e-4)
        if taper or (taper is None and sharp): t = np.linspace(0, 1, len(q)); q[:, 4] *= smooth(0, .22, t)*smooth(0, .22, 1-t)
        for fl in ((1, -1) if mirror else (1,)):
            z = np.zeros((len(q), 13)); z[:, :5] = q*[1, fl, 1, 1, 1]; R = q[:, 3].max(); s._add(2, 1, 0, z, z[:, :3].min(0)-R, z[:, :3].max(0)+R, sharp)
        return s
    def place(s, o, R=None, at=(0, 0, 0), size=1., k=None):
        """join another sculpt (a head, a hand) to this one as the same clay: R rows = its x, y, z axes in this space"""
        R = np.eye(3) if R is None else np.asarray(R, float); at = np.asarray(at, float); off = s.n
        for r in o.O:
            r = r.copy(); c = np.array([[r[6+3*(i & 1)], r[7+3*(i >> 1 & 1)], r[8+3*(i >> 2 & 1)]] for i in range(8)])*size@R+at; r[6:9] = c.min(0); r[9:12] = c.max(0); r[2] = max(r[2]*size, k) if k and r[0] == 0 and r[2] >= .0035 else r[2]*size      # only the big soft masses melt into the body; beak, lids and lips stay crisp
            if r[0] == 1: r[12:15] = r[12:15]*size@R+at; r[15:18] *= size; r[18:27] = (r[18:27].reshape(3, 3)@R).ravel()
            r[3:5] += off; s.O.append(r)
        kind = {int(r[3]): r[0] for r in o.O if r[0] != 1}; i = 0
        for q in o.S:
            q = q.copy(); q[:, :3] = q[:, :3]*size@R+at
            if kind[i] == 0: q[:, 3:6] = q[:, 3:6]@R; q[:, 6:9] = q[:, 6:9]@R; q[:, 9:12] *= size
            else: q[:, 3:5] *= size
            i += len(q); s.S.append(q)
        s.n += i; return s
    def arr(s):
        O = np.array(s.O); a = O[:, 0] != 2; O[a, 5] = O[a, 2].max(); return O, (np.concatenate(s.S) if s.S else np.zeros((1, 13)))
    def d(s, P): return _field(np.ascontiguousarray(np.asarray(P, float).reshape(-1, 3)), *s.arr())
    def normal(s, P, e=4e-4):
        A = s.arr(); P = np.ascontiguousarray(P); return nrm(np.stack([_field(P+np.eye(3)[a]*e, *A)-_field(P-np.eye(3)[a]*e, *A) for a in range(3)], 1))
    def mesh(s, h=.004, melt=0, keep=None):
        """h = clay grain. melt = smoothing passes; keep(P) -> 0..1 protects lids, lips, nostrils"""
        A = s.arr(); add = A[0][(A[0][:, 0] != 2) & (A[0][:, 1] > 0)]; lo = add[:, 6:9].min(0)-3*h; hi = add[:, 9:12].max(0)+3*h; n = tuple(int(v) for v in np.ceil((hi-lo)/h)+1)
        if np.prod(n, dtype=float) > 3e8: raise ValueError(f'grain too fine: {n} cells')
        P, F = _nets(_grid(lo, h, n, *A), lo, h); P = np.array(P)
        for _ in range(2): d = _field(P, *A); g = s.normal(P, h*.3); P = P-g*np.clip(d, -h*.5, h*.5)[:, None]
        if melt: P = _relax(P, F, np.ones(len(P)) if keep is None else 1-np.asarray(keep(P), float), melt*2)
        return P, F

# ---------------------------------------------------------------- looking
class Cam:
    """same camera as Blender: 36 mm wide sensor. shift in picture widths"""
    def __init__(s, loc, to, lens=50., w=720, h=720, roll=0., ortho=0., shift=(0, 0)): s.loc = np.array(loc, float); s.to = np.array(to, float); s.lens, s.w, s.h, s.roll, s.ortho, s.shift = lens, w, h, roll, ortho, shift; f = nrm(s.to-s.loc); r = nrm(np.cross(f, V(0, 0, 1) if abs(f[2]) < .999 else V(0, 1, 0))); u = np.cross(r, f); c, q = np.cos(np.radians(roll)), np.sin(np.radians(roll)); s.R = np.stack([r*c+u*q, u*c-r*q, f])
    def px(s, P):
        """world -> pixel x, pixel y, depth"""
        q = (np.asarray(P, float)-s.loc)@s.R.T; k = s.w*s.lens/36/np.maximum(q[..., 2], 1e-6) if not s.ortho else s.w/s.ortho
        return np.stack([s.w*(.5-s.shift[0])+q[..., 0]*k, s.h/2+s.w*s.shift[1]-q[..., 1]*k, q[..., 2]], -1)
    def ray(s, x, y, dist):
        """pixel + distance along the view axis -> world"""
        k = dist*36/s.lens/s.w; return s.loc+np.asarray((x-s.w*(.5-s.shift[0]))*k)[..., None]*s.R[0]-np.asarray((y-s.h/2-s.w*s.shift[1])*k)[..., None]*s.R[1]+dist*s.R[2]
@nb.njit(fastmath=True, cache=True)
def _raster(p, T, w, h):
    Z = np.full((h, w), np.inf); I = np.full((h, w), -1, np.int32); L = np.zeros((h, w, 3), np.float32)
    for t in range(len(T)):
        a, b, c = p[T[t, 0]], p[T[t, 1]], p[T[t, 2]]
        if a[2] <= 0 or b[2] <= 0 or c[2] <= 0: continue
        D = (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
        if abs(D) < 1e-12: continue
        for y in range(max(0, int(np.ceil(min(a[1], b[1], c[1])))), min(h-1, int(max(a[1], b[1], c[1])))+1):
            for x in range(max(0, int(np.ceil(min(a[0], b[0], c[0])))), min(w-1, int(max(a[0], b[0], c[0])))+1):
                u = ((x-a[0])*(c[1]-a[1])-(y-a[1])*(c[0]-a[0]))/D; v = ((b[0]-a[0])*(y-a[1])-(b[1]-a[1])*(x-a[0]))/D
                if u < -1e-9 or v < -1e-9 or u+v > 1+1e-9: continue
                z = a[2]+u*(b[2]-a[2])+v*(c[2]-a[2])
                if z < Z[y, x]: Z[y, x] = z; I[y, x] = t; L[y, x, 0] = 1-u-v; L[y, x, 1] = u; L[y, x, 2] = v
    return Z, I, L
def vnormals(P, F):
    n = np.cross(P[F[:, 2]]-P[F[:, 0]], P[F[:, 3]]-P[F[:, 1]]); N = np.stack([np.bincount(F.ravel(), np.repeat(n[:, a], 4), len(P)) for a in range(3)], 1); return nrm(N)
def view(parts, cam, sun=(-.5, .6, .8), bg=(118, 124, 120)):
    """parts: list of (P, F[, colour]). Returns clay picture (RGB), depth, part number (-1 = nothing)"""
    Ps, Ts, Ns, Cs, K, n = [], [], [], [], [], 0
    for i, q in enumerate(parts):
        P, F = q[0], q[1]; c = q[2] if len(q) > 2 else (.74, .60, .50); Ps.append(P); Ns.append(vnormals(P, F)); T = np.concatenate([F[:, [0, 1, 2]], F[:, [0, 2, 3]]])+n; Ts.append(T); K.append(np.full(len(T), i)); Cs.append(np.broadcast_to(np.asarray(c, float), (len(P), 3))); n += len(P)
    P, T, N, C, K = map(np.concatenate, (Ps, Ts, Ns, Cs, K)); Z, I, L = _raster(cam.px(P), T.astype(np.int32), cam.w, cam.h); m = I >= 0; t = T[I[m]]; b = L[m][..., None]; nn = nrm((N[t]*b).sum(1)); cc = (C[t]*b).sum(1); s = nrm(sun)
    k = .20+.62*np.clip(nn@s, 0, 1)+.24*np.clip(nn@nrm([.8, -.5, .1]), 0, 1)+.10*nn[:, 2]; im = np.empty((cam.h, cam.w, 3)); im[:] = bg; im[m] = np.clip(cc*k[:, None]*1.25, 0, 1)**(1/2.2)*255; ids = np.full(I.shape, -1); ids[m] = K[I[m]]
    return im.astype(np.uint8), Z, ids
def sheet(parts, centre, size, px=420, yaws=(0, 90, 40, 140), top=True):
    """yaw 0 = seen from the front (+x), 90 = side. The check that keeps a model honest: never judge it from one side"""
    c = np.asarray(centre, float); r = []
    for y in yaws: a = np.radians(y); r.append(view(parts, Cam(c+V(np.cos(a), -np.sin(a), .12)*size*8, c, w=px, h=px, ortho=size))[0])
    if top: r.append(view(parts, Cam(c+V(-.001, 0, 1)*size*8, c, w=px, h=px, ortho=size))[0])
    return np.hstack(r)
def solve_camera(P, xy, w=720, h=720, lens=85.):
    """where was the camera? Known points on the subject (metres) + where they fall in a picture (pixels) -> Cam. Residuals show which proportion you guessed wrong"""
    from scipy.optimize import least_squares
    P, xy = np.asarray(P, float), np.asarray(xy, float); c = P.mean(0); s = np.ptp(P, 0).max()/np.ptp(xy, 0).max()*w*lens/36; best = None
    def cam(q): a, e, r = q[:3]; d = np.exp(q[3]); D = V(np.cos(a)*np.cos(e), np.sin(a)*np.cos(e), np.sin(e)); return Cam(c+D*d, c, lens, w, h, np.degrees(r), 0, (q[4], q[5]))
    for a in np.radians([-120, -60, 0, 60, 120, 180]):
        r = least_squares(lambda q: (cam(q).px(P)[:, :2]-xy).ravel(), [a, 0, 0, np.log(s), 0, 0], loss='soft_l1', f_scale=8)
        if best is None or r.cost < best.cost: best = r
    C = cam(best.x); return C, C.px(P)[:, :2]-xy, best.x

# ---------- one skin through measured landmarks: the way to do faces (and any head seen close)
def skin(marks, centre, step=.0006, dense=None, balls=(), rough=.0):
    """marks: rows of x, y, z on one half (y >= 0), mirrored here. A single smooth sheet is stretched through ALL of them: nothing is glued, so nothing looks glued.
    centre: a point inside from which every landmark is visible. dense(P) -> 0..1: where the mesh must be fine. balls: (centre, radius) the skin must stay outside of (eyeballs under lids)"""
    from scipy.interpolate import RBFInterpolator
    c = np.asarray(centre, float); M = np.asarray(marks, float); M = np.concatenate([M, M[M[:, 1] > 1e-5]*[1, -1, 1]]); q = M-c; r = np.linalg.norm(q, axis=1); f = RBFInterpolator(q/r[:, None], r, kernel='thin_plate_spline', degree=1, smoothing=rough)
    def axis(lo, hi, fine_lo, fine_hi, d): # even steps where the face is, wide ones behind
        a = np.linspace(lo, hi, 4000); w = 1/(d*(1+5*(1-smooth(fine_lo-.25, fine_lo, a)*(1-smooth(fine_hi, fine_hi+.25, a))))); s = np.concatenate([[0], np.cumsum((w[1:]+w[:-1])/2*np.diff(a))]); return np.interp(np.linspace(0, s[-1], int(s[-1])), s, a)
    d = step/r.mean(); fa, fe = dense or ((-1.0, 1.0), (-1.05, .45)); az = axis(-np.pi, np.pi, *fa, d); el = axis(-np.pi/2+.02, np.pi/2-.02, *fe, d); A, E = np.meshgrid(az[:-1], el); D = np.stack([np.cos(E)*np.cos(A), np.cos(E)*np.sin(A), np.sin(E)], -1); u = D.reshape(-1, 3)
    a2, e2 = az[::4], el[::4]; from_ = np.stack(np.meshgrid(a2, e2), -1); B = np.stack([np.cos(from_[..., 1])*np.cos(from_[..., 0]), np.cos(from_[..., 1])*np.sin(from_[..., 0]), np.sin(from_[..., 1])], -1); from scipy.interpolate import RectBivariateSpline
    R = RectBivariateSpline(e2, a2, f(B.reshape(-1, 3)).reshape(B.shape[:2]))(np.clip(el, e2[0], e2[-1]), np.clip(az[:-1], a2[0], a2[-1])).ravel(); P = c+u*R[:, None]
    for bc, br in balls: v = P-bc; l = np.linalg.norm(v, axis=1); k = br*.28; h = np.maximum(k-np.abs(l-br), 0)/k; P += v/l[:, None]*(np.where(l < br, br-l, 0)+h**3*k/6)[:, None]*(l > br*.3)[:, None]*(v@nrm(bc-c) > -.2*br)[:, None]
    n, m = A.shape; i = np.arange(n*m).reshape(n, m); j = np.roll(i, -1, 1); return P, np.stack([i[:-1], j[:-1], j[1:], i[1:]], -1).reshape(-1, 4)
def tool(P, F, path, r, h, sharp=0., mirror=False, n=70):
    """a stroke on a finished skin, along its normals: + adds, - carves, sharp > 0 = crease"""
    from scipy.spatial import cKDTree
    N = vnormals(P, F); P = P.copy(); p = spline(path, n)
    for s in ((1, -1) if mirror else (1,)):
        t, k = cKDTree(p*[1, s, 1]).query(P, distance_upper_bound=r); ok = k < n; q = t[ok]/r; e = smooth(0, .22, k[ok]/(n-1))*smooth(0, .22, 1-k[ok]/(n-1)); P[ok] += N[ok]*(h*e*((1-q*q)**2 if sharp <= 0 else (1-q)**sharp))[:, None]
    return P
def _inside(q, g):
    a, b = g[None], np.roll(g, -1, 0)[None]; x, y = q[:, None, 0], q[:, None, 1]; c = (a[..., 1] > y) != (b[..., 1] > y); d = b[..., 1]-a[..., 1]; return ((c & (x < (b[..., 0]-a[..., 0])*(y-a[..., 1])/np.where(d == 0, 1, d)+a[..., 0])).sum(1) % 2) == 1
def hole(P, F, ring, look, deep=.004, shrink=.75, reach=.02):
    """cut an opening whose edge IS the drawn closed curve (lids, lips, nostrils) and roll the edge inwards so it has thickness. look = direction from which the opening is seen"""
    g = spline(np.vstack([ring, ring[:1]]), 160); look = nrm(look); a = nrm(np.cross(look, V(0, 0, 1) if abs(look[2]) < .9 else V(1, 0, 0))); b = np.cross(look, a); B = np.stack([a, b], 1); g2 = g@B; o = g.mean(0); near = np.linalg.norm(P-o, axis=1) < np.linalg.norm(g-o, axis=1).max()+reach; near &= vnormals(P, F)@look > -.2
    ins = np.zeros(len(P), bool); w = np.where(near)[0]; ins[w] = _inside(P[w]@B, g2); edges = lambda F: np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 3]], F[:, [3, 0]]]); keyed = lambda E: np.sort(E, 1)@np.array([len(P), 1], np.int64); cut = ins[F].all(1); gone = keyed(edges(F[cut])); F = F[~cut]; E = edges(F); rim = E[np.isin(keyed(E), gone)]
    P = P.copy(); v = np.unique(rim); d = np.linalg.norm((P[v]@B)[:, None]-g2[None], axis=2); P[v] += (g2[d.argmin(1)]-P[v]@B)@B.T; parts = [P]; prev = v; ids = np.full(len(P), -1); base = len(P); Fs = [F]
    for t, s in ((.35, .985), (1., .93), (2.2, shrink)):
        c = P[v].mean(0); q = c+(P[v]-c)*s-look*deep*t/2.2; new = np.arange(base, base+len(v)); mp = np.full(base+len(v), -1); mp[v] = np.arange(len(v)); a_, b_ = mp[rim[:, 0]], mp[rim[:, 1]]; Fs.append(np.stack([prev[b_], prev[a_], new[a_], new[b_]], 1)); parts.append(q); prev = new; base += len(v)
    return np.concatenate(parts), np.concatenate(Fs)
