"""Paint a render with brush strokes, wide to fine. Compiled, all cores.   python paint.py in.png out.png [detail 0..1]
Flat patches with hard edges in calm areas, fine strokes only where there is something to say."""
import sys, cv2, numpy as np, numba as nb
LUM = np.float32([.3, .59, .11])
@nb.njit(fastmath=True, cache=True)
def _tile(T, C, th, xs, ys, seg, step, tol, w, y0, y1):
    H, W, _ = T.shape; n = 0; px = np.empty(24); py = np.empty(24); r = w/2.; R = int(r+2)
    for q in range(len(xs)):
        a0, b0 = xs[q], ys[q]; c0 = T[int(b0), int(a0)]; m = 0; px[0] = a0; py[0] = b0; m = 1
        for sg in (1, -1):
            x, y = a0, b0; an = th[int(y), int(x)]+(0. if sg == 1 else np.pi)
            for _ in range(seg if sg == 1 else seg//2):
                t = th[int(y), int(x)]
                if np.cos(t-an) < 0: t += np.pi
                an = t; x += step*np.cos(an); y += step*np.sin(an)
                if not (0 <= x < W-1 and y0 <= y < y1-1): break
                d = T[int(y), int(x)]; e = (d[0]-c0[0])**2+(d[1]-c0[1])**2+(d[2]-c0[2])**2
                if e > tol: break
                if sg == 1: px[m] = x; py[m] = y; m += 1
                else:
                    for j in range(m, 0, -1): px[j] = px[j-1]; py[j] = py[j-1]
                    px[0] = x; py[0] = y; m += 1
        xa, xb = max(0, int(px[:m].min())-R), min(W, int(px[:m].max())+R+1); ya, yb = max(y0, int(py[:m].min())-R), min(y1, int(py[:m].max())+R+1); s = 0.; k0 = k1 = k2 = 0.; M = np.zeros((yb-ya, xb-xa), np.float32)
        for y in range(ya, yb):
            for x in range(xa, xb):
                b = 1e9
                if m == 1: b = (x-px[0])**2+(y-py[0])**2
                for j in range(m-1):
                    dx, dy = px[j+1]-px[j], py[j+1]-py[j]; t = min(1., max(0., ((x-px[j])*dx+(y-py[j])*dy)/(dx*dx+dy*dy+1e-9))); e = (x-px[j]-t*dx)**2+(y-py[j]-t*dy)**2
                    if e < b: b = e
                a = min(1., max(0., r+.5-np.sqrt(b)))*.95
                if a > 0: M[y-ya, x-xa] = a; s += a; k0 += T[y, x, 0]*a; k1 += T[y, x, 1]*a; k2 += T[y, x, 2]*a
        if s < .3: continue
        k0 /= s; k1 /= s; k2 /= s; o = nw = 0.
        for y in range(ya, yb):
            for x in range(xa, xb):
                a = M[y-ya, x-xa]
                if a > 0:
                    for c, k in ((0, k0), (1, k1), (2, k2)): e = C[y, x, c]-T[y, x, c]; f = C[y, x, c]+(k-C[y, x, c])*a-T[y, x, c]; o += e*e; nw += f*f
        if nw < o:
            n += 1
            for y in range(ya, yb):
                for x in range(xa, xb):
                    a = M[y-ya, x-xa]
                    if a > 0: C[y, x, 0] += (k0-C[y, x, 0])*a; C[y, x, 1] += (k1-C[y, x, 1])*a; C[y, x, 2] += (k2-C[y, x, 2])*a
    return n
@nb.njit(parallel=True, cache=True)
def _run(T, C, th, X, Y, O, seg, step, tol, w, B):
    n = np.zeros(len(B), np.int64)
    for i in nb.prange(len(B)): n[i] = _tile(T, C, th, X[O[i]:O[i+1]], Y[O[i]:O[i+1]], seg, step, tol, w, B[i, 0], B[i, 1])
    return n.sum()
def paint(A, detail=.5, seed=5, flecks=1.):
    """A: RGB 0..255. detail raises how much of the fine structure survives"""
    T = np.ascontiguousarray(A.astype(np.float32)); H, W = T.shape[:2]; rng = np.random.default_rng(seed); l = T@LUM
    F = cv2.pyrMeanShiftFiltering(np.clip(T, 0, 255).astype(np.uint8), 6, 16, maxLevel=1).astype(np.float32); d = cv2.GaussianBlur(np.abs(l-cv2.GaussianBlur(l, (0, 0), 2.5)), (0, 0), 3); k = np.clip((.12+d/14)*(detail*2), .08, .85)[..., None]; T = F*(1-k)+T*k; T = np.clip(T+.55*(T-cv2.GaussianBlur(T, (0, 0), 1.3)), 0, 255).astype(np.float32)
    C = cv2.GaussianBlur(T, (0, 0), 30); tot = 0; g0 = T@LUM
    for w, grid, seg, ps in ((40, 16, 5, 1), (20, 9, 6, 2), (10, 5, 7, 2), (5, 3, 7, 3), (3, 2, 7, 3), (2, 1.6, 6, 2), (1, 1.3, 5, 2)):
        S = T if w <= 5 else cv2.GaussianBlur(T, (0, 0), w/6); g = cv2.GaussianBlur(g0, (0, 0), max(.6, w/3*.4)); x = cv2.Sobel(g, 5, 1, 0); y = cv2.Sobel(g, 5, 0, 1); J = cv2.GaussianBlur(np.dstack([x*x, y*y, x*y]), (0, 0), max(1.2, w/3)); th = (.5*np.arctan2(2*J[..., 2], J[..., 0]-J[..., 1])+np.pi/2).astype(np.float64); m = 24 if w < 20 else 12
        for p in range(ps):
            e = cv2.blur(((C-S)**2).sum(2), (max(1, w//2*2-1),)*2); gy, gx = np.mgrid[0:H:grid, 0:W:grid]; X = np.clip(gx.ravel()+rng.uniform(0, grid, gx.size), 0, W-2); Y = np.clip(gy.ravel()+rng.uniform(0, grid, gx.size), 0, H-2); ev = e[Y.astype(int), X.astype(int)]; q = np.where(ev > max(40, np.percentile(ev, 35)))[0]; rng.shuffle(q); X, Y = X[q], Y[q]
            off = int(rng.integers(0, H//m)); ed = np.unique(np.clip(np.r_[0, np.arange(m+1)*H//m+off, H], 0, H)); B = np.stack([ed[:-1], ed[1:]], 1); i = np.searchsorted(ed, Y, 'right')-1; o = np.argsort(i, kind='stable'); O = np.searchsorted(i[o], np.arange(len(B)+1)); tot += _run(S, C, th, X[o], Y[o], O, seg, max(2., w*.9), 900. if w > 5 else 420., w, B)
    for _ in range(int(flecks*H*W/3600)): x, y = int(rng.integers(3, W-3)), int(rng.integers(3, H-3)); f = rng.uniform(.1, .45); C[y, x] = C[y, x]*(1-f)+np.float32([232, 190, 140])*f
    return np.clip(C, 0, 255), tot
def grade(A, lo=(26, 19, 17), hi=(252, 240, 216), sat=1.08, gamma=1.):
    """lift black to warm brown, cap white at cream"""
    A = np.clip(A.astype(np.float32)/255, 0, 1)**gamma; l = (A@LUM)[..., None]; A = l+(A-l)*sat; lo, hi = np.float32(lo), np.float32(hi); return np.clip(lo+(hi-lo)*np.clip(A, 0, 1), 0, 255)
if __name__ == '__main__': A, n = paint(grade(cv2.imread(sys.argv[1])[..., ::-1]), float(sys.argv[3]) if len(sys.argv) > 3 else .5); cv2.imwrite(sys.argv[2], A[..., ::-1]); print('strokes', n)
