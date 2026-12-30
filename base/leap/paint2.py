"""Grade to the learned palette, fan real light shafts out of the sun burst, then repaint with brush strokes.  paint2.py in.png out.png"""
import sys, os; sys.path.insert(0, os.getcwd())
import cv2, numpy as np
from concurrent.futures import ProcessPoolExecutor
from finish import paint_tile
LUM = np.float32([.3, .59, .11])
SUN = tuple(float(v) for v in os.environ.get('SUN', '.548,.20').split(','))

def one(a):
    cv2.setNumThreads(1); return paint_tile(a)

def keep(T):
    """KEEP=1: fur, feathers and whiskers keep their strokes while calm areas go flat"""
    l = T@LUM; d = cv2.GaussianBlur(np.abs(l-cv2.GaussianBlur(l, (0, 0), 2.5)), (0, 0), 4); s = cv2.GaussianBlur(T.max(2)-T.min(2), (0, 0), 3)
    return np.clip(.25+d/9+np.clip((s-60)/90, 0, 1)*.35, .25, .78)[..., None]

def grade(A, sun=SUN):
    A = A.astype(np.float32)/255; H, W = A.shape[:2]; sx, sy = sun[0]*W, sun[1]*H; yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    # light shafts: smear only the burst outwards, so trunks and the bear cut dark lanes into it (as in the misty pines photo)
    near = np.exp(-(((xx-sx)/(W*.17))**2+((yy-sy)/(H*.32))**2)); b = np.clip(A@LUM-.42, 0, 1)*near*(yy < H*.60); acc = np.zeros_like(b); n = 90
    for i in range(n):
        k = 1-.86*i/n; acc += cv2.remap(b, sx+(xx-sx)*k, sy+(yy-sy)*k, cv2.INTER_LINEAR)*(.982**i)
    acc = cv2.GaussianBlur(acc/n, (0, 0), 1.5); A = A+acc[..., None]*np.float32([1, .72, .43])*1.7
    g = cv2.GaussianBlur(np.clip(A-.72, 0, 1), (0, 0), W/90); A = A+g*np.float32([.42, .32, .20])
    l = (A@LUM)[..., None]; lo, hi = np.float32([24, 18, 16])/255, np.float32([254, 243, 220])/255; A = l+(A-l)*1.06
    return np.clip((lo+(hi-lo)*np.clip(A, 0, 1.05))*255, 0, 255)

if __name__ == '__main__':
    T = grade(cv2.imread(sys.argv[1])[..., ::-1]); H, W = T.shape[:2]; u = T.astype(np.uint8)
    if len(sys.argv) > 3: cv2.imwrite(sys.argv[2], u[..., ::-1]); sys.exit()
    P = cv2.pyrMeanShiftFiltering(u[..., ::-1].copy(), 5, 13, maxLevel=1)[..., ::-1].astype(np.float32); w = keep(T) if os.environ.get('KEEP') == '1' else .25; P = P*(1-w)+T*w; P = np.clip(P+.5*(P-cv2.GaussianBlur(P, (0, 0), 1.3)), 0, 255).astype(np.float32)
    nx, ny, o = 6, 3, 36; xs = [W*i//nx for i in range(nx+1)]; ys = [H*i//ny for i in range(ny+1)]; B = [(max(ys[j]-o, 0), min(ys[j+1]+o, H), max(xs[i]-o, 0), min(xs[i+1]+o, W)) for j in range(ny) for i in range(nx)]
    d = cv2.GaussianBlur(P, (0, 0), 6)@LUM; out = np.zeros_like(P); ws = np.zeros((H, W, 1), np.float32); tot = 0
    ramp = lambda n, lo, hi: np.minimum(np.where(lo, np.clip((np.arange(n)+1)/(2*o), 0, 1), 1), np.where(hi, np.clip((n-np.arange(n))/(2*o), 0, 1), 1))
    with ProcessPoolExecutor(18) as ex:
        for (a, b, c, e), (C, n) in zip(B, ex.map(one, [(P[a:b, c:e].copy(), d[a:b, c:e].copy(), k) for k, (a, b, c, e) in enumerate(B)])):
            w = (ramp(b-a, a > 0, b < H)[:, None]*ramp(e-c, c > 0, e < W)[None])[..., None].astype(np.float32); out[a:b, c:e] += C*w; ws[a:b, c:e] += w; tot += n
    A = np.clip(out/ws, 0, 255); q = np.random.default_rng(8)
    for _ in range(220):       # flecks of dust and paint, as in the original
        x, y = int(q.integers(3, W-3)), int(q.integers(3, H-3)); f = q.uniform(.12, .5); A[y, x] = A[y, x]*(1-f)+np.array([240, 205, 150])*f
    cv2.imwrite(sys.argv[2], A[..., ::-1].astype(np.uint8)); print('strokes', tot)
