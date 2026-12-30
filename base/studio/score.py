"""How close is a rebuild to its target, and is everything the right size?
python score.py target.png mine.png [unrelated.png ...]
Raw likeness flatters: two unrelated dark pictures already agree a lot. So give it a few unrelated pictures of the same style: 0 = no better than those, 100 = identical."""
import sys, cv2, numpy as np
def _parts(a, b):
    f = lambda i: cv2.cvtColor(cv2.resize(i, (512, int(512*a.shape[0]/a.shape[1])), interpolation=cv2.INTER_AREA).astype(np.float32)/255, cv2.COLOR_BGR2Lab); A, B = f(a), f(b); g = lambda x, s: cv2.GaussianBlur(x, (0, 0), s); r = {}
    def ssim(x, y, s, c=9.): mx, my = g(x, s), g(y, s); vx, vy, vxy = g(x*x, s)-mx*mx, g(y*y, s)-my*my, g(x*y, s)-mx*my; return float(np.mean((2*mx*my+c)*(2*vxy+c)/((mx*mx+my*my+c)*(vx+vy+c))))
    r['layout'] = ssim(g(A[..., 0], 6), g(B[..., 0], 6), 24); r['light'] = 1-float(np.abs(g(A[..., 0], 10)-g(B[..., 0], 10)).mean())/30; r['colour'] = 1-float(np.linalg.norm(g(A, 10)[..., 1:]-g(B, 10)[..., 1:], axis=2).mean())/30
    e = lambda x: g(np.hypot(cv2.Sobel(g(x[..., 0], 1), 5, 1, 0), cv2.Sobel(g(x[..., 0], 1), 5, 0, 1)), 5); r['shapes'] = float(np.corrcoef(e(A).ravel(), e(B).ravel())[0, 1])
    h = lambda x: np.concatenate([np.histogram(np.log1p(np.abs(x[..., 0]-g(x[..., 0], s))), 24, (0, 3.4), density=True)[0]*3.4/24 for s in (1, 2.5, 6)])/3; r['brushwork'] = float(np.minimum(h(A), h(B)).sum()); return r
def score(target, mine, others=()):
    m = _parts(target, mine); z = {k: np.mean([_parts(target, o)[k] for o in others]) if len(others) else 0 for k in m}; c = {k: 100*max(0, (m[k]-z[k])/max(1-z[k], 1e-6)) for k in m}; return m, c, float(np.mean(list(m.values()))*100), float(np.mean(list(c.values())))
def scale_check(cam, things):
    """things: name -> (position on the ground, true height in metres). Prints how big each LOOKS against how big it IS.
    A giant only reads as a giant when the small thing beside it is at a similar distance. ratio under .7 or over 1.4 = the eye will be fooled"""
    r = {}; print('%-14s %7s %8s %9s' % ('', 'true m', 'pixels', 'distance'))
    for n, (p, h) in things.items(): p = np.asarray(p, float); a, b = cam.px(np.stack([p, p+[0, 0, h]])); r[n] = (h, float(np.linalg.norm(a[:2]-b[:2])), a[2]); print('%-14s %7.2f %8.0f %8.1fm' % (n, *r[n]))
    k = list(r); ok = True
    for i in range(len(k)):
        for j in range(i+1, len(k)):
            q = (r[k[i]][1]/r[k[j]][1])/(r[k[i]][0]/r[k[j]][0]); bad = not .7 <= q <= 1.4; ok &= not bad; print(f'{k[i]} against {k[j]}: looks {q:.2f} x its true proportion', '<-- MISLEADING: bring them to a similar distance' if bad else 'ok')
    return ok
if __name__ == '__main__':
    I = [cv2.imread(f) for f in sys.argv[1:]]; m, c, a, b = score(I[0], I[1], I[2:])
    print('%-10s %6s %11s' % ('', 'raw', 'calibrated'))
    for k in m: print('%-10s %5.0f%% %10.0f%%' % (k, m[k]*100, c[k]))
    print('%-10s %5.0f%% %10.0f%%' % ('TOTAL', a, b))
