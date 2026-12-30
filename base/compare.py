"""Put an image beside the reference look (and your own style image, if look/ has one named style.*) and print a few numbers. Numbers only warn; the eye decides."""
import sys, os, glob, cv2, numpy as np
look, img = sys.argv[1:3]
def stats(a):
    f = a.astype(np.float32); l = f@np.float32([.11, .59, .30]); h = cv2.GaussianBlur(l, (0, 0), 2); b, r = f[..., 0], f[..., 2]; c = f.max(2)-f.min(2) > 25
    return dict(near_black=100*(l < 45).mean(), bright=100*(l > 200).mean(), warm=100*(c & (r > b)).mean(), cool=100*(np.maximum(b, f[..., 1]) > r+4).mean(), fine_detail=np.abs(l-h).mean())
own = sorted(glob.glob(os.path.join(look, 'style.*')))[:1]; N = ['style']*len(own)+['bear', 'yours']
A = [cv2.imread(f) for f in own+[os.path.join(look, 'bear_and_salmon.png'), img]]
if any(a is None for a in A): sys.exit('could not open one of the images')
H = 620; R = [cv2.resize(a, (round(a.shape[1]*H/a.shape[0]), H), interpolation=cv2.INTER_AREA) for a in A]
print('%-12s' % ''+''.join(' %9s' % n for n in N))
S = [stats(r) for r in R]
for k in S[0]: print('%-12s' % k+''.join(' %9.1f' % s[k] for s in S))
cv2.imwrite('compare_sheet.png', np.hstack(R)); print('sheet: compare_sheet.png')
