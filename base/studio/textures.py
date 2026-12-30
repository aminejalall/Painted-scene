"""Real photo textures from Poly Haven (CC0). find('wood planks old') lists names, get('name') downloads and caches the maps.
Textures are for materials only: wood, cloth, soil, bark, metal. A subject is sculpted, never pasted from a photo.   Textures from Poly Haven, polyhaven.com"""
import json, os, sys, hashlib, urllib.request
HOME = os.environ.get('TEXTURES', os.path.expanduser('~/.cache/painted-scene/textures')); UA = {'User-Agent': 'painted-scene-skill/1.0'}
MAPS = {'Diffuse': 'color', 'Rough': 'rough', 'nor_gl': 'normal', 'Displacement': 'height'}
def _get(u): return urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=40).read()
def index():
    f = os.path.join(HOME, 'index.json'); os.makedirs(HOME, exist_ok=True)
    if not os.path.exists(f): open(f, 'wb').write(_get('https://api.polyhaven.com/assets?t=textures'))
    return json.load(open(f, encoding='utf8'))
def find(words):
    r = []
    for k, v in index().items():
        t = ' '.join([k.replace('_', ' '), v.get('name', '')]+v.get('tags', [])+v.get('categories', [])).lower(); s = sum(w in t for w in words.lower().split()); r.append((-s, -v.get('download_count', 0), k))
    return [k for s, _, k in sorted(r)[:12] if s]
def get(name, res='2k'):
    d = os.path.join(HOME, name); out = {}; os.makedirs(d, exist_ok=True); tree = None
    size = [v/1000 for v in index()[name].get('dimensions', [2000, 2000])]          # real size in metres, so the grain has the right scale
    for m, k in MAPS.items():
        f = os.path.join(d, f'{k}_{res}.jpg')
        if not os.path.exists(f):
            tree = tree or json.loads(_get('https://api.polyhaven.com/files/'+name))
            if m not in tree: continue
            e = tree[m][res]['jpg']; b = _get(e['url'])
            if hashlib.md5(b).hexdigest() != e['md5']: raise IOError('damaged download: '+name)
            open(f, 'wb').write(b)
        out[k] = f
    return dict(maps=out, size=size)
if __name__ == '__main__': print('\n'.join(find(' '.join(sys.argv[1:]))))
