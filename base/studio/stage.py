"""Stage: collect the sculpted parts, light them, film them. Runs in Python; Blender is started once per picture and only renders.
sc = Stage(); sc.mat(...); sc.mesh(...); sc.hair(...); sc.sun(...); sc.shot(cam, 'out.png')"""
import sys, os, json
IN_BLENDER = 'bpy' in sys.modules or os.path.basename(sys.executable).lower().startswith('blender')
import numpy as np
class Stage:
    def __init__(s): s.M = {}; s.O = []; s.A = {}; s.L = []; s.W = ((.02, .015, .012), 1.)
    def mat(s, name, color=(.8, .8, .8), rough=.6, tex=None, tint=(1, 1, 1), scale=1., relief=1., paint=False, hue=None, **k):
        """tex = textures.get(name). paint=True uses the colours given with the mesh (they multiply a texture). k: any Principled input, spaces as _"""
        s.M[name] = dict(color=color, rough=rough, tex=tex, tint=tint, scale=scale, relief=relief, paint=paint, hue=hue, more=k); return name
    def _put(s, a, t): k = f'a{len(s.A)}'; s.A[k] = np.asarray(a, t); return k
    def mesh(s, name, P, F, mat, C=None, smooth=True, cam=True, shadow=True, sub=0, N=None):
        """N = shading direction per point: give feathers and leaves the direction of the body under them and they read as one mass"""
        s.O.append(dict(N=None if N is None else s._put(N, np.float32), kind='mesh', name=name, P=s._put(P, np.float32), F=s._put(F, np.int32), C=None if C is None else s._put(np.broadcast_to(np.asarray(C, float), (len(P), 3)), np.float32), mat=mat, smooth=smooth, cam=cam, shadow=shadow, sub=sub))
    def hair(s, name, C, R, col, mat, cam=True, shadow=True): s.O.append(dict(kind='hair', name=name, P=s._put(C, np.float32), R=s._put(R, np.float32), C=s._put(np.broadcast_to(np.asarray(col, float), (len(C), 3)), np.float32), mat=mat, cam=cam, shadow=shadow))
    def light(s, kind, loc, to, power, color, size=.1, only=None, gloss=True): s.L.append(dict(gloss=gloss, kind=kind, loc=list(map(float, loc)), to=list(map(float, to)), power=power, color=color, size=size, only=only))
    def sun(s, loc, to, power, color, size=.01): s.light('SUN', loc, to, power, color, size)
    def world(s, color, power=1.): s.W = (color, power)
    def save(s, path): np.savez(path+'.npz', **s.A); json.dump(dict(M=s.M, O=s.O, L=s.L, W=s.W), open(path+'.json', 'w'), default=lambda x: x.tolist())
    def shot(s, cam, out, spp=48, focus=None, fstop=0., scale=1., saved=None, exposure=0., bounces=5):
        import subprocess, tempfile, glob, shutil
        t = tempfile.mkdtemp(); p = os.path.join(t, 's')
        if saved is None: s.save(p)
        else: p = saved
        c = dict(loc=list(cam.loc), R=cam.R.tolist(), lens=cam.lens, w=int(cam.w*scale), h=int(cam.h*scale), shift=list(cam.shift), ortho=cam.ortho, focus=focus, fstop=fstop, spp=spp, out=os.path.abspath(out), exposure=exposure, bounces=bounces); json.dump(c, open(os.path.join(t, 'c.json'), 'w'))
        b = os.environ.get('BLENDER') or shutil.which('blender') or sorted(glob.glob('C:/Program Files/Blender Foundation/*/blender.exe')+glob.glob('/Applications/Blender.app/Contents/MacOS/Blender'))[-1]
        if os.path.exists(out): os.remove(out)
        r = subprocess.run([b, '-b', '--factory-startup', '-P', os.path.abspath(__file__), '--', p, os.path.join(t, 'c.json')], capture_output=True, text=True, errors='replace', stdin=subprocess.DEVNULL); shutil.rmtree(t, ignore_errors=True)
        if not os.path.exists(out): raise RuntimeError('\n'.join([x for x in (r.stdout+r.stderr).splitlines() if 'HIP' not in x][-25:]))
        return out

def film(p, cf):
    import bpy; from mathutils import Matrix, Vector
    J = json.load(open(p+'.json')); A = np.load(p+'.npz'); c = json.load(open(cf)); bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; mats = {}
    for n, m in J['M'].items():
        x = bpy.data.materials.new(n); x.use_nodes = True; N = x.node_tree; b = N.nodes['Principled BSDF']; l = N.links.new; ad = N.nodes.new; b.inputs['Base Color'].default_value = (*m['color'], 1); b.inputs['Roughness'].default_value = m['rough']; col = None
        for k, v in m['more'].items(): b.inputs[k.replace('_', ' ')].default_value = (*v, 1) if isinstance(v, list) and len(v) == 3 and 'Radius' not in k else v
        if m['tex']:
            g = ad('ShaderNodeTexCoord'); mp = ad('ShaderNodeMapping'); sz = m['tex']['size']; mp.inputs['Scale'].default_value = tuple(m['scale']/z for z in (sz[0], sz[0], sz[1])); l(g.outputs['Object'], mp.inputs[0]); I = {}
            for k, f in m['tex']['maps'].items():
                i = ad('ShaderNodeTexImage'); i.image = bpy.data.images.load(f, check_existing=True); i.projection = 'BOX'; i.projection_blend = .25; l(mp.outputs[0], i.inputs[0]); I[k] = i
                if k != 'color': i.image.colorspace_settings.name = 'Non-Color'
            mx = ad('ShaderNodeMix'); mx.data_type = 'RGBA'; mx.blend_type = 'MULTIPLY'; mx.inputs[0].default_value = 1; mx.inputs[7].default_value = (*m['tint'], 1); src = I['color'].outputs[0]
            if m['hue'] is not None: h = ad('ShaderNodeHueSaturation'); h.inputs['Hue'].default_value, h.inputs['Saturation'].default_value, h.inputs['Value'].default_value = m['hue']; l(src, h.inputs['Color']); src = h.outputs[0]
            l(src, mx.inputs[6]); col = mx.outputs[2]
            if 'rough' in I: l(I['rough'].outputs[0], b.inputs['Roughness'])
            if 'height' in I: bu = ad('ShaderNodeBump'); bu.inputs['Strength'].default_value = min(1., .6*m['relief']); bu.inputs['Distance'].default_value = .012*m['relief']; l(I['height'].outputs[0], bu.inputs['Height']); l(bu.outputs[0], b.inputs['Normal'])
        if m['paint']:
            at = ad('ShaderNodeAttribute'); at.attribute_name = 'Col'
            if col is None: col = at.outputs['Color']
            else: m2 = ad('ShaderNodeMix'); m2.data_type = 'RGBA'; m2.blend_type = 'MULTIPLY'; m2.inputs[0].default_value = 1; l(col, m2.inputs[6]); l(at.outputs['Color'], m2.inputs[7]); col = m2.outputs[2]
        if col is not None: l(col, b.inputs['Base Color'])
        if m['more'].get('Subsurface_Weight') and col is not None: pass
        mats[n] = x
    for o in J['O']:
        P = A[o['P']]
        if o['kind'] == 'mesh':
            F = A[o['F']]; k = F.shape[1]; d = bpy.data.meshes.new(o['name']); d.vertices.add(len(P)); d.vertices.foreach_set('co', P.ravel()); d.loops.add(F.size); d.loops.foreach_set('vertex_index', F.ravel()); d.polygons.add(len(F)); d.polygons.foreach_set('loop_start', np.arange(0, F.size, k, dtype=np.int32)); d.update(calc_edges=True)
            d.polygons.foreach_set('use_smooth', np.full(len(F), o['smooth'])); at = ('FLOAT_COLOR', 'POINT')
            if o.get('N'): d.normals_split_custom_set_from_vertices(A[o['N']].tolist())
        else:
            n, k = P.shape[:2]; d = bpy.data.hair_curves.new(o['name']); d.add_curves([k]*n); d.position_data.foreach_set('vector', P.ravel()); (d.attributes.get('radius') or d.attributes.new('radius', 'FLOAT', 'POINT')).data.foreach_set('value', A[o['R']].ravel()); at = ('FLOAT_COLOR', 'CURVE')
        if o['C']: C = A[o['C']]; d.attributes.new('Col', *at).data.foreach_set('color', np.column_stack([C, np.ones(len(C), np.float32)]).ravel())
        d.materials.append(mats[o['mat']]); ob = bpy.data.objects.new(o['name'], d); sc.collection.objects.link(ob); ob.visible_camera = o['cam']; ob.visible_shadow = o['shadow']
        if o.get('sub'): q = ob.modifiers.new('s', 'SUBSURF'); q.levels = q.render_levels = o['sub']
    for L in J['L']:
        d = bpy.data.lights.new('l', L['kind']); d.energy = L['power']; d.color = L['color']; ob = bpy.data.objects.new('l', d); sc.collection.objects.link(ob); ob.location = L['loc']; ob.visible_glossy = L['gloss']; ob.rotation_euler = (Vector(L['to'])-Vector(L['loc'])).to_track_quat('-Z', 'Y').to_euler()
        if L['kind'] == 'SUN': d.angle = L['size']
        elif L['kind'] == 'AREA': d.size = L['size']; ob.visible_camera = False
        else: d.shadow_soft_size = L['size']
        if L['only']:
            rc = bpy.data.collections.new('rc'); [rc.objects.link(x) for x in sc.collection.objects if x.type in ('MESH', 'CURVES') and any(x.name.startswith(w) for w in L['only'])]; ob.light_linking.receiver_collection = rc
    w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True; bg = w.node_tree.nodes['Background']; bg.inputs[0].default_value = (*J['W'][0], 1); bg.inputs[1].default_value = J['W'][1]
    cd = bpy.data.cameras.new('c'); co = bpy.data.objects.new('c', cd); sc.collection.objects.link(co); sc.camera = co; R = np.array(c['R']); M = np.eye(4); M[:3, 0] = R[0]; M[:3, 1] = R[1]; M[:3, 2] = -R[2]; M[:3, 3] = c['loc']; co.matrix_world = Matrix(M.tolist()); cd.sensor_fit = 'HORIZONTAL'; cd.lens = c['lens']; cd.shift_x, cd.shift_y = c['shift']; cd.clip_start = .005; cd.clip_end = 2000
    if c['ortho']: cd.type = 'ORTHO'; cd.ortho_scale = c['ortho']
    if c['fstop']: cd.dof.use_dof = True; cd.dof.focus_distance = c['focus']; cd.dof.aperture_fstop = c['fstop']
    sc.render.engine = 'CYCLES'; y = sc.cycles; y.samples = c['spp']; y.use_adaptive_sampling = True; y.adaptive_threshold = .03; y.max_bounces = c['bounces']; y.transparent_max_bounces = 12; y.sample_clamp_indirect = 6; y.use_denoising = True; sc.cycles_curves.shape = 'RIBBONS'
    pr = bpy.context.preferences.addons['cycles'].preferences
    for t in ('OPTIX', 'CUDA', 'METAL', 'HIP', 'ONEAPI'):
        try: pr.compute_device_type = t; pr.get_devices()
        except Exception: continue
        g = [d for d in pr.devices if d.type == t]
        if g:
            for d in pr.devices: d.use = d.type == t
            y.device = 'GPU'; y.denoiser = 'OPTIX' if t == 'OPTIX' else 'OPENIMAGEDENOISE'; break
    sc.view_settings.view_transform = 'Standard'; sc.view_settings.exposure = c['exposure']; sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = c['w'], c['h'], 100; sc.render.filepath = c['out']; bpy.ops.render.render(write_still=True)
if __name__ == '__main__' and '--' in sys.argv: a = sys.argv[sys.argv.index('--')+1:]; film(*a[:2])
