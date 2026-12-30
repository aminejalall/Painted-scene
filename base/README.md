# Base

## studio/ - sculpt, bridge, paint (start here)

| File | What it does |
|---|---|
| `clay.py` | Sculpt in metres: `rails`/`loft` for the main mass, `stroke` to add or carve, `skin` for faces (one sheet through measured landmarks). `sheet` shows every side at once |
| `coat.py` | Hair, fur, feathers and colour guides on a sculpt. `comb` lays long hair along a head |
| `bridge.py` | `Guide` turns a sculpt and a camera into light, colour planes, strands and features for the painter. `learn` pushes painted colours back onto the model |
| `frame.py` | The painter: shapes, colour planes, strokes, fur and lines straight into a PNG |
| `score.py` | Likeness to a target, and `scale_check` for sizes |
| `textures.py`, `stage.py` | Optional: real CC0 materials from Poly Haven, and a Blender render to paint over |
| `paint.py` | Repaints an existing render with strokes |
| `whale.py` | Example, mixed method: `bash run.sh make studio/whale.py out.png` |
| `wolf.py` | Example, painted only: `bash run.sh make studio/wolf.py out.png` |

## leap/ - the first 3D bear, rendered in Blender

Run everything from the folder that contains `leap/`, `finish.py` and `run.sh`.

| File | What it does | For a new scene |
|---|---|---|
| `leap/scene2.py` | Entry point: builds the bear, eyes, claws, fur, camera, render settings | Copy it; replace the bear part with your subject. `hero` is the full scene, `front` and `side` are study views |
| `leap/bear.py` | Bear as layers. `build()` places joints, bones, muscles, skin; `field()` melts the shapes into one surface; `attrs()` gives fur direction, length and tint per region | Keep `field`, `dist`, `attrs`; write your own `build()` with the new animal's proportions |
| `leap/fish.py` | Salmon as a lofted body with fins, scales, jaws | Model for smooth or scaled subjects |
| `leap/world2.py` | Placement, water, splash, rocks, forest, mist, sun, bounce light, focus | Main file to edit. The last lines hold the lights and the camera |
| `leap/scene.py` | First version. Only its helper functions are used, read as text by `scene2.py` and `world2.py` (`mesh`, `mat`, `hairmat`, `curves`, `rock`, `leaves`, `emis`) | Do not edit or rename its section comments |
| `leap/paint2.py` | Colour grade, light shafts from the sun, brush-stroke repaint | Set `SUN` to where the burst is in your frame |
| `finish.py` | Only `paint_tile`, the stroke painter, is used | Leave as is |

## Commands

```
bash run.sh draft NAME            quick render + paint
bash run.sh final NAME            same settings as the approved image
bash run.sh view front|side NAME  one subject alone
bash run.sh paint IN.png OUT.png  paint only
bash run.sh compare IMAGE.png     sheet against the reference look, plus numbers
```

Settings, written before the command: `SUN=.66,.17` (burst position, 0-1 across and down), `KEEP=1` (protect fur and feather detail while painting), `SCENE=leap/my_scene.py`, `SIZE="1920 1080"`, `BLENDER=...`, `PY=...`.

Units are metres, z is up, water is z = 0, the camera sits near the origin and looks along +y. Animals are modelled facing +x.
