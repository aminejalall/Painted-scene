# Painted Scene

**A Claude Code skill that sculpts a scene in code, then paints the picture stroke by stroke.**

![A humpback whale leaping beside two people in a rowing boat](docs/whale_and_boat.jpg)

No image generator and no stock photos. A quick 3D sculpt works out the form, light and true size. The picture you see is then painted over it: sky, sea, skin and spray. The whale above takes about 5 seconds to make.

## Gallery

| | |
|---|---|
| ![A humpback whale leaping beside a rowing boat](docs/whale_and_boat.jpg) **The Breach.** Sculpted, then painted | ![A humpback whale leaping beside a small rowing boat, first version](docs/whale_first.jpg) **The Breach, first version.** Older 3D method |
| ![A brown bear and a salmon](docs/bear_and_salmon.jpg) **The Chase.** The first 3D scene | ![A wolf bursting through snow at a raven taking off](docs/wolf_and_raven.jpg) **The Theft.** Older 3D method |
| ![An elephant reaching its trunk towards a white egret](docs/elephant_and_egret.jpg) **Old Friends.** Older 3D method | |

You can make the new *Breach* and *The Chase* yourself: their code is in `base/`. The code for the other three is not in the repo.

## The look

- Near-black, warm background, broken by a burst or thin slits of light
- Low sun behind the subjects, so fur, feathers and water get cream-coloured rims
- Warm orange-brown shadows, with one cool colour against them
- Two subjects facing each other across a dark gap
- Flat patches of paint, with fine strokes kept in hair and spray

## How it works

1. **Study.** Form, light, coat and markings, with real measurements.
2. **Sculpt.** One mass, shaped like clay, checked from every side.
3. **Bridge.** The sculpt tells the painter where the light falls, which way the hair runs and where each feature sits, from any camera angle.
4. **Paint.** Flat planes of colour, then strokes, then the few fine marks that matter.
5. **Check.** True sizes, faces and edges. Fix the worst part first.

One sculpt can be painted from as many angles as you like. For a single picture, Claude can also skip the sculpt and paint directly.

![The bear in four layers: bones, muscles, skin, fur](docs/layers.jpg)

*The first bear, built in layers. Bones and muscles are only guides.*

## Install

You need:

- [Claude Code](https://claude.com/claude-code)
- Python 3 and Bash (Git Bash on Windows)
- Only for the 3D bear and rendered bases: [Blender](https://www.blender.org/download/) (tested with 5.3 on Windows) and an NVIDIA RTX graphics card

```bash
git clone https://github.com/aminejalall/Painted-scene.git ~/.claude/skills/painted-scene
```

The first run installs `numpy`, `opencv-python`, `scipy` and `numba` in their own folder, `~/.cache/painted-scene`.

## Use

In Claude Code, ask for a scene:

```
/painted-scene an owl facing a mouse in an old barn at sunrise
```

Or make the whale yourself, in an empty folder:

```bash
cp -r ~/.claude/skills/painted-scene/base/. .
bash run.sh make studio/whale.py whale.png
```

The first run is slower while the sculpting code compiles. For the 3D bear, use `bash run.sh draft bear`, which takes one to two minutes on a laptop RTX 5060.

To aim for your own style, add an image named `style.png` (or `.jpg`, `.webp`) to the `look` folder. Claude will look at it first and compare against it.

## What to expect

- **New animals take work.** The style carries over easily, but Claude has to build and correct each new animal.
- **Faces are the hard part.** They need a few rounds of looking and fixing.
- **Stills only.** It does not make video.

## What's inside

| Path | What it is |
|---|---|
| `SKILL.md` | The method and rules Claude follows |
| `base/studio/` | The sculpting, bridge and painting tools, with the whale as example |
| `base/leap/` | The 3D bear and salmon scene |
| `base/README.md` | What each file does and what to change for a new scene |
| `look/` | Reference images Claude opens first |
| `docs/` | Pictures for this page |

## Credits

Optional material textures: powered by [Poly Haven](https://polyhaven.com) (CC0).
