# Painted Scene

**A Claude Code skill that builds still images in 3D, then repaints them stroke by stroke.**

![A brown bear charging through a forest river at a leaping salmon](docs/bear_and_salmon.jpg)

No image generator and no stock photos. Claude writes the scene as code: the anatomy, the fur, the water, the light. Blender renders it, and a painting pass redraws the render with hundreds of thousands of brush strokes.

## Gallery

| | |
|---|---|
| ![A wolf bursting through snow at a raven taking off](docs/wolf_and_raven.jpg) **The Theft.** Fur, feathers and snow | ![A humpback whale leaping beside a small rowing boat](docs/whale_and_boat.jpg) **The Breach.** Wet skin, open sea, huge scale |
| ![An elephant reaching its trunk towards a white egret](docs/elephant_and_egret.jpg) **Old Friends.** Wrinkled skin and dry grass | ![A brown bear and a salmon](docs/bear_and_salmon.jpg) **The Chase.** The reference scene |

The bear and salmon is the base that ships in this repo, and you can render it yourself. The other three were made by Claude with the skill, which meant writing new code for each animal and setting. That extra code is not in the repo yet.

## The look

- Near-black, warm background, broken by a burst or thin slits of light
- Low sun behind the subjects, so fur, feathers and water get cream-coloured rims
- Warm orange-brown shadows, with one cool colour against them
- Two subjects facing each other across a dark gap
- Flat patches of paint, with fine strokes kept in hair and spray

## How it works

1. **Research.** Look up real anatomy, size and behaviour.
2. **Stage.** Place the camera, the subjects and the sun, using real measurements.
3. **Build in layers.** Bones, then muscles, then fat and skin, then fur.
4. **Check.** Study each subject alone, up close, and fix the worst part first.
5. **Render.** One low sun, real reflections, real camera focus.
6. **Paint.** Colour grade, light shafts, then brush strokes from wide to very fine.

![The bear in four layers: bones, muscles, skin, fur](docs/layers.jpg)

The skill also carries rules learned from failed images. For example: photos are for study only and never go in the picture, no ball noses or circle eyes, and every subject gets the same level of detail.

## Install

You need:

- [Claude Code](https://claude.com/claude-code)
- [Blender](https://www.blender.org/download/) (made and tested with 5.3 on Windows)
- An NVIDIA RTX graphics card, because rendering uses OptiX
- Python 3 and Bash (Git Bash on Windows)

```bash
git clone https://github.com/aminejalall/Painted-scene.git ~/.claude/skills/painted-scene
```

The first run installs `numpy` and `opencv-python` in their own folder, `~/.cache/painted-scene`.

## Use

In Claude Code, ask for a scene:

```
/painted-scene an owl facing a mouse in an old barn at sunrise
```

Or render the bear yourself, in an empty folder:

```bash
cp -r ~/.claude/skills/painted-scene/base/. .
bash run.sh draft bear
```

On a laptop RTX 5060, a draft or a final takes roughly one to two minutes.

To aim for your own style, add an image named `style.png` (or `.jpg`, `.webp`) to the `look` folder. Claude will look at it first and compare against it.

## What to expect

- **New animals take work.** The style carries over easily, but Claude has to build and correct each new animal.
- **Faces are the hard part.** Small or dark faces lose detail in the painting pass.
- **Stills only.** It does not make video.

## What's inside

| Path | What it is |
|---|---|
| `SKILL.md` | The method and rules Claude follows |
| `base/` | The working bear and salmon scene, plus the painter |
| `base/README.md` | What each file does and what to change for a new scene |
| `look/` | Reference images Claude opens first |
| `docs/` | Pictures for this page |
