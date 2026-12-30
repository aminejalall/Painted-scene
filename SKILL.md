---
name: painted-scene
description: Make a still image in a painted cinematic style, starting from the bear-and-salmon base - real 3D scene, layered anatomy, low backlight, then a brush-stroke paint pass. Use when the user asks for a new image, scene, illustration or animal/character picture in this look, or says "painted scene", "like the bear and the salmon" or "same art style". Stills only; not for video, logos, diagrams or UI.
---

# Painted scene

One look, one method, one working base. Every new image starts from the bear-and-salmon code in `base/`, not from a new idea of how to make images.

**Before anything else, open the files in `look/`:**
1. `bear_and_salmon.png` - the reference result, for composition, light and paint. This is the minimum quality.
2. `layers.png` - what building in layers looks like.
3. `style.*` - optional: the user's own style image, if they added one.

## Hard rules (each one comes from a failed image)

- **3D, rendered, then painted.** A flat 2D drawing has no depth.
- **Photos are for study only.** Never put photo pixels, textures, segmented masks or traced outlines in the image. Look, measure proportions, understand, close the photo, build it your own way. No file in the image pipeline may open a photo.
- **"Outline" means analyse the shape**, imperfections included. Do not trace it.
- **Research first.** Real anatomy, size, behaviour, for each subject. Then check the sizes against each other in metres.
- **Not fur on a skeleton.** Bones, then muscles, then fat and skin, then coat. The inner layers are guides: spend little time on them and never show them.
- **No simple geometry.** No ball nose, no circle eyes, no lips without an edge. Nothing perfectly round, straight, evenly spaced or mirrored.
- **Same level of detail on every subject.** The bear's weak point: it looks smooth beside the salmon.
- **Water, ground and air belong to the scene.** One continuous surface with ripples, splashes and reflections around the subject; never a strip in front of it.
- **Camera focus.** One focus distance; what is nearer or farther goes softer.
- **New scene each time**, unless the user asks to redo one. Keep the look, change the subject.

## The look

- Near-black warm brown background, broken by thin slits or one burst of light.
- Low sun behind the subjects: cream-white rims on hair, fur, feathers, water.
- Sides facing us in warm orange-brown shadow, still readable. Light bounces: nearby colours show up in shadows and in water.
- One cool colour area (teal water, a blue bird, denim) against the warm rest.
- Two subjects facing or moving towards each other across a dark gap.
- Foreground, middle and background at clearly different distances.
- Flat, hard-edged patches of paint, with fine strokes kept in hair, feathers and spray. A few flecks of dust.

## Steps

**1. Set up.** Copy the base into the working folder and prove it runs:
```bash
cp -r ~/.claude/skills/painted-scene/base/. . && bash run.sh draft bear_check
```
Compare `bear_check.png` with `look/bear_and_salmon.png`. If it does not match, fix that first.

**2. Research.** Anatomy, true size and behaviour of each subject, plus close-up photos. Note placement first (what sits where, using eye spacing or head length as the ruler), then how each feature is made.

**3. Stage it.** Decide in metres: camera, focus distance, foreground, middle, background, sun direction, the dark gap. Say the scene to the user in one or two lines, then go on; do not wait.

**4. Build each subject** as its own module, the way `bear.py` is built. Study it alone in front, side and close-up views before it goes in the scene. For the face, work feature by feature:
   - *Eyes:* wet globe set in a socket, cut by the upper lid, dark uneven rim, inner corner, catch-light, looking at something.
   - *Nose:* planes and wings, nostrils that go inwards, groove down to the lip, skin texture.
   - *Mouth:* where each lip starts and ends, overhang, dark gap, chin set behind.
   - *Ears:* thickness, hollow, hairs crossing it.
   - *Coat:* direction, length and colour change by body part; clumps, not an even carpet. Patterns swell, fork and break.

**5. Compare with the study photos**, side by side, feature by feature, zoomed in. Fix the worst thing, repeat. Aim as near to 100% as you can; 80% is not a stopping point. Give honest scores, and only for what was really compared.

**6. Place, light, render.** Draft small, fix, then final.

**7. Paint** (included in `run.sh`). Then zoom into faces: if fur or feathers went smooth, first render larger (`SIZE="1920 1080"`), bring the subject closer and give its near side more bounce light, because small, dim fur has no detail left to paint. `KEEP=1` also protects strokes, but on the bear its effect was small.

**8. Final check** against the reference look:
```bash
bash run.sh compare my_image.png
```
Look at the sheet and answer: same family? same light? same paint? every subject equally detailed? any ball, circle or strip? If one answer is bad, fix it before showing.

**9. Deliver one image** with a short, honest note on what is still weak.

## Working style

- Keep it quick: small drafts, views rendered in parallel, no endless loops, one good image at the end.
- If the user rejects something, find the rule behind it and add it to the hard rules above.

`base/README.md` explains which file does what and what to change for a new scene.
