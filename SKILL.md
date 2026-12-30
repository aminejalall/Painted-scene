---
name: painted-scene
description: Make a still image in a painted cinematic style. Subjects are sculpted quickly in code for true form, light, scale and any camera angle, then the frame itself is painted stroke by stroke into a PNG. Use when the user asks for a new image, scene, illustration, portrait or animal picture in this look, wants the same subject from another angle, wants a film frame studied, or says "painted scene", "like the bear and the salmon" or "same art style". Stills only; not for video, logos, diagrams or UI.
---

# Painted scene

**Sculpt to know, paint to show.** A fast sculpt gives what is hard to paint by guesswork: form, light, scale, perspective. The painter gives what 3D does badly: skin, hair, eyes, touch. The sculpt is never seen in the picture.

**Before anything else, open the files in `look/`**, then run the example:
```bash
cp -r ~/.claude/skills/painted-scene/base/. . && bash run.sh make studio/whale.py whale.png
```

## Pick the route

| The picture needs | Route |
|---|---|
| Several angles, exact scale, big perspective, or later animation | **Mixed** (default): `clay` -> `bridge` -> `frame` |
| One picture from one side, or a study of a frame | **Painted only**: `frame`. Closest touch, but a new angle means starting again |
| Glass, clear water, real wood or stone up close | **Rendered base**: `stage` + `textures` (Poly Haven), then paint over it |

Combine them in one picture: a mixed subject on a painted sky is normal.

Measured on one film face (raw likeness): painted only 85%, mixed 70%, but the mixed one also gave two new angles in 3 seconds each. A fully rendered 3D scene from the same film stopped at 73%.

## Hard rules (each one comes from a failed image)

- **One mass, like clay.** Start from a single continuous form, then add and carve. Never assemble balls and tubes and smooth the joins; it always looks glued.
- **Faces are one skin** stretched through about 75 measured landmarks (`skin`), with lids, lips and nostrils drawn on it.
- **Bones and muscles are guides.** They decide where edges are hard (bone near the surface) or soft (fat, muscle). Spend little time there and never show them.
- **Real sizes, in metres.** Run `scale_check`. A whale was once drawn hardly bigger than a rowing boat because it stood far behind it. A giant needs something small at the same distance.
- **No circles.** Eyes, nostrils and mouths are uneven curves, cut by lids and lips.
- **Never copy and call it painting.** Strokes that take their colour from a source picture reach 99%, but only because the source is there; nothing new can be made that way. Say which one you did.
- **Subjects are studied, never pasted or traced.** Real photo *materials* (wood, stone, cloth) are welcome, from free libraries, with credit.
- **Same level of detail on every subject.** Water, ground and air belong to the scene.
- **New scene each time**, unless asked to redo one.

## The look

- Near-black warm background, broken by thin slits or one burst of light.
- Low sun behind the subjects: cream rims on hair, fur, feathers, water.
- Sides facing us in warm orange-brown shadow, still readable, with nearby colours bouncing in.
- One cool colour area against the warm rest.
- Subjects facing each other across a dark gap; foreground, middle and background clearly apart.
- Flat, hard-edged patches, with fine strokes only in hair, feathers and spray. A few flecks of dust.
- Film camera habits: held at the subjects' eye height, still, one clear idea per frame.

## Steps

**1. Study.** Look up each subject and write a short sheet:
   - *Form:* front and side outline, with one ruler (head length, eye width).
   - *Fat, muscle, bone:* what is soft, what is hard.
   - *Light:* matt, wet, or thin enough to glow. How colour shifts in shadow.
   - *Coat:* direction, length and thickness at 15 to 20 places.
   - *Markings:* what tells this animal from a similar one. A plain brown wolf reads as a bear.

**2. Stage.** Lens, distances, sizes, sun. Plan three values: dark, middle, light.

**3. Sculpt, big to small.** Main mass from the front and side outlines, then secondary masses, then carving. Pose last. Check with `sheet` from every side after each change; it takes about a second. Compare front and side with the study before going on. Stop when the form is right: fine detail belongs to the painter.

**4. Bridge.** `Guide(frame, cam, parts, sun=...)`, then:
   - `under()` lays flat colour planes from the form and light.
   - `strands()` paints hair and fur with real overlap and rim light.
   - `line()` and `shape()` draw features fixed to the body (lids, lips, grooves, markings), so they turn with it.
   - `learn()`: paint the colours you want in one view, push them back onto the model, and every other angle has them.

**5. Paint the frame.** Background first, soft. Then the bridge layers. Then by hand: broad strokes along the form, `glaze()` to group values, eyes and mouth, rim accents, spray and dust last.
   - *Eye:* almond with a low inner corner, iris cut by the upper lid, lid shadow on the ball, one or two catch-lights, lashes in uneven clumps. No hair across it.
   - *Nose:* top, side and lit underside planes, soft crease at the wing.
   - *Mouth:* dark inside, upper lip darker, corners tucked in, teeth never pure white.
   - *Skin:* hue changes by area, freckles in clusters.
   - *Hair:* a mass with gaps first, locks next, single hairs last.
   - *Water:* marks shrink towards the horizon, light path under the sun, broken reflections, foam in front of whatever stands in it.

**6. Learn from frames.** Put a grid over one, find the camera with `solve_camera`, rebuild it, and score it:
```bash
bash run.sh score target.png mine.png unrelated1.png unrelated2.png
```
Give both numbers. *Raw* flatters, because dark pictures look alike. *Calibrated* is 0 for an unrelated frame and 100 for the same one. Fix the lowest line first. Studies of someone else's film stay private.

**7. Check and deliver.** Zoom into faces, edges and where things meet the ground or water. Right sizes, nothing glued, nothing flat, no circles? Deliver one image with a short, honest note on what is still weak.

## Working fast

- A view takes 3 to 6 seconds, so look, fix the worst thing, repeat. Never spend minutes on one try.
- No Blender while sculpting or painting. Run independent pictures at the same time.
- Solve instead of guessing: camera from landmarks, pigment from wanted colour and light.
- If the user rejects something, find the rule behind it and add it above.
