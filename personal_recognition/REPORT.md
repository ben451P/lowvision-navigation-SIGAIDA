# Personalized Object Recognition: Week 6 Report

**Team:** Personalized Object Recognition / ML · **Branch:** `ml/object-rec` · **Date:** Nov 2026

## Summary

- **Our job in the app:** when the user says "find my keys," the vision team's detector finds every set of keys in view. We decide which one is *theirs*, then hand a direction and vibration strength to the iOS team. We built that whole step and it runs end to end ([demo](#5-the-demo)).
- **The 80% we reported last time was measured on the wrong question.** Re-measured properly on ORBIT (real videos filmed by blind/low-vision people), last week's method scores **58–68%**. With the changes below, it scores **93%** on "which of my things is this?"
- **The genuinely hard case is lookalikes** (your keys vs. a roommate's keys). Out of the box, every model gets **64–70%**. Letting the user say "not mine" once or twice raises that to **82–85%**. The share of lookalikes wrongly called "yours" drops from 36–50% to 2–8%.
- **Recommended model: MobileCLIP2-S0**, the smallest model we tested (11.4M parameters in the image encoder). It ties the 87M-parameter model on accuracy, handles camera problems best, and can also read text descriptions.
- **The biggest risk sits in the hand-off with the vision team, not in our model:** YOLOE-26n found keys in 0 of 51 frames with the prompt "keys," but in 17 of 20 with "bunch of keys." [Section 6](#6-working-with-the-vision-team) lists what we need from them.

## 1. What our team does when someone uses the app

1. **Saving an item (once per item).** The user says "remember my keys" and holds them up while slowly turning them. The vision team's detector boxes the keys in each frame. We keep the 10 sharpest, most varied views, turn each into an embedding (a list of numbers that summarizes how the object looks), and store them on the phone.
2. **Finding it.** The user says "find my keys" and sweeps the phone around. On each frame:
   - The **vision team** detects every keys-like object and returns boxes.
   - **We** compare each box against the stored views and pick the one that matches best, if it matches well enough.
   - The **iOS team** turns our output (`direction: left`, `proximity: near`, `haptic_intensity: 0.9`) into vibration and a spoken cue such as "Your keys, to your left, close."
3. **Correcting it.** If the app points the user to the wrong keys, they say "not mine." We store that view as a known lookalike, and the same mistake rarely happens again (Section 3).

**When we're not needed:** if the user owns only one of something (one wallet, one phone), naming it is enough. Matching the plain item name ("a photo of keys") against the object crop picked the right item **91% of the time** among a person's own belongings, with no saved photos at all. Our saved-photo matching matters when there's more than one of the same kind of thing, which is exactly the case a general detector can't handle.

## 2. Measuring the right accuracy

The ORBIT validation set has 50 personal objects from 6 blind/low-vision people. Each object has "clean" videos (object alone, used here for saving the item) and "clutter" videos (object in a real room, used here as the live camera). We tested three questions:

| Question | Why it matters | Test |
|---|---|---|
| **A. Which of my things is this?** | Telling the user's items apart from each other | Pick the right item among the person's own 5–11 items. Random guessing scores 13%. |
| **B. Mine or someone else's?** | The personalization problem itself | 9 groups of the same item owned by different people (keys ×4, wallets, phones, sunglasses, watches, headphones, remotes, keyboards, front doors) |
| **C. What breaks it?** | Phones held by people who can't see the screen | Question A with simulated motion blur, defocus, darkness, overexposure, and distance |

Last week's method (one photo, whole frame) scores **58–68%** on question A. The earlier 80% came from a handful of web images, which is easier than real cluttered rooms.

## 3. How we raised accuracy

![Accuracy steps](results/chart_accuracy_steps.png)

Each change below is cheap and matches how the app would actually work:

| Change | Question A (MobileCLIP2-S0) | Why it works |
|---|---|---|
| 1 photo, whole frame (last week) | 68% | |
| Save 10 views instead of 1 | 76% | Covers different angles and lighting |
| Compare the detector's box, not the whole frame | 92% | Background stops dominating the match |
| Use 0.5 s of video instead of 1 frame | 92% | One bad frame doesn't decide |
| Save both whole and cropped views | **93%** | Covers both close-up and in-context looks |

**Lookalikes (question B)** improve most when the user can correct the app:

![Corrections](results/chart_lookalike_corrections.png)

| Model | No corrections | After 1 "not mine" | After 2 |
|---|---|---|---|
| MobileCLIP2-S0 | 64% | 74% | 82% |
| DINOv2-small | 69% | 83% | 84% |
| DINOv2-base | 69% | 78% | 82% |
| SigLIP-base | 70% | 79% | 85% |

Balanced accuracy averages "finds your item" and "rejects the lookalike," so 50% is a coin flip. Each correction is tested on clips the model never saw during that correction.

**Things we tried that didn't help:** per-item cutoffs computed from the item's own photos (they almost never said "yours"), and normalizing scores against a bank of other people's objects (no consistent gain).

## 4. Model recommendation

| Model | Image encoder size | Q.A best | Q.B after 2 corrections | Worst camera problem | Reads text? | ms/image (Mac) |
|---|---|---|---|---|---|---|
| **MobileCLIP2-S0** | **11.4M** | **93%** | 82% | 81% (far away) | Yes | 16 |
| DINOv2-small | 22.1M | 92% | 84% | 76% (far away) | No | 12 |
| DINOv2-base | 86.6M | 93% | 82% | 81% (far away) | No | 22 |
| SigLIP-base | 92.9M | 89% | 85% | **52%** (far away) | Yes | 21 |

**Pick MobileCLIP2-S0.** It's the smallest, ties the largest on question A, and is close on question B once corrected. It holds up under blur, darkness, and distance (SigLIP drops to 52% when the object is far away). Apple built it for iPhones, and because it also understands text, one model can cover both "find a water bottle" (description) and "find *my* water bottle" (saved views). DINOv2-small is the backup if lookalike accuracy turns out to matter more than size. Phone speed hasn't been measured yet; the Mac timings above only compare the models against each other.

![Failure modes](results/chart_failure_modes.png)

Distance hurts most: a far-away object is only a few pixels wide. That's a capture problem the app can address by telling the user to move closer once the detector has a candidate.

## 5. The demo

`demo.py` runs the full pipeline (vision team's YOLOE-26n, our MobileCLIP2-S0 matcher, SQLite item store, then direction, proximity, vibration strength, and spoken cue) on a webcam, video file, or ORBIT frames. `run_demo_orbit.sh` reproduces the presentation clips; `results/demo/demo_reel.mp4` is the captioned highlight video.

| Scene | Said "yours" |
|---|---|
| Owner's keys in a messy room | 100% of frames |
| Owner's wallet | 99% |
| Someone else's keys, no correction | 62% (wrong) |
| Same keys after **one** "not mine" (taught on a different clip) | **10%** |
| Owner's keys after the correction | 100% (still found) |
| Someone else's wallet, no correction | 91% (wrong) |

The last row is the honest takeaway. Without a correction, the shared cutoff still lets same-kind lookalikes through, so the "not mine" step should be part of the app's design rather than an optional extra.

Speed on this Mac: detector about 60 ms plus our matcher about 20 ms per frame, so roughly 11 frames per second including both models.

Live version: `python demo.py find --name "my keys" --source 0 --show --speak`. Press `y` or `n` to confirm or correct the current match.

## 6. Working with the vision team

**The hand-off.** They send us their existing detection format; we send back one event per frame.

```
vision → us:   {"label": "keys", "confidence": 0.31, "box_xyxy": [l, t, r, b]}       (per detection)
us → iOS:      {"item": "my keys", "found": true, "match_confidence": 0.86, "direction": "center",
                "proximity": "near", "haptic_intensity": 0.91, "box_xyxy": [...]}  (per frame)
```

`direction` uses the same left/center/right thirds as the hazard filter, so the user hears one consistent convention.

**What we need from them:**
1. **Personal-item categories in their vocabulary.** The current export has 15 navigation classes (person, chair, door, stairs, ...). Of those, only backpack and towel are personal items. Keys, wallet, phone, glasses, remote, and cup should be added. Their week 6 task "add more classes" is the place to do it.
2. **Better prompt wording.** On ORBIT keys clips, "keys" found keys in 5 of 20 frames; "bunch of keys" found them in 17 of 20, and "keychain" in 15 of 20.
3. **A low confidence cutoff when searching for a personal item** (we use 0.05, versus their 0.25). Extra wrong boxes are fine because our matcher rejects them; a missed box can't be recovered.
4. **One box per object across prompts.** Two prompts for the same category produce duplicate boxes. Our demo removes overlapping boxes; their C++ path should do the same.
5. **Segmentation masks, later.** Cropping already gave our biggest gain (76% → 92%). Masks would remove the remaining background.

**Why we keep personalization in our stage, not theirs:** prompts are fixed into YOLOE's weights when it's exported, so per-user items can't live in the detector without re-exporting it for each user. The detector stays general ("keys"); the user's specific keys live in our on-phone store.

**What we give them:** each item's real size (`real_size_cm`, stored at enrollment) for their known-size distance formula (D ≈ f × H / h). It's exact for a specific personal item, unlike a generic chair.

## 7. Limitations

- **Small test set:** 50 objects from 6 people, with only 9 lookalike groups for question B. The shared cutoff (0.67) was also chosen on ORBIT validation, so treat these numbers as estimates, not guarantees.
- **Low resolution:** ORBIT frames are 224×224 pixels; a phone camera gives much more detail, so these results are probably pessimistic.
- **Simulated camera problems:** the blur, darkness, and distance effects are synthetic, not real phone captures.
- **No phone yet:** all timings are from a Mac. Export to ONNX/Core ML and on-phone speed are not done.
- **Detector dependency:** if the detector never boxes the item, we can only fall back to scanning fixed windows of the frame, which is slower and less precise.

## 8. Next steps

1. Agree on the hand-off format above with the vision team, and get personal-item categories plus better prompts into their export.
2. Test on our own items with a real phone camera: the team's keys, wallets, and bottles, including two identical items.
3. Export MobileCLIP2-S0's image encoder to ONNX/Core ML and measure speed on an iPhone.
4. With the iOS team, design the spoken "not mine / yes, that's it" confirmation into the flow.
