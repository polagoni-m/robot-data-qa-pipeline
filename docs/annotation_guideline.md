# 3D object annotation guideline (tracked cuboids, LiDAR + camera)

This guideline defines how objects are labelled as tracked 3D cuboids in driving sequences, and how the
automatic label-QA checks in this repository (`src/rdqa/avqa/sql/`) test each rule. It was written for
this project. The class names and attribute codes match the KITTI raw tracklet format, so the checks
can run on the KITTI labels, but this is not KITTI's own annotation manual.

Contents: [1 Scope](#1-scope-and-conventions) · [2 Classes](#2-classes) · [3 Box fitting](#3-box-fitting)
· [4 Attributes](#4-occlusion-and-truncation) · [5 Consistency across frames](#5-consistency-across-frames)
· [6 Edge cases](#6-edge-cases) · [7 QA checks per rule](#7-how-the-qa-checks-map-to-the-rules)
· [8 Triage](#8-triage-of-a-flag)

## 1 Scope and conventions

- **What is labelled:** every traffic participant and road obstacle of the classes in section 2 whose
  centre is within the annotated region (here: the front camera's field of view, up to the range where
  the LiDAR still shows a shape, about 80 m).
- **Frame:** the LiDAR (ego) frame: x forward, y left, z up, metres. A box is stored as its **bottom
  centre** `(x, y, z)`, size `(l, w, h)` and **yaw** around z. `l` runs along the object's heading,
  `w` across it, `h` from the ground contact to the highest rigid point.
- **Rate:** every frame of the sequence (10 Hz). Key frames may be drawn by hand and the frames in
  between interpolated, but every frame must pass the rules below after interpolation.
- **One object, one track:** a physical object keeps one track ID for as long as it is labelled.

## 2 Classes

| class | definition | includes | does not include |
|---|---|---|---|
| **Car** | passenger vehicle for up to ~8 people | sedans, hatchbacks, SUVs, station wagons, pickups without a trailer, police cars, taxis | vans and minibuses (Van) |
| **Van** | boxy vehicle with a high roof built to carry goods or a group | delivery vans, minibuses, campervans | large box trucks (Truck) |
| **Truck** | heavy goods vehicle or bus | box trucks, tractor units, semi-trailers, city buses, coaches, garbage trucks | trailers parked on their own (Misc) |
| **Tram** | rail vehicle running on the road | trams, light rail | trains on a separate track bed (not labelled) |
| **Pedestrian** | person standing, walking or running | people pushing a bike or a pram, children, people with luggage | a person riding a bike (Cyclist), sitting people (Person (sitting)) |
| **Cyclist** | a person riding a bicycle, plus the bicycle, as one object | riders on bicycles, e-bikes and kick scooters | parked bicycles without a rider (Misc), motorbikes if the project has a separate class |
| **Person (sitting)** | a person sitting on a chair, bench, step or the ground | people sitting at a café table | people sitting inside a vehicle (not labelled separately) |
| **Misc** | other movable road objects that matter for driving | trailers, parked bicycles, construction machines, wheelchairs, large carts | static infrastructure (poles, signs, walls), vegetation |

Decision rules when unsure:
1. Choose by **function and shape**, not brand: a pickup is a Car, a high-roof Sprinter-type van is a Van.
2. **Rider + vehicle = one box.** Never label the person on a bicycle as a separate Pedestrian.
3. When the class is still ambiguous after looking at all frames of the track, pick the closest class
   and add the review comment `class_uncertain`; do not change the class part way through the track.

## 3 Box fitting

1. **Tight cuboid.** The box encloses all points of the object's rigid body and nothing else. Leave
   out side mirrors, antennas, open doors and loose loads that stick out less than 0.3 m; include
   tow bars and roof boxes that are part of the vehicle.
2. **Ground contact.** The bottom face touches the road (the lowest wheel or foot contact). A box may not
   float above or sink into the ground by more than 0.1 m.
3. **Hidden parts.** If part of the object is occluded or outside the sensor's view, the box still
   covers the **whole object** at its real size. Take the size from the frames where the object is best
   seen; the occlusion and truncation fields (section 4) record what was visible.
4. **Heading (yaw).** Points the way the object faces:
   - vehicles: the front of the vehicle, whether it is driving forward, reversing or parked;
   - pedestrians: the direction the torso faces (not the head); when it is impossible to tell,
     use the walking direction;
   - cyclists: the direction of the bicycle's front wheel.
   Heading accuracy target: ±5° for vehicles, ±15° for pedestrians.
5. **Centre.** The bottom-centre of the fitted cuboid, not the centre of the visible points.
6. **Size.** `l >= w` for vehicles. Plausible ranges (out of range means re-check the class or the fit):
   Car l 3.0-5.5 m, Van 4.0-7.0 m, Truck 5.5-20 m, Pedestrian w and l 0.3-1.0 m, h 1.0-2.1 m,
   Cyclist l 1.4-2.0 m.

## 4 Occlusion and truncation

Both are set **per frame**, from what the camera shows.

| field | value | meaning |
|---|---|---|
| occlusion | 0 | fully visible |
| | 1 | partly occluded: roughly up to half of the object is hidden by other objects |
| | 2 | largely occluded: more than about half is hidden |
| | -1 | unknown (the annotator could not judge it) |
| truncation | 0 | entirely inside the image |
| | 1 | cut by the image border |
| | 2 | outside the image (labelled from the LiDAR only) |
| | 99 | ignore: the object is in a region that is not annotated |

Occlusion changes smoothly as objects pass each other; a single-frame jump from 0 to 2 and back is
usually a mistake.

## 5 Consistency across frames

These rules apply to the whole track and are what the automatic checks test.

| ID | rule |
|---|---|
| **T1 one class per track** | The class never changes inside a track. If an earlier decision was wrong, fix it on every frame. |
| **T2 one size per rigid object** | l, w and h stay the same in every frame for vehicles (one size per track). Pedestrian and cyclist boxes may change by at most 15% (arms, legs, pedalling). |
| **T3 no gaps** | A track has a box in every frame between its first and last frame. If the object is fully hidden for a few frames, interpolate its box through the occlusion with `occlusion = 2`. |
| **T4 one ID per object** | When an object re-appears after an occlusion, it keeps its old ID. A new ID is only used for a new physical object. |
| **T5 physically plausible motion** | The box moves no faster than the class can (Car / Van 40 m/s, Truck 35, Tram 25, Cyclist 15, Pedestrian 7, sitting person 3 m/s) and does not jump: every position lies close to the path through its neighbouring frames (1.0 m for vehicles, 0.6 m for cyclists, 0.5 m for people). |
| **T6 continuous heading** | Heading changes smoothly. A 180° turn between two frames (front and back swapped) is an error. |
| **T7 one box per object** | Two boxes never describe the same object in the same frame. |
| **T8 class fits the motion** | The object's speed over the track fits the class (a "pedestrian" at car speed is a class error or a tracking error). |

## 6 Edge cases

| situation | label |
|---|---|
| Person pushing a bicycle | Pedestrian; the bicycle is not labelled separately |
| Person getting on or off a bicycle | Pedestrian until the person rides; then a **new** track with class Cyclist (the class rule T1 is kept by splitting the track at the change, with a review comment) |
| Car towing a trailer | Car + a separate Misc box for the trailer |
| Articulated bus or tram | one box per rigid segment, each with its own track |
| Vehicle on a car transporter | the transporter is a Truck; the carried cars are not labelled |
| Reflections in windows, people on posters or screens | not labelled |
| Mannequins, statues | not labelled |
| Group of pedestrians very close together | one box per person, even if the boxes touch; do not merge |
| Object entering the view at the image border | labelled from the first frame it is recognisable, with `truncation = 1` |
| Object fully occluded for a few frames | track continues (T3, T4) with `occlusion = 2`; the box follows the interpolated path |
| Parked car with an open door | box fitted to the body without the door |
| Emergency vehicle | Car, Van or Truck by its shape |

## 7 How the QA checks map to the rules

All checks run in PostgreSQL over the table `av_labels` (one row per object per frame). Each uses window
functions over a track: `PARTITION BY drive, track_id ORDER BY frame`, with `LAG` / `LEAD` to compare a
row with its neighbours. Thresholds come from `qa_class_limits` (per class) and the parameters in
`src/rdqa/avqa/checks.py`. The scores are from injecting known errors into copies of the KITTI labels
(5 seeds × 30 errors per type) and from running the checks on the unmodified labels
(`results/av_label_qa/REPORT.md`).

| rule | check (SQL file) | what it flags | threshold | precision / recall on injected errors | flags on clean KITTI labels |
|---|---|---|---|---|---|
| T1 | `class_flicker.sql` | rows whose class is a minority class in their track (`COUNT(*) OVER (PARTITION BY track, cls)`) | less than half the track | 1.000 / 1.000 | 0 |
| T2 | `size_jump.sql` | rows whose l, w or h deviates from the track median | 10% vehicles, 15% people | 1.000 / 0.918 | 0 |
| T3 | `track_gap.sql` | `frame - LAG(frame) > 1` | any skipped frame | 1.000 / 1.000 | 0 |
| T4 | `id_switch.sql` | a track that starts 1-3 frames after another track of the same class ended, within 2 m of where that track was heading | 2.0 m, 3 frames | 0.987 / 1.000 | 0 |
| T5 | `teleport_speed.sql` | speed into and out of a row above the class limit while skipping the row is plausible | class `vmax_mps` | 0.929 / 0.433 | 1 |
| T5 | `position_spike.sql` | distance to the position interpolated between `LAG` and `LEAD`, local maximum only | class `spike_m` | 0.964 / 0.880 | 1 |
| T6 | `heading_flip.sql` | heading change from the previous AND to the next row above the threshold | 90° | 1.000 / 1.000 | 0 |
| T7 | `duplicate_track.sql` | two tracks closer than max(0.4 m, half the narrower width) in the same frame; the shorter track is flagged | see left | 0.998 / 0.750 | 0 |
| T8 | `class_speed_implausible.sql` | tracks whose median speed is above the class limit | class `vmax_mps` | not scored (no injected type) | 5 tracks |

Where the checks stop seeing errors (`results/av_label_qa/recall_by_magnitude.csv`): size changes
below 10% (recall 0 of 21), position offsets below 1 m (1 of 19), duplicates offset by 0.75-1.0 m
(27 of 198). For position errors the speed rule alone finds 43% of the injected offsets and the
spike rule 88%: a speed limit only fires when the offset is more than the class could cover in 0.1 s,
while the spike rule compares the row with its own neighbours.

Rules without an automatic check yet: tight fit and ground contact (needs the LiDAR points), heading
direction vs the direction of travel for moving vehicles, occlusion flicker (rule in section 4), size
ranges per class (section 3.6) and the edge cases in section 6.

## 8 Triage of a flag

A flag is a question, not a verdict. For each flagged row the reviewer opens the sequence around it and
decides:

1. **Label error**: fix it (all frames of the track if the error is a track-level one such as a class),
   and record the error type, so the error rate per type can be tracked over time.
2. **Real but unusual behaviour** (an object really turning on the spot, a jogger at 6 m/s): mark the
   flag as "accepted", with a short reason. If one rule produces many accepted flags, the threshold or
   the rule is reviewed, not the labels.
3. **Upstream data problem** (bad ego pose, timestamps): send to the data pipeline owner; the label is
   not changed. Example from this project: the GPS position of KITTI drive 0093 jumps by up to 9 m per
   frame (`results/av_label_qa/oxts_gps_jumps.json`). Placing the labels in a world frame with that
   position would make every object in those frames look like it teleported, so the checks use a
   dead-reckoned ego trajectory instead (`src/rdqa/avqa/labels3d.py`).

What the checks found on the unmodified KITTI labels (`results/av_label_qa/clean_label_flags.csv`):
three Pedestrian tracks in drive 0093 move at a median 11.6-11.8 m/s and two Person (sitting) tracks at
4.0 and 5.8 m/s. Those speeds do not fit the class: they are probably cyclists or other moving riders
labelled with the wrong class, or tracks placed on the wrong object. One car row in drive 0009 lies
1.01 m off its interpolated path (just above the 1.0 m limit) and the last row of one of the sitting-person
tracks is above its speed limit. None of these were checked against the images; they are flags to review,
not confirmed errors.
