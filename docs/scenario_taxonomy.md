# Driving-scenario taxonomy and automatic tagger

Definition file: [`configs/scenario_taxonomy.yaml`](../configs/scenario_taxonomy.yaml) (all thresholds).
Code: [`src/rdqa/avqa/tagger.py`](../src/rdqa/avqa/tagger.py). Results:
[`results/av_label_qa/`](../results/av_label_qa/) (`scenario_tag_distribution.csv`,
`scenario_tags_by_split.csv`, `scenario_tags_per_drive.csv`, `cut_in_events.csv`, `REPORT.md`).

The tagger reads only two things: the KITTI raw 3D tracklets (class, box, heading, occlusion,
truncation per object per frame) and the OXTS ego motion. There is **no map, no lane geometry and no
traffic-light state**, so lane and right-of-way tags are kinematic proxies: they say who moves where,
not who legally has priority.

## Inputs and frames

| quantity | source |
|---|---|
| object position, heading in the ego frame (x forward, y left) | tracklet pose (Velodyne frame) |
| ego pose in a world frame fixed to the first frame | OXTS roll/pitch/yaw + **dead-reckoned** position (integrated `vf`, `vl`, `vu`; in drive 0093 `vf`, `vl` from LiDAR scan matching) |
| object position in the world frame | ego pose × IMU-to-Velodyne calibration × tracklet pose |
| ego speed, yaw rate, forward acceleration | world trajectory (central differences), OXTS `wu`, OXTS `af` |

Why dead reckoning: the GPS position of drive 0093 jumps (GPS-derived speed up to 89.6 m/s at frame 153
while the OXTS velocity says 8.1 m/s; 151 of 432 frame steps have a GPS speed above 1.5× the OXTS speed,
`results/av_label_qa/oxts_gps_jumps.json`). In the other six drives the maximum speeds from the two sources agree
within 0.1 m/s. Integrated velocity drifts slowly but is smooth from frame to frame, which is what speeds and TTC need.

Drive 0093's OXTS velocity is wrong as well (7.3 m/s sideways around frame 153, a negative forward
velocity around frame 271). The runner compares OXTS with ICP between consecutive Velodyne scans and
uses the scan-matching velocity where the median difference is above 1.0 m/s: drive 0093 only (3.53 m/s;
the other six drives 0.05-0.27 m/s, `results/av_label_qa/ego_velocity_check.json`).

## Object-level attributes (one value per label row)

| attribute | values | rule |
|---|---|---|
| distance bin | 0-10, 10-20, 20-40, 40-60, 60+ m | BEV range `sqrt(x² + y²)` from the Velodyne |
| occlusion level | fully_visible, partly_occluded, largely_occluded, unknown | KITTI occlusion 0 / 1 / 2 / -1 |
| truncation level | in_image, truncated, out_of_image, ignore_region | KITTI truncation 0 / 1 / 2 / 99 |
| TTC bin | <1.5 s, 1.5-3 s, 3-5 s, 5-10 s, ≥10 s, not_closing | in-path objects only (see below) |
| class group | vehicle (Car, Van, Truck, Tram), vru (Pedestrian, Cyclist, Person (sitting)), other (Misc) | |

## How TTC is computed

1. **Object velocity** in the world frame: central difference of the box's world position over the
   timestamps of the track (`np.gradient`; one-sided at the first and last frame). Ego velocity: the same
   on the ego trajectory.
2. **Relative velocity in the current ego frame**: `v_rel = R(ego_yaw)ᵀ · (v_obj − v_ego)`.
   `v_rel,x < 0` means the object is getting closer along the ego's forward axis.
3. **Ego path corridor**: the ego path is predicted as an arc with curvature `κ = yaw_rate / speed`
   (straight below 1 m/s). An object is *in path* if `x > 0` and its lateral offset from the arc,
   `|y − κx²/2|`, is at most 1.8 m (a 3.6 m wide corridor).
4. **Gap**: `gap = x − l/2 − 2.0 m`, where 2.0 m is an approximate Velodyne-to-front-bumper distance
   (an assumption, stated in the YAML).
5. **TTC** = `gap / closing_speed`, `closing_speed = −v_rel,x`, only when the closing speed is at
   least 0.3 m/s and the gap is positive. In-path objects that are not closing get `not_closing`.
6. **Frame tag**: the bin of the smallest TTC among the in-path objects of the frame.

This is a first-order (constant velocity) TTC along the ego's forward axis. It ignores the objects'
lateral motion and any braking, and the arc is only a prediction from the current yaw rate. It is a
tagging tool for finding and balancing scenarios, not a safety metric.

## Frame-level scenario tags

| family | tag | rule (thresholds in the YAML) |
|---|---|---|
| ego motion | `ego_stationary` / `ego_moving` | speed < 0.5 m/s / ≥ 0.5 m/s |
| | `ego_turning_left` / `ego_turning_right` | yaw rate > 0.10 / < −0.10 rad/s |
| | `ego_braking` | forward acceleration < −1.5 m/s² |
| lead vehicle | `lead_vehicle_following` | vehicle in path within 60 m, heading within 30° of the ego, ego ≥ 2 m/s |
| | `queued_behind_lead` | same, ego < 0.5 m/s |
| cut-in | `cut_in` | a vehicle enters the corridor (first in-path frame of the arc corridor above, previous frame labelled and outside), was ≥ 2.5 m to the side 1 s earlier, moves toward the ego path at ≥ 0.3 m/s **in the world frame** (so an ego lane change does not count), heading within 45°; the event frame and the next 10 frames are tagged |
| VRU | `vru_present` | any pedestrian, cyclist or sitting person labelled |
| | `vru_near` | VRU within 15 m |
| | `vru_in_path` | VRU ahead within 30 m and 3 m laterally |
| | `vru_crossing` | VRU ahead within 40 m, within 10 m laterally, moving toward the ego path at ≥ 0.5 m/s |
| right-of-way proxies | `crossing_traffic` | moving (≥ 2 m/s) vehicle ahead within 50 m, heading 60-120° relative to the ego |
| | `oncoming_traffic` | moving vehicle ahead within 60 m, heading ≥ 150° relative to the ego |
| | `left_turn_across_oncoming` | `ego_turning_left` and `oncoming_traffic` (unprotected-left candidate) |
| | `ego_yielding_candidate` | `ego_stationary` and (`crossing_traffic` or `vru_crossing`) |
| TTC | `ttc<1.5s` … `ttc>=10s`, `not_closing` | minimum in-path TTC (above) |
| density | `density_none`, `density_1-3`, `density_4-9`, `density_10+` | vehicles within 40 m |

**Sequence level**: contiguous runs of a frame tag inside a drive are *events*
(`tagger.tag_events`); the distribution table reports both frames and events per tag, and how many of
the 7 drives contain the tag.

## Results on the 7 KITTI raw drives (2,567 frames, `results/av_label_qa/REPORT.md`)

| tag | frames | share | events | drives |
|---|---|---|---|---|
| lead_vehicle_following | 862 | 33.6% | 51 | 6 |
| vru_present | 524 | 20.4% | 15 | 5 |
| oncoming_traffic | 523 | 20.4% | 14 | 5 |
| vru_near | 220 | 8.6% | 13 | 5 |
| crossing_traffic | 140 | 5.5% | 7 | 4 |
| vru_in_path | 132 | 5.1% | 7 | 3 |
| ego_yielding_candidate | 60 | 2.3% | 2 | 2 |
| vru_crossing | 59 | 2.3% | 12 | 3 |
| cut_in | 33 | 1.3% | 3 | 1 |
| ttc<1.5s | 15 | 0.6% | 4 | 2 |
| left_turn_across_oncoming | 5 | 0.2% | 1 | 1 |

The safety-relevant tags are rare: 3 cut-in events (3 vehicles, all in drive 0093, not reviewed against
the images), 4 short episodes with an in-path TTC below 1.5 s, and VRU crossings in 3 of the 7 drives. A model or a QA sample
drawn uniformly from these frames would see almost none of them, which is the point of tagging: rare
scenarios can be over-sampled for review and evaluation.

## Limitations

- KITTI tracklets cover the camera's field of view; objects behind or beside the ego are mostly not
  labelled, so "crossing" and "oncoming" only see what is in front.
- Right-of-way tags are proxies from motion only; a vehicle crossing ahead may have had a green light.
- The TTC is constant-velocity and one-dimensional; the 2.0 m front offset is approximate.
- Tags were checked on synthetic scenes with known answers (`tests/test_avqa_tagger.py`), not against a
  hand-labelled scenario set; no person reviewed the tags on KITTI.
