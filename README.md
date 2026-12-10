<!-- PAI-SG-LINKS:BEGIN -->
## Project Links

- [Project Portal](https://statera-workshop.github.io/#repo-mot_tbd_deepeiou)
- [Statera Workshop Portal](https://statera-workshop.github.io/)
<!-- PAI-SG-LINKS:END -->

# MOT_TbD_DeepEIoU

**Deep-EIoU** - online multi-object tracking by detection on
KITTI-MOTS (box level, car / pedestrian).

- Paper: Huang et al., WACV 2024 workshops; official code: `hsiangwei0903/Deep-EIoU`
- Principle: iterative expansion-IoU matching on the last observed box + ReID, no motion model in matching
- Implementation: common/mot/trackers_v12.py (`deepeiou`)
- Verification: **Full verification** (MOT v1.2 protocol).

### Results (Deep-EIoU, KITTI-MOTS val, full verification)

| run | HOTA | DetA | AssA | MOTA | IDF1 | IDSW | car HOTA | pedestrian HOTA | tracker ms | causal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cascade_rcnn_reid | **0.628** | 0.597 | 0.662 | 0.655 | 0.750 | 187 | 0.707 | 0.548 | 0.27 | OK |
| libra_rcnn_reid | **0.600** | 0.559 | 0.649 | 0.549 | 0.721 | 239 | 0.713 | 0.487 | 0.34 | OK |
| faster_rcnn_reid | **0.594** | 0.551 | 0.643 | 0.606 | 0.733 | 233 | 0.698 | 0.490 | 0.32 | OK |
| dynamic_rcnn_reid | **0.564** | 0.552 | 0.580 | 0.595 | 0.693 | 246 | 0.658 | 0.471 | 0.30 | OK |
| gfl_reid | **0.519** | 0.461 | 0.585 | 0.505 | 0.619 | 98 | 0.623 | 0.415 | 0.27 | OK |
| retinanet_reid | **0.516** | 0.496 | 0.539 | 0.560 | 0.642 | 141 | 0.624 | 0.408 | 0.27 | OK |
| atss_reid | **0.512** | 0.457 | 0.577 | 0.485 | 0.634 | 114 | 0.599 | 0.425 | 0.53 | OK |
| v6_reid | **0.509** | 0.463 | 0.563 | 0.530 | 0.637 | 130 | 0.636 | 0.382 | 0.30 | OK |
| tood_reid | **0.499** | 0.445 | 0.561 | 0.484 | 0.597 | 100 | 0.625 | 0.373 | 0.30 | OK |
| ppyoloe_reid | **0.481** | 0.441 | 0.526 | 0.486 | 0.586 | 138 | 0.662 | 0.300 | 0.35 | OK |
| fcos_reid | **0.478** | 0.429 | 0.536 | 0.478 | 0.577 | 97 | 0.585 | 0.371 | 0.41 | OK |
| x_reid | **0.450** | 0.417 | 0.489 | 0.476 | 0.560 | 140 | 0.612 | 0.289 | 0.25 | OK |
| v9_reid | **0.445** | 0.389 | 0.513 | 0.438 | 0.522 | 113 | 0.604 | 0.286 | 0.23 | OK |
| rtmdet_reid | **0.443** | 0.379 | 0.522 | 0.421 | 0.541 | 109 | 0.602 | 0.285 | 0.30 | OK |
| v8_reid | **0.438** | 0.380 | 0.508 | 0.431 | 0.521 | 113 | 0.605 | 0.271 | 0.22 | OK |
| v10_reid | **0.435** | 0.395 | 0.480 | 0.452 | 0.524 | 126 | 0.600 | 0.269 | 0.25 | OK |
| v11_reid | **0.430** | 0.365 | 0.511 | 0.406 | 0.504 | 99 | 0.611 | 0.248 | 0.22 | OK |
| deformable_detr_reid | **0.428** | 0.426 | 0.432 | 0.475 | 0.531 | 192 | 0.527 | 0.329 | 0.28 | OK |
| x2_reid | **0.425** | 0.374 | 0.485 | 0.414 | 0.523 | 108 | 0.586 | 0.265 | 0.32 | OK |
| v12_reid | **0.407** | 0.336 | 0.496 | 0.378 | 0.469 | 82 | 0.583 | 0.230 | 0.24 | OK |
| v1_reid | **0.387** | 0.345 | 0.436 | 0.394 | 0.500 | 165 | 0.523 | 0.251 | 0.26 | OK |
| v13_reid | **0.364** | 0.305 | 0.457 | 0.343 | 0.411 | 82 | 0.576 | 0.152 | 0.22 | OK |
| v26_reid | **0.339** | 0.292 | 0.402 | 0.342 | 0.406 | 80 | 0.578 | 0.100 | 0.23 | OK |
| fairmot | **0.326** | 0.286 | 0.372 | 0.338 | 0.389 | 98 | 0.467 | 0.184 | 0.21 | OK |
| centernet_reid | **0.305** | 0.261 | 0.359 | 0.299 | 0.355 | 76 | 0.472 | 0.138 | 0.20 | OK |
| ssd_reid | **0.283** | 0.260 | 0.332 | 0.295 | 0.341 | 108 | 0.542 | 0.024 | 0.23 | OK |

Latency in this table: RTX 4090 server (CPU tracker time for tracking-by-detection); the v1.0 tables use an RTX 4070
Laptop GPU, so compare ms values only within one machine.

## Verification history

| date | code | step |
| --- | --- | --- |
| 2026-12-09 | v12_02 | ported after the official code; `tools/mot/check_port.py` (official tracker class vs port, random detection streams): ids and boxes identical frame by frame |
| 2026-12-10 | v12_09 | lost-track bookkeeping fixed to the official order (removed list from before the frame); minimal run repeated |
| 2026-12-10 | v12_18 | full results in `results/` (26 run(s)), causality check OK on every run |

Deviations from the official code: none beyond the `[Unified]` rules; the official quirks are kept (docstring).

## Precise verification (to do when the budget allows)

This repository was published after a minimal check. The full protocol of the MOT series:

```bash
MODE=full bash jobs/run_min.sh deepeiou          # all 26 detector runs (v1.0 protocol), CPU only
python tools/mot/run_tracker.py --source kittimots --dets dets/<det>.npz --trackers deepeiou --score-thr 0.5
python tools/mot/check_port.py deepeiou --official <official clone> --seqs 100 --frames 300
```

Cost: CPU job (tracker only): about 6-12 h on 1 core for 26 detectors; a GPU (H100 or other) is not needed. Latency for the v1.0 tables: re-time on the RTX 4070 Laptop GPU reference machine.
After the full run, rebuild this repository with `tools/mot/build_repo_v12.py` (the README switches to
"full verification" automatically when the full results are present).

## Protocol (all MOT_* repositories)

- Online / causal only: the output of frame t must not change when later frames are removed (checked on every run).
- Detectors (tracking-by-detection): 1216 x 384 input, trained from scratch on KITTI-MOTS train (12 sequences),
  30 epochs, Adam 1e-4, effective batch 8, seed 777 (*Physical AI Object Detection* series).
- Metrics: HOTA / DetA / AssA (TrackEval pinned at 12c8791, car / pedestrian mean), MOTA, IDF1, IDSW.
- Official default parameters; frame-based values given for 30 fps are scaled to 10 fps (`[Unified]`).

## Data: KITTI-MOTS (box level, val = 9 sequences, 2,981 frames)

KITTI tracking images (21 training sequences) with instance / track annotations; boxes = tight boxes of the masks,
classes car and pedestrian, ignore regions (id 10000) neither rewarded nor penalised. The annotations are taken from
the **KITTI-STEP** panoptic maps (same sequences and split, car / person instances merged from KITTI-MOTS; frames,
track counts and pedestrian masks match the KITTI-MOTS paper, car masks differ by 39 of 26,899).

```bash
bash tools/mot/get_kitti_mots.sh            # KITTI tracking images + annotations (KITTI-STEP fallback)
python tools/mot/kittimots_to_voc.py        # VOC-layout copy with tracks + count report
UNIFIED_IMAGE_DATASET=kittimots python tools/mot/count_loader.py     # counts as the loaders read them
```

**Licence of the data and of every trained weight here: KITTI / KITTI-MOTS / KITTI-STEP are CC BY-NC-SA 3.0
(non-commercial).**

## Usage

```bash
pip install -r requirements.txt
pip install "git+https://github.com/JonathonLuiten/TrackEval.git@12c8791b303e0a0b50f753af204249e622d0281a"
python tools/mot/run_tracker.py --source kittimots --dets dets/cascade_rcnn_reid.npz --trackers deepeiou --causal
# detections (+ ReID features): Release of Statera-Workshop/MOT_Detectors_KITTIMOTS -> dets/
bash jobs/run_min.sh deepeiou           # the minimal verification of this repository
```

`jobs/*.sh` are the server scripts of the runs (comments in Korean; paths below `$MOT_ROOT`).

## Files

```
common/mot/               trackers (trackers.py v1.0, trackers_v12.py v1.2), core, evaluation, ReID
tools/mot/run_tracker.py  run / time / evaluate trackers on saved detections (+ causality check)
tools/mot/check_port.py
jobs/run_min.sh
results/                  evaluation JSON of this repository
THIRD_PARTY.md            sources and licences
```

## Global Collaboration

Hills Robotics is currently participating in multiple projects in Korea and internationally.

We are actively interested in building relationships with organizations that can complement our technology with global sales networks, distribution channels, system integration capabilities, manufacturing ecosystems, AI infrastructure, robotics technologies, research capabilities, or strategic investment.

Several technology and business collaborations are already underway. Some partners, projects, system architectures, and commercial programs cannot be publicly disclosed because they are subject to confidentiality and business agreements.

We believe that the emerging Physical AI ecosystem cannot be built by a single company.
It requires a global network connecting robotics companies, AI researchers, semiconductor and computing companies, sensor manufacturers, software developers, universities, system integrators, industrial customers, investors, and global distribution partners.

We have now begun our serious exploration of the Physical AI frontier, and we welcome connections with people and organizations who want to build this ecosystem together.

## Research, Contribution, and Donation

The repositories of the Statera Working Group are intended to contribute to the broader technical discussion around Physical AI.

Researchers, engineers, developers, companies, universities, and independent contributors interested in these subjects are welcome to connect with us.

If you would like to collaborate on Physical AI or autonomous robotics, participate in research or technology development, discuss international business cooperation, propose technology or platform integration, contribute technical knowledge, or support this GitHub knowledge initiative through sponsorship or donation, please contact us.

## Contact

**Richard Minsoo Go**
Head of AI, Hills Robotics
Statera Working Group

Personal / Research Contact:
[gominsoo888@gmail.com](mailto:gominsoo888@gmail.com)

Hills Robotics / Business Contact:
[minsoo.go@hillslogis.com](mailto:minsoo.go@hillslogis.com)

Hills Robotics:
https://hillslogis.com/

For inquiries regarding next-generation outdoor autonomous robotic platforms, Physical AI Spider Grid, Intelligence Cabinet, Edge AI, or On-Premise AI architectures that are not yet publicly presented on the company website, please contact us directly.
