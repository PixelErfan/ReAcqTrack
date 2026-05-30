# ReAcqTrack

**ReAcqTrack** is a classical, occlusion-aware object tracker designed for difficult object tracking scenarios where simple trackers often fail: line occlusion, full occlusion, similar-looking distractors, scale change, blur, lighting shifts, camera shake, and re-acquisition after the target disappears from clear view.

Unlike beginner tracking demos that stop at CSRT, KCF, mean-shift, or a clean webcam example, ReAcqTrack combines multiple classical computer vision signals with an explicit recovery state machine and a reproducible synthetic benchmark.

<p align="center">
  <img src="data/challenge/preview_contact_sheet.jpg" alt="ReAcqTrack synthetic benchmark preview" width="850">
</p>

> The project is fully self-contained and does **not** require downloaded deep learning model weights.

---

## Highlights

- Classical tracking-by-detection pipeline with no pretrained model dependency
- Robust handling of partial occlusion, full occlusion, and re-entry
- Distractor rejection using color, texture, shape, motion, and memory consistency
- Explicit line-occlusion masking for rail/rack-like foreground structures
- Reliability-weighted appearance memory bank for long-term re-identification
- Temporary distractor blacklist to prevent repeated identity hijacking
- Synthetic benchmark with frame-level annotations, visibility scores, and metrics
- Evaluation scripts that render annotated videos and export per-sequence tracks
- Unit tests for dataset generation and tracker smoke testing

---

## Why This Project Exists

Many simple object tracking demos work only when the target remains visible, isolated, and visually distinct. Real tracking is harder. Targets may pass behind foreground structures, disappear completely, re-enter at a different scale, or be confused with similar objects.

ReAcqTrack focuses on those failure-prone cases. It is designed as a portfolio-quality computer vision project that demonstrates:

- multi-cue candidate generation
- classical motion prediction
- appearance-based re-identification
- occlusion-aware update control
- reproducible benchmarking
- measurable improvement over a previous tracker version

---

## Core Methodology

At every frame, ReAcqTrack generates multiple candidate bounding boxes, scores them using a weighted confidence function, and updates the tracker only when the observation is reliable enough.

### Candidate Sources

ReAcqTrack fuses candidates from several complementary classical CV methods:

| Component | Purpose |
|---|---|
| Kalman prediction | Estimates where the object should be when observations are unreliable |
| Lucas-Kanade sparse optical flow | Tracks Shi-Tomasi corners inside the last reliable box and estimates motion |
| HSV histogram backprojection | Finds regions with a similar color distribution to the target |
| CamShift-style region generation | Converts color likelihood maps into candidate regions |
| Multi-scale template matching | Searches for target texture across shrink and growth scales |
| MOG2 foreground components | Adds motion-based proposals from background subtraction |
| ORB descriptor matching | Checks target-specific texture to reject similar-color distractors |
| Line-occlusion masking | Detects dark rail-like structures and prevents corrupted updates |
| Local color-extent recovery | Expands strong re-acquisitions back toward the full target extent |
| Memory-bank re-identification | Compares candidates against reliable historical target appearances |
| Distractor blacklist | Temporarily suppresses regions that were rejected as inconsistent |

---

## Tracker State Machine

The tracker is controlled by an explicit state machine. Each state changes the search radius, update permissions, motion gate strength, scale-change limits, and re-identification threshold.

```mermaid
stateDiagram-v2
    [*] --> TRACKING
    TRACKING --> PARTIAL_OCCLUSION
    TRACKING --> FULL_OCCLUSION
    PARTIAL_OCCLUSION --> TRACKING
    PARTIAL_OCCLUSION --> FULL_OCCLUSION
    FULL_OCCLUSION --> SHORT_TERM_LOST
    SHORT_TERM_LOST --> GLOBAL_REID
    GLOBAL_REID --> RECOVERED
    RECOVERED --> TRACKING
    GLOBAL_REID --> SHORT_TERM_LOST
```

### States

| State | Description |
|---|---|
| `TRACKING` | Normal tracking with reliable observations |
| `PARTIAL_OCCLUSION` | Target is partly visible; updates become stricter |
| `FULL_OCCLUSION` | Target is hidden; prediction dominates observation |
| `SHORT_TERM_LOST` | Tracker waits for strong motion-consistent evidence |
| `GLOBAL_REID` | Wider re-identification search using the memory bank |
| `RECOVERED` | Temporary confirmation state before returning to normal tracking |

---

## Candidate Scoring

Each candidate is scored using a reliability-weighted confidence function. The score combines:

- color histogram similarity
- normalized template correlation
- ORB descriptor consistency against stored target memories
- edge and shape signature similarity
- scale consistency with reliable historical boxes
- distance from the Kalman prediction
- bounding-box shape consistency
- agreement with optical flow
- line-occlusion fraction
- raw proposal quality

Only sufficiently confident candidates are allowed to correct the Kalman filter. Appearance updates are stricter than tracking updates, which helps prevent the memory bank from being polluted during occlusion or distractor confusion.

---

## Synthetic Benchmark

The repository includes a compact deterministic benchmark designed to break naive trackers.

### Challenges Included

- full occlusion and re-entry behind a foreground rack
- similar-color distractors with different internal markings
- camera shake
- lighting changes
- motion blur
- scale change
- camouflage-like backgrounds
- glare
- frame-level ground truth
- visibility-aware evaluation metrics

The dataset can be regenerated at any time from the included scripts.

---

## Verified Results

Verified run on the included benchmark dataset:

| Metric | Value |
|---|---:|
| Mean IoU | 0.606 |
| Success rate, IoU >= 0.50 | 0.719 |
| Visible success rate, IoU >= 0.50 | 0.797 |
| Mean center error | 6.75 px |

### Comparison With Previous Tracker

| Metric | Previous | Current | Delta |
|---|---:|---:|---:|
| Mean IoU | 0.566 | 0.606 | +0.040 |
| Success rate, IoU >= 0.50 | 0.696 | 0.719 | +0.023 |
| Visible success rate, IoU >= 0.50 | 0.770 | 0.797 | +0.027 |
| Mean center error | 7.11 px | 6.75 px | -0.36 px |

### Per-Sequence Visible Success

| Sequence | Challenge | Visible Success |
|---|---|---:|
| `occlusion_reentry` | Full occlusion, camera shake, similar distractor | 1.000 |
| `fast_scale_blur` | Fast motion, blur, scale change, partial occlusion | 0.714 |
| `camouflage_distractors` | Camouflage, glare, many distractors | 0.678 |

---

## Repository Layout

```text
reacq-classical-tracker/
  src/reacqtrack/
    dataset.py        # deterministic synthetic benchmark generator
    tracker.py        # ReAcqTracker implementation
    evaluate.py       # metrics and visualization rendering
    utils.py          # bbox, drawing, and image helpers
  scripts/
    generate_dataset.py
    evaluate.py
    run_tracker.py
  tests/
    test_dataset.py
    test_tracker_smoke.py
  data/
    README.md
```

---

## Installation

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

For local development without installing the package:

```bash
export PYTHONPATH="$PWD/src"
```

---

## Quick Start

Evaluate the included benchmark:

```bash
python scripts/evaluate.py \
  --dataset data/challenge/annotations.json \
  --output outputs/reacq_eval \
  --render
```

This produces:

```text
outputs/reacq_eval/metrics.json
outputs/reacq_eval/tracks/
outputs/reacq_eval/videos/
```

---

## Generate the Dataset

The repository can regenerate the deterministic challenge dataset:

```bash
python scripts/generate_dataset.py --output data/challenge
```

This creates:

```text
data/challenge/videos/*.mp4
data/challenge/annotations.json
data/challenge/annotations/*.csv
data/challenge/preview_contact_sheet.jpg
```

A generated copy of the dataset may also be included so evaluation can run immediately after installing dependencies.

---

## Run on Your Own Video

Use the manual tracking script with an initial bounding box:

```bash
python scripts/run_tracker.py \
  --video path/to/video.mp4 \
  --bbox 80,60,45,30 \
  --output outputs/manual_track.mp4
```

The initial bounding box format is:

```text
x,y,w,h
```

Example:

```text
80,60,45,30
```

---

## Run Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests
```

The tests generate a temporary mini-dataset, verify that videos and annotations are readable, and run a tracker smoke test.

---

## Design Notes

### Why use classical methods?

ReAcqTrack intentionally avoids pretrained deep learning weights. The goal is to demonstrate how far a carefully engineered classical tracker can go by combining prediction, optical flow, color models, templates, keypoint descriptors, foreground segmentation, occlusion logic, and re-identification memory.

### Why use a memory bank?

A single initial template becomes unreliable when the object changes scale, lighting, pose, or visible extent. ReAcqTrack stores reliable historical appearances and compares re-detection candidates against the full memory bank, making re-acquisition more robust.

### Why restrict appearance updates?

Updating appearance during occlusion can corrupt the tracker with background, rails, or distractors. ReAcqTrack separates tracking confidence from appearance-update confidence and only stores clean memories.

### Why blacklist distractors?

Similar-color distractors can repeatedly attract color and template-based proposals. The temporary blacklist suppresses rejected regions whose appearance or motion is inconsistent with the target.

---

## Limitations

ReAcqTrack is a classical tracker and has expected limitations:

- It is not a replacement for modern deep trackers on large-scale real-world benchmarks.
- Severe long-term disappearance can still cause failure if no reliable appearance evidence returns.
- Highly deformable objects may be difficult for template and shape consistency checks.
- The synthetic benchmark is useful for controlled testing but does not cover all real-world tracking conditions.

---

## Suggested Resume Bullet

> Built ReAcqTrack, a classical occlusion-aware object tracker combining Kalman filtering, Lucas-Kanade optical flow, HSV histogram backprojection, multi-scale template matching, ORB descriptor identity checks, line-occlusion masking, a reliability-weighted appearance memory bank, distractor blacklisting, and a state-machine recovery system; also created a reproducible synthetic benchmark with occlusion, distractors, blur, lighting shifts, camera shake, and visibility-aware metrics.

---

## Suggested GitHub Metadata

**Repository description:**

```text
Classical occlusion-aware object tracker with re-acquisition, distractor rejection, and a synthetic benchmark.
```

**Topics:**

```text
object-tracking computer-vision opencv kalman-filter optical-flow template-matching orb tracking-by-detection synthetic-dataset python
```

---

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.
