# AgriEYE360 — Agricultural Mapping & Crop Health Analysis

A computer vision research project that turns 360° field imagery into perspective images, object-level measurements and mapping-oriented outputs. The current cotton-field workflow (November 2026) supersedes the earlier YOLOv8 corn-field experiments while preserving their scripts.

![AgriEYE360 platform](Agri-EYE_insta360_4k_mounted.jpg)

## Current pipeline

```mermaid
flowchart LR
    A[360° panoramas + metadata] --> B[Group by plant and visit]
    B --> C[4 north-aligned perspective views]
    C --> D[SAM 3 / leaf finder]
    D --> E[Boll and leaf classification]
    E --> F[Per-plant reports and field tour]
```

The two-stage pipeline uses segmentation to find leaves and bolls and trained classifiers to characterize them. The research guide in [pipeline/README.md](pipeline/README.md) documents datasets, model comparisons, experiments and caveats.

| Reported result | Evaluation context |
|---|---|
| Boll classification: **97.7% accuracy** | 355 test crops (open, closed, not a boll); open-class recall 91.7% |
| Leaf disease classification: **89.2% accuracy**, AUC 0.944 | 835 field-test leaves from unseen source photos |
| Leaf segmentation: **mAP50 0.67** | Model evaluation reported in the guide |
| Single-stage boll detector: **43.6% mAP@50** | 18 test field views; detection metric is not comparable to crop-classification accuracy |

These are previously documented research results, not fresh independent replications. The leaf classifier performed poorly on external close-up images (22% accuracy); segmentation recall was not established by the manual outline check. The analysis is a field-specific research prototype, not a general crop-disease diagnostic.

## Run a lightweight reproducible demo

From the repository root, with Python 3.10+:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows: .venv\Scripts\activate
python -m pip install -r requirements-demo.txt
python pipeline/projection_demo.py
python -m unittest discover -s pipeline -p test_projection.py
```

Outputs are a synthetic panorama and four perspective images in `agrieye_output/projection_demo/`. This demo runs the actual projection function without the raw research dataset, model weights, Roboflow credentials or GPU. It is a projection smoke test, not a model-performance evaluation.

## Run the full research pipeline

1. Install `requirements.txt` in a suitable Python environment. The full workflow requires compatible Ultralytics/SAM 3 support and authorized access to model weights and input data.
2. Copy `pipeline/agrieye_config.example.json` to a local config (e.g. `pipeline/my_config.json`).
3. Set `input_dirs`, `output_dir`, and `sam3_model` for your machine. Relative paths in this example are relative to the repository root. The existing `agrieye_config.json` is the original workstation configuration.
4. From the root, run the stages you have data and models for:

```bash
python pipeline/agrieye.py --config pipeline/my_config.json import
python pipeline/agrieye.py --config pipeline/my_config.json stations
python pipeline/agrieye.py --config pipeline/my_config.json slice
python pipeline/agrieye.py --config pipeline/my_config.json autolabel --device cpu
python pipeline/agrieye.py --config pipeline/my_config.json analyze --device cpu --use-sam3-labels
python pipeline/agrieye.py --config pipeline/my_config.json report
python pipeline/agrieye.py --config pipeline/my_config.json streetview
```

The analysis pipeline expects additional model and annotation artifacts; see the [full guide](pipeline/README.md) for how to prepare them. Raw 360 photos, Roboflow training datasets and SAM 3 weights are not included. Do not commit API keys or unapproved field data. Do not interpret a SAM 3-only run as the reported classifier results.

## Repository map

- [pipeline/](pipeline/) — current cotton workflow, experiment scripts, viewer and guide
- [models/](models/) — available trained leaf models
- [results/](results/) — published field outputs and model-evaluation artifacts
- [data/](data/) — published workflow outputs and tours
- [dataset/](dataset/) and root projection scripts — earlier YOLOv8 research / experiments
- [Project PDF guide](pipeline/AgriEYE360_project_guide.pdf)

The repository contains substantial data and model artifacts. For source-only review, use GitHub's file browser rather than downloading the full archive. See the [license](LICENSE).

## Sprint 1: raw 360° vs. 4-POV vs. 12-POV experiment

The independent `pipeline/multi_pov.py` evaluation pipeline accepts a folder of
2:1 equirectangular images and a **local object-detection** YOLO checkpoint. It
runs the same detector settings in each mode, maps box centers back to
camera-relative yaw/pitch (positive pitch = up), and performs class-aware angular
duplicate fusion across views. This does not replace the cotton SAM 3 workflow.

```bash
python pipeline/multi_pov.py --input /path/to/panoramas --output /path/to/results \
    --weights /path/to/best.pt --device cpu --imgsz 640 --size 640 \
    --schemes raw 4pov 12pov --merge-deg 3 --match-deg 5
```

Use an output directory outside the source folder. Outputs: `benchmark.csv`
(per-mode counts and timing), `view_metrics.csv` (per-angle results), and
`detections.json` (per-image observations, fused detections and source-view box
provenance). The raw image is passed directly to YOLO; perspective inputs are
square. Field of view defaults to 90°, using yaw 0/90/180/-90 and pitch 0 or
-30/0/+30. Neither POV layout covers the complete sphere.

Optional ground truth: provide `--truth angular_truth.json`, a JSON object
mapping input-relative panorama filenames to lists of angular object centers,
e.g. `{"photo.jpg":[{"cls":"plant","yaw":15,"pitch":18}]}`. Use exactly the model
class names, annotate all relevant targets for each supplied image, and keep
the test panoramas separate from training data. The report includes one-to-one
angular-center precision, recall, and F1; absent annotations yield blank
metrics, not zeros. Per-view recall uses reference centers visible in that POV.
This is **not** IoU-based object-detection mAP. Absolute plant positions require
camera pose, calibration and range/depth; the output represents directions only.
Angular proximity can merge distinct nearby plants or miss poorly aligned
duplicates, so validate the threshold on labelled field data.

Reproduce the offline integration check (no YOLO or credentials):

```bash
python -m pip install -r requirements-demo.txt
python pipeline/multi_pov_demo.py
python -m unittest discover -s pipeline -p 'test_projection.py'
python -m unittest discover -s pipeline -p 'test_multi_pov.py'
```

The synthetic test uses a deterministic color-blob detector on two generated
targets. Observed boxes: raw 2, four views 2, twelve views 6; each mode retained
two detections after fusion. This confirms projection and grouping logic only,
not trained-model or real-field performance.
