# AgriEYE 360 — workflow map

How the project fits together. Open the side-by-side preview with **Ctrl+K V**: the diagrams draw themselves
once the *Markdown Preview Mermaid Support* extension is installed (VS Code suggests it when you open the workspace).
Run any step from **Terminal → Run Task…** (Ctrl+Shift+P → "Tasks: Run Task"); every task uses
`C:\AgriEYE\.venv\Scripts\python.exe`.

*Updated 15 Dec 2026 (RTX 5060 laptop).*

---

## 1. The whole flow

```mermaid
flowchart TD
    A[360° field photos<br/>P01–P13, 4 visits] --> B[import + stations<br/>agrieye.py]
    B --> C[slice into 4 views N/E/S/W<br/>agrieye.py slice · slice_native.py]
    C --> D1[Boll labels<br/>SAM 3 + hand review]
    C --> D2[Leaf crops<br/>SAM 3 + hand sorting]
    D1 --> E1[Boll dataset data_native<br/>build_native_split.py]
    E1 --> F1[Train boll detector<br/>train_visit.py run]
    F1 --> G1[Score: scores.txt<br/>score_near_bolls.py]
    G1 --> H1{Better than y11?<br/>user decides}
    H1 -- yes --> I1[Copy to boll_det/weights/best.pt]
    D2 --> E2[Leaf + disease datasets<br/>pipeline.py leafdata / traincls]
    E2 --> F2[Train leaf_seg + disease_cls<br/>pipeline.py · train_disease_field3.py]
    I1 --> J[analyze: bolls + leaves + % diseased<br/>agrieye.py analyze]
    F2 --> J
    J --> K[report + streetview<br/>agrieye.py report / streetview]
    G1 --> L[Charts<br/>plot_near_bolls.py · make_training_graphs.py]
    L --> M[GitHub repo<br/>you commit + push]
    K --> M
```

Text version, in case the diagram does not draw:

```
360 photos -> import -> stations -> slice (4 views)
   |-> boll labels -> data_native -> train_visit.py run -> scores -> (you decide) -> active detector -+
   |-> leaf crops  -> leaf/disease datasets -> train leaf_seg / disease_cls --------------------------+
                                                                                                     v
                                               agrieye.py analyze -> report -> streetview -> GitHub
```

---

## 2. What runs on THIS laptop

The field part (import → slice → autolabel → analyze) needs the raw 360 photos and `sam3.pt`, which are only on
the other device (`F:\Project and completed courses\Agri EYE 360`). `agrieye_config.json` points there.

| Can run here | Needs the other device |
|---|---|
| Boll training, scoring, charts (everything in section 3) | `agrieye.py` import / stations / slice / autolabel / analyze / report / streetview |
| Disease classifier training (`train_disease_field3.py`) | SAM 3 leaf crops (`pipeline.py presort`, `leafdata`) |
| Reading every script and result in `repo\` | New hand-labelling of photos |

---

## 3. Boll detector loop (this laptop, GPU)

```mermaid
flowchart LR
    A[data_native<br/>train 112 · valid 28 · test 16 views] --> B[train_visit.py run<br/>3x3 grid tiles, 800 px]
    B --> C[runs/NAME/weights/best.pt<br/>+ experiment.json]
    C --> D[train_visit.py score<br/>scores.txt]
    C --> E[score_near_bolls.py<br/>scores_near_bolls.txt]
    D --> F[plot_near_bolls.py<br/>make_training_graphs.py]
    E --> F
```

| Step | Task name | Command (cmd, one line) | Output |
|---|---|---|---|
| Train | *Bolls: train a model* | `C:\AgriEYE\.venv\Scripts\python.exe C:\AgriEYE\train_visit.py run --folder data_native --name NAME --epochs 80 --grid 3 --model yolo11n.pt --batch 4` | `C:\AgriEYE\agrieye_output\boll_detector\data_native\runs\NAME\` |
| Resume after a stop | *Bolls: resume training* | same line + `--resume` | same folder |
| Strict scores | *Bolls: score all models* | `C:\AgriEYE\.venv\Scripts\python.exe C:\AgriEYE\train_visit.py score --folder data_native` | `...\data_native\scores.txt` |
| Near-boll scores | *Bolls: near-boll scores* | `C:\AgriEYE\.venv\Scripts\python.exe C:\AgriEYE\score_near_bolls.py` | `...\data_native\scores_near_bolls.txt` |
| Score chart | *Charts: near-boll chart* | `C:\AgriEYE\.venv\Scripts\python.exe C:\AgriEYE\plot_near_bolls.py` | `...\data_native\near_bolls_chart.png` (numbers are typed in the script — update them first) |
| Epoch graphs | *Charts: training graphs* | `C:\AgriEYE\.venv\Scripts\python.exe C:\AgriEYE\make_training_graphs.py` | `C:\AgriEYE\agrieye_output\training_graphs\` |

Tips: keep the laptop **plugged in** (on battery the GPU runs ~4× slower) and stop sleep during long runs:
`powercfg /change standby-timeout-ac 0`.

---

## 4. Models

| Task | In use | File |
|---|---|---|
| Boll detection | YOLO11n **y11** (800 px, 3×3 grid, cut-off 0.10) | `C:\AgriEYE\agrieye_output\boll_detector\boll_det\weights\best.pt` |
| Leaf finding | YOLO11n-seg **leaf_seg** | `C:\AgriEYE\disease_autolabel\models\leaf_seg\weights\best.pt` |
| Leaf disease | YOLO11n-cls **v2** (diseased at p ≥ 0.6) | `C:\AgriEYE\disease_autolabel\models\disease_cls\weights\best.pt` |
| Leaf disease, not in use | YOLO11n-cls **field3** | `C:\AgriEYE\disease_autolabel\models\disease_cls_field3\weights\best.pt` |

Boll experiments of 14 Dec 2026 (all scored on the same cleaned test/valid; none beat y11):

| Run | Model / labels | Near bolls found fair12 / test16 / valid | Boxes right fair12 / valid |
|---|---|---|---|
| **y11 (active)** | YOLO11n, labels before cleaning, CPU | **91 / 94 / 99%** | 74 / 86% |
| y11_clean30 | YOLO11n 30 ep, cleaned labels | 81 / 87 / 92% | 65 / 85% |
| y11_clean80 | YOLO11n 80 ep, cleaned labels | 78 / 85 / 92% | 76 / 82% |
| y26m_clean80 | YOLO26m 80 ep, cleaned labels | 75 / 83 / 86% | 80 / 95% |
| y11_oldlabels80 | YOLO11n 80 ep, labels before cleaning (178 grey patches restored) | 72 / 81 / 88% | 79 / 86% |

Likely reason: the test/valid labels were partly built from y11's own suggestions. Next step: hand-label
8–12 new test views **without** model suggestions so models can be compared fairly.

---

## 5. Where things are

| Folder | What |
|---|---|
| `C:\AgriEYE\` | Working scripts for this laptop (training, scoring, charts) — edit these |
| `C:\AgriEYE\repo\pipeline\` | The full pipeline from GitHub (`agrieye.py`, `pipeline.py`, review builders, …) |
| `C:\AgriEYE\repo\data\` | Results and outputs as uploaded to GitHub |
| `C:\AgriEYE\agrieye_output\boll_detector\data_native\` | Boll dataset, runs, score files |
| `C:\AgriEYE\agrieye_output\boll_detector\data_native_oldlabels\` | Labels before the 13 Dec cleaning (rebuilt set) |
| `C:\AgriEYE\agrieye_output\training_graphs\` | Per-epoch graphs of every model |
| `C:\AgriEYE\disease_autolabel\` | Leaf / disease models and datasets |
| `C:\AgriEYE\HANDOVER.md` | Project status and working rules |

Main scripts in `C:\AgriEYE\repo\pipeline\` by stage:

| Stage | Scripts |
|---|---|
| Field pipeline | `agrieye.py`, `agrieye_config.json`, `run_pipeline.bat`, `sam3_autolabel.py`, `slice_native.py`, `slice_all_povs.py` |
| Boll labels + reviews | `sort_bolls_grid.py`, `build_label_review.py`, `build_lowconf_review.py`, `build_overlap_review.py`, `build_open_review.py`, `build_missed_review.py`, `label_problems.py` |
| Boll datasets | `build_native_split.py`, `build_photo_split.py`, `build_visit_split.py`, `build_oldlabels_set.py` |
| Boll training + scoring | `train_visit.py`, `train_native_all.py`, `score_near_bolls.py`, `rescore_all_models.py`, `boll_error_analysis.py` |
| Leaves + disease | `pipeline.py`, `train_disease_field3.py`, `train_disease_v3.py`, `build_disease_dataset.py`, `review_leaf_sorting.py` |
| Charts + reports | `make_training_graphs.py`, `plot_near_bolls.py`, `make_boll_figures.py`, `make_readme_pdf.py` |
| GitHub | `sync_to_github.py` (made for the other device's folder layout) |

---

## 6. Sending work to GitHub (you do this)

Copy new results into `C:\AgriEYE\repo\`, then in cmd, one line at a time:

```
cd /d C:\AgriEYE\repo
git pull
git add pipeline data
git commit -m "what changed"
git push origin main
```

Never upload `sam3.pt`, unfinished runs (no `experiment.json`), or any API key. The Roboflow key lives only in the
`ROBOFLOW_API_KEY` environment variable.
