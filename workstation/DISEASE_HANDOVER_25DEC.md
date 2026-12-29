# AgriEYE 360 - leaf disease model handover (25 Dec 2026)

For an assistant continuing this work. Also read C:\AgriEYE\HANDOVER.md and C:\AgriEYE\WORKFLOW.md (project rules, boll detector work).

## Rules the user works by
- Never train without explaining the change first and getting a fresh "train" from the user for that run.
- Never switch the active model without the user's yes. Active disease model: **v2**. Active boll detector: **y11**.
- Give full paths (C:\AgriEYE\...). Python: C:\AgriEYE\.venv\Scripts\python.exe. The user runs cmd, one line at a time.
- No API keys in files or chat; no sam3.pt or unfinished models on GitHub. The assistant does not commit or push.
- Check for running python processes before training.

## Hardware
RTX 5060 Laptop 8 GB, Ultralytics 8.4.202, torch cu128, train with device=0.

## Pipeline
Plant views -> SAM 3 leaf outlines -> masked leaf crops -> YOLO11 classifier (healthy / diseased / not_leaf / other ...).
Split by plant-visit: C:\AgriEYE\disease_autolabel\dataset_cls_field3\split_groups.json (19 train, 4 val, 7 test groups).

## Models (all YOLO11 classification)
| model | weights | notes |
|---|---|---|
| v2 (ACTIVE) | C:\AgriEYE\disease_autolabel\models\disease_cls\weights\best.pt | 2 classes; "86% diseased calls right" on its old test, but only 39% after labels were corrected |
| field3 / field4 | ...\models\disease_cls_field3, disease_cls_field4 | field4 = 4 classes, YOLO11s-cls 320 px |
| v2ext | ...\models\disease_cls_v2ext\weights\best.pt | v2 continued, 4 classes (diseased/healthy/not_leaf/other), 224 px. Best balance so far |
| v2ext2 | ...\models\disease_cls_v2ext2\weights\best.pt | 5 classes (+colour_cast), re-check labels, 224 px. Not better than v2ext |
Training scripts: C:\AgriEYE\train_disease_v2ext.py, train_disease_v2ext2.py (args: build | train | compare). Results: compare.txt in each model folder.

## Latest results (diseased calls right / diseased found)
Test A (788 crops, labels re-checked and corrected, 112 diseased): v2 39%/88%, v2ext 57%/65%, v2ext2 58%/56%.
Test B (155 field leaves, 29 diseased): v2 30%/100%, v2ext 58%/90%, v2ext2 62%/79%.
Test C (72 field leaves, 0 diseased): wrong diseased calls v2 14, v2ext 3, v2ext2 1.
Main remaining problem: faint disease (a few tiny specks) is missed; v2 over-calls non-leaves/yellow/purple leaves as diseased.

## Label decisions
- Yellow with no spots and dry/dead -> "other" (never counted as disease). Reddish/shaded leaves -> healthy unless spotted.
- Purple/brown colour cast -> colour_cast (v2ext2 only); glare/washed-out crops -> removed.
- Field labels have severity: diseased_mild / moderate / critical.
- Page 1 of the field labels was labelled 4 times; pass 4 is final (rule "in between": not every speck is disease).
  The user has NOT yet written the rule in words (diseased vs healthy, mild/moderate/critical, not a leaf). Ask for it before more labelling.

## Labelling pages and answers
- Field labels page (4,231 leaves, 300 per page): C:\AgriEYE\disease_autolabel\field_labels\index.html
  Pages 1-3 random = unbiased test sample; pages 4+ ordered by v2ext diseased score.
  Answers: C:\AgriEYE\disease_autolabel\field_labels\answers\answers_page1_pass4.csv (final page 1). Pages 2-3 not labelled yet.
- Re-check of 4,760 crops: C:\AgriEYE\disease_autolabel\recheck\recheck_answers.csv
- Missed-diseased check: C:\AgriEYE\disease_autolabel\missed_diseased\missed_answers.csv (applied to v2ext2_tests\A_old835)
- Test A corrections: C:\AgriEYE\disease_autolabel\v2ext_tests\A_results\testA_corrections.csv
- Old diseased review: C:\AgriEYE\disease_autolabel\review_old_diseased\answers.csv

## Next steps (agreed so far)
1. User writes the labelling rule; add it to the top of the field labels page.
2. User labels pages 2-3 (test sample), then page 4+ (likely diseased first).
3. Build a new training set from all labels; propose one run (e.g. 320 px for faint specks, colour cast merged into healthy unless spotted) - only after the user says "train".
Later: public cotton disease dataset for disease type (report licence/classes first); boll test (hand-label 8-12 new test views without model suggestions).

## nvidia-smi (25 Dec 2026)
```
Fri Dec 25 15:47:42 2026       
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 621.47                 KMD Version: 621.47        CUDA UMD Version: 13.5     |
+-----------------------------------------+------------------------+----------------------+
| GPU  Name                  Driver-Model | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA GeForce RTX 5060 ...  WDDM  |   00000000:01:00.0 Off |                  N/A |
| N/A   47C    P8              3W /   98W |     318MiB /   8151MiB |      0%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+
```

## All .pt files under C:\AgriEYE (excluding .venv)
```
C:\AgriEYE\agrieye_output\boll_detector\boll_det\weights\best.pt
C:\AgriEYE\agrieye_output\boll_detector\data_native\runs\y11\weights\best.pt
C:\AgriEYE\agrieye_output\boll_detector\data_native\runs\y11_clean30\weights\best.pt
C:\AgriEYE\agrieye_output\boll_detector\data_native\runs\y11_clean30\weights\last.pt
C:\AgriEYE\agrieye_output\boll_detector\data_native\runs\y11_clean80\weights\best.pt
C:\AgriEYE\agrieye_output\boll_detector\data_native\runs\y11_clean80\weights\last.pt
C:\AgriEYE\agrieye_output\boll_detector\data_native\runs\y11_oldlabels80\weights\best.pt
C:\AgriEYE\agrieye_output\boll_detector\data_native\runs\y11_oldlabels80\weights\last.pt
C:\AgriEYE\agrieye_output\boll_detector\data_native\runs\y26m_clean80\weights\best.pt
C:\AgriEYE\agrieye_output\boll_detector\data_native\runs\y26m_clean80\weights\last.pt
C:\AgriEYE\agrieye_output\boll_detector\data_native_oldlabels\runs\y11_oldlabels80\weights\best.pt
C:\AgriEYE\agrieye_output\boll_detector\data_native_oldlabels\runs\y11_oldlabels80\weights\last.pt
C:\AgriEYE\disease_autolabel\models\disease_cls\weights\best.pt
C:\AgriEYE\disease_autolabel\models\disease_cls_field3\weights\best.pt
C:\AgriEYE\disease_autolabel\models\disease_cls_field4\weights\best.pt
C:\AgriEYE\disease_autolabel\models\disease_cls_field4\weights\last.pt
C:\AgriEYE\disease_autolabel\models\disease_cls_v2ext\weights\best.pt
C:\AgriEYE\disease_autolabel\models\disease_cls_v2ext\weights\last.pt
C:\AgriEYE\disease_autolabel\models\disease_cls_v2ext2\weights\best.pt
C:\AgriEYE\disease_autolabel\models\disease_cls_v2ext2\weights\last.pt
C:\AgriEYE\disease_autolabel\models\leaf_seg\weights\best.pt
C:\AgriEYE\repo\data\agrieye_output\boll_detector\boll_det\weights\best.pt
C:\AgriEYE\repo\data\agrieye_output\boll_detector\boll_det\weights\last.pt
C:\AgriEYE\repo\data\agrieye_output\boll_detector\boll_det_previous_20261115_0044\weights\best.pt
C:\AgriEYE\repo\data\agrieye_output\boll_detector\boll_det_previous_20261119_1516\weights\best.pt
C:\AgriEYE\repo\data\agrieye_output\boll_detector\boll_det_previous_20261212_1238\weights\best.pt
C:\AgriEYE\repo\data\agrieye_output\boll_detector\boll_det_rejected_20261111_1545\weights\best.pt
C:\AgriEYE\repo\data\agrieye_output\boll_detector\boll_det_rejected_20261111_1545\weights\last.pt
C:\AgriEYE\repo\data\agrieye_output\boll_detector\boll_det_rejected_20261111_1646\weights\best.pt
C:\AgriEYE\repo\data\agrieye_output\boll_detector\boll_det_rejected_20261111_1646\weights\last.pt
C:\AgriEYE\repo\data\agrieye_output\boll_detector\data_clean\runs\clean_w\weights\best.pt
C:\AgriEYE\repo\data\agrieye_output\boll_detector\data_native\runs\tile80_active\weights\best.pt
C:\AgriEYE\repo\data\agrieye_output\boll_detector\data_native\runs\y11\weights\best.pt
C:\AgriEYE\repo\data\agrieye_output\boll_detector\data_native\runs\y11_clean30\weights\best.pt
C:\AgriEYE\repo\data\agrieye_output\boll_detector\data_native\runs\y11_clean80\weights\best.pt
C:\AgriEYE\repo\data\agrieye_output\boll_detector\data_native\runs\y11_lightA\weights\best.pt
C:\AgriEYE\repo\data\agrieye_output\boll_detector\data_native\runs\y11_more_open\weights\best.pt
C:\AgriEYE\repo\data\agrieye_output\boll_detector\data_native\runs\y11_oldlabels80\weights\best.pt
C:\AgriEYE\repo\data\agrieye_output\boll_detector\data_native\runs\y26\weights\best.pt
C:\AgriEYE\repo\data\agrieye_output\boll_detector\data_native\runs\y26m_clean80\weights\best.pt
C:\AgriEYE\repo\data\agrieye_output\boll_detector\data_native\runs\y26p2\weights\best.pt
C:\AgriEYE\repo\data\agrieye_output\boll_detector\data_photo_split\runs\tile80\weights\best.pt
C:\AgriEYE\repo\data\agrieye_output\boll_detector\visit_20260804\runs\base\weights\best.pt
C:\AgriEYE\repo\data\agrieye_output\boll_detector\visit_20260804\runs\ep80\weights\best.pt
C:\AgriEYE\repo\data\agrieye_output\boll_detector\visit_20260804\runs\single\weights\best.pt
C:\AgriEYE\repo\data\agrieye_output\boll_detector\visit_20260804\runs\small24\weights\best.pt
C:\AgriEYE\repo\data\agrieye_output\boll_detector\visit_20260804\runs\tile\weights\best.pt
C:\AgriEYE\repo\models\disease_cls_v2_best.pt
C:\AgriEYE\repo\models\leaf_seg_best.pt
C:\AgriEYE\yolo11n.pt
C:\AgriEYE\yolo11s-cls.pt
C:\AgriEYE\yolo26m.pt
C:\AgriEYE\yolo26n.pt
C:\AgriEYE\__pycache__\yolo11n-cls.pt
C:\AgriEYE\__pycache__\yolo11n-seg.pt
```

## Files/folders with "disease" in the name
```
C:\AgriEYE\agrieye_output\training_graphs\3_leaves_disease_v2.png
C:\AgriEYE\agrieye_output\training_graphs\4_leaves_disease_field3.png
C:\AgriEYE\build_missed_diseased_page.py
C:\AgriEYE\build_old_diseased_review.py
C:\AgriEYE\disease_autolabel
C:\AgriEYE\disease_autolabel\dataset_cls_field3\train\diseased
C:\AgriEYE\disease_autolabel\dataset_cls_field3\val\diseased
C:\AgriEYE\disease_autolabel\dataset_cls_field4\train\diseased
C:\AgriEYE\disease_autolabel\dataset_cls_field4\val\diseased
C:\AgriEYE\disease_autolabel\dataset_cls_v2ext\train\diseased
C:\AgriEYE\disease_autolabel\dataset_cls_v2ext\val\diseased
C:\AgriEYE\disease_autolabel\dataset_cls_v2ext2\train\diseased
C:\AgriEYE\disease_autolabel\dataset_cls_v2ext2\val\diseased
C:\AgriEYE\disease_autolabel\field3_test\diseased
C:\AgriEYE\disease_autolabel\missed_diseased
C:\AgriEYE\disease_autolabel\models\disease_cls
C:\AgriEYE\disease_autolabel\models\disease_cls_field3
C:\AgriEYE\disease_autolabel\models\disease_cls_field4
C:\AgriEYE\disease_autolabel\models\disease_cls_v2ext
C:\AgriEYE\disease_autolabel\models\disease_cls_v2ext2
C:\AgriEYE\disease_autolabel\review_old_diseased
C:\AgriEYE\disease_autolabel\v2ext2_tests\A_old835\diseased
C:\AgriEYE\disease_autolabel\v2ext2_tests\B_field165\diseased
C:\AgriEYE\disease_autolabel\v2ext_tests\A_old835\diseased
C:\AgriEYE\disease_autolabel\v2ext_tests\B_field165\diseased
C:\AgriEYE\repo\data\agrieye_output\results\plots\diseased_leaves.png
C:\AgriEYE\repo\data\agrieye_output\results\plots\pct_diseased.png
C:\AgriEYE\repo\data\agrieye_output\sam3_yolo_disease
C:\AgriEYE\repo\data\agrieye_output\sam3_yolo_disease_log.txt
C:\AgriEYE\repo\data\agrieye_output\training_graphs\3_leaves_disease_v2.png
C:\AgriEYE\repo\data\agrieye_output\training_graphs\4_leaves_disease_field3.png
C:\AgriEYE\repo\data\sample_results\09_disease_classifier_dashboard.png
C:\AgriEYE\repo\data\sample_results\10_disease_classifier_results_grid.png
C:\AgriEYE\repo\data\sample_results\11_disease_classifier_metrics.csv
C:\AgriEYE\repo\data\sample_results\12_sample_diseased_leaves.jpg
C:\AgriEYE\repo\data\sample_results\sam3_disease_test
C:\AgriEYE\repo\data\sample_results\sam3_disease_test_log.txt
C:\AgriEYE\repo\data\sample_results\training_graphs\L2_disease_classifier_training.png
C:\AgriEYE\repo\models\disease_cls_v2_best.pt
C:\AgriEYE\repo\pipeline\build_disease_dataset.py
C:\AgriEYE\repo\pipeline\find_clean_diseased.py
C:\AgriEYE\repo\pipeline\sam3_disease_test.py
C:\AgriEYE\repo\pipeline\train_disease_field3.py
C:\AgriEYE\repo\pipeline\train_disease_v3.py
C:\AgriEYE\repo\results\disease_metrics
C:\AgriEYE\repo\results\plots\diseased_leaves.png
C:\AgriEYE\repo\results\plots\pct_diseased.png
C:\AgriEYE\train_disease_field3.py
C:\AgriEYE\train_disease_field4.py
C:\AgriEYE\train_disease_v2ext.py
C:\AgriEYE\train_disease_v2ext2.py
C:\AgriEYE\__pycache__\build_old_diseased_review.cpython-312.pyc
C:\AgriEYE\__pycache__\train_disease_field3.cpython-311.pyc
```
