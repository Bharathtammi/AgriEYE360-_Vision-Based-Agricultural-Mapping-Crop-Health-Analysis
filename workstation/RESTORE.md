# AgriEYE360 laptop handover, 28 December 2026

This directory preserves the separate Windows research workspace alongside the PR pipeline. The scripts use C:\AgriEYE as their working directory. Keep the clone at C:\AgriEYE\repo, then copy the contents of its workstation directory to C:\AgriEYE on the new computer. Do not overwrite a populated workspace. The older workflow documents describe earlier branches. Keep development on PR #3 and do not push directly to main.

Use Python 3.12 and recreate the virtual environment at C:\AgriEYE\.venv. See environment.txt for the installed package versions. The tested combination was PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128 and Ultralytics 8.4.202. Restore separately stored research data before running the scripts. Do not rerun builders on original results. Some builders replace their output directories.

## Current research status

The active classifier is v2. No experimental checkpoint was promoted. The lesion pilot used 21 training images including 49 automatic polygons and 25 validation crops with 34 manual polygons. Crop 5 accounts for 30 validation polygons. Mask mAP50 was about 0.014 percent. At confidence 0.25 the pilot predicted no lesions. Do not use it for severity estimates.

The source for the training and evaluation was disease_autolabel/experiments/lesion_pilot/accepted_03. The snapshot and run directories are lesion_pilot_snapshot03 and lesion_seg_pilot. The confidence audit covers 146 crops, of which 121 were assigned to training and 25 to blind validation. Missing outlines do not imply a healthy leaf. Preserve the split and human reviews when continuing.

No passwords, API keys, SAM 3 weights, local Python environment or wheel installers belong in this snapshot.
