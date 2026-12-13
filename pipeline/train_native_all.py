"""
Train the 3 boll detectors on the full-size dataset (data_native, split A), one after another, then score them.
Approved by the user on 2026-11-19 ("Train all 3, no sync").

  python train_native_all.py          # start, or continue after an interruption (finished runs are skipped,
                                      # an interrupted run resumes from its last saved epoch)

Runs (agrieye_output/boll_detector/data_native/runs/<name>), all: 3x3 tiles of 40 % of the view, 800 px, 80 epochs,
same augmentation as tile80:
  y26     YOLO26n                       (the model type of the Roboflow draft)
  y11     YOLO11n                       (same type as the active tile80)
  y26p2   YOLO26n-P2 (extra small-object head), started from YOLO26n weights
Baseline: tile80_active = the ACTIVE model (old 1440 px views), run on the same test pictures shrunk to 1440.
The active model (boll_det) is NOT replaced - that is decided afterwards, with the user.
Log: data_native/train_all_log.txt ; scores: data_native/scores.txt
"""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
V = ROOT / "agrieye_output" / "boll_detector" / "data_native"
RUNS = V / "runs"
LOG = V / "train_all_log.txt"
PY = sys.executable
RUNS_TODO = [
    ("y26", ["--model", "yolo26n.pt"]),
    ("y11", ["--model", "yolo11n.pt"]),
    ("y26p2", ["--model", "yolo26n-p2.yaml", "--weights", "yolo26n.pt"]),
]
COMMON = ["--folder", "data_native", "--epochs", "80", "--grid", "3"]


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def baseline():
    b = RUNS / "tile80_active"
    if not (b / "experiment.json").exists():
        (b / "weights").mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / "agrieye_output" / "boll_detector" / "boll_det" / "weights" / "best.pt", b / "weights" / "best.pt")
        (b / "experiment.json").write_text(json.dumps({"epochs": 80, "imgsz": 800, "model": "yolo11n.pt", "single": False,
                                                       "tile": True, "note": "ACTIVE model, trained on old 1440 px views"}))


def main():
    RUNS.mkdir(parents=True, exist_ok=True)
    baseline()
    for name, extra in RUNS_TODO:
        out = RUNS / name
        if (out / "experiment.json").exists():
            log(f"{name}: already finished - skipped")
            continue
        resume = (out / "weights" / "last.pt").exists()
        cmd = [PY, str(ROOT / "train_visit.py"), "run", "--name", name] + COMMON + extra + (["--resume"] if resume else [])
        log(f"{name}: {'RESUMING' if resume else 'starting'}: {' '.join(cmd[2:])}")
        t = time.time()
        with open(V / f"train_log_{name}.txt", "a", encoding="utf-8") as fh:
            r = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
        if r.returncode != 0 or not (out / "experiment.json").exists():
            log(f"{name}: FAILED (exit {r.returncode}) - see train_log_{name}.txt; stopping")
            sys.exit(1)
        log(f"{name}: finished in {(time.time() - t) / 3600:.1f} h")
    log("all 3 trained - scoring on test + valid")
    with open(V / "train_log_score.txt", "a", encoding="utf-8") as fh:
        subprocess.run([PY, str(ROOT / "train_visit.py"), "score", "--folder", "data_native"], cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
    log(f"done - scores: {V / 'scores.txt'}")


if __name__ == "__main__":
    main()
