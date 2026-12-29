# AgriEYE 360 — read first

Before doing anything in this folder, read:
- `C:\AgriEYE\HANDOVER.md` — project status, models in use, and the user's working rules (follow them exactly).
- `C:\AgriEYE\WORKFLOW.md` — how the pipeline fits together, commands, results of every boll experiment.

Key rules (full list in HANDOVER.md):
- Never train without explaining the change and getting a fresh "train" for that run.
- Never switch the active boll detector or disease model without the user's yes. Active boll detector: y11.
- Give full paths (C:\AgriEYE\...). Python: C:\AgriEYE\.venv\Scripts\python.exe. The user runs cmd, one line at a time.
- Claude does not commit or push. No sam3.pt, unfinished runs or API keys on GitHub.
- Check for running python processes before training; stop only processes Claude started.

Last session (14–15 Dec 2026, RTX 5060 laptop) — in short:
- Retrained bolls on GPU: y11_clean30, y11_clean80, y26m_clean80, y11_oldlabels80. None beat y11
  (near bolls found 91/94/99% fair12/test16/valid). Likely cause: test/valid labels were partly built from
  y11's suggestions. Suggested next: hand-label 8–12 new test views without model suggestions.
- Old (pre-13 Dec) labels: C:\AgriEYE\repo\data\agrieye_output\boll_detector\data_native\labels_before_cleaning_20261213;
  rebuilt training set with restored grey patches: C:\AgriEYE\agrieye_output\boll_detector\data_native_oldlabels.
- train_visit.py now uses the GPU when available (CPU backup: train_visit.py.bak_cpu).
- Results copied into C:\AgriEYE\repo for the user to commit and push.
- Full transcript of that chat: C:\Users\Bharath\.claude\projects\e--Agri-EYE-360-Data-set\a18a34a4-9b9a-44ef-8393-f1f729584e8b.jsonl
