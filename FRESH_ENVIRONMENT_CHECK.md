# Fresh-Environment Reproduction Check

The repository was recreated in a separate Python 3.13 virtual environment:

```text
py -3.13 -m venv .venv-fresh
venv-fresh\Scripts\python.exe -m pip install -r requirements.txt
```

Dependency check:

```text
No broken requirements found.
```

Cache-first runner:

```text
python run_all.py
...... [100%]
6 passed in 31.51s
```

Independent verification in the fresh environment:

```text
python -m pytest tests/test_verification.py -q
...... [100%]
6 passed in 31.51s
```

This independently verifies the pinned environment, frozen split, 42 saved predictions,
42 metric rows, NISQ limits, notebook outputs, and required report/slides deliverables.

A fresh-environment full retraining was also captured in `RETRAIN_RUN.log`. The log
shows data preparation, all classical and quantum model stages, master aggregation,
and the final 6/6 verification suite.
