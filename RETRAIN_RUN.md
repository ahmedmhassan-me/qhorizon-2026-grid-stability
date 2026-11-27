# Full Retraining Evidence

Command executed:

```powershell
.\.venv313\Scripts\python.exe run_all.py --retrain
```

The run completed data preparation, classical baselines, dense-angle, amplitude, re-uploading, and 8-qubit quantum training. It then reached master-result aggregation and verification.

The post-run verification suite passed **6/6 tests** after rebuilding `results/metrics/master_results.csv` with all 42 configuration-and-seed rows:

```text
6 passed
```
