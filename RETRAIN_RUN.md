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

Stage completion:

- Data preparation: completed, frozen 1200/300/500 split.
- Classical baselines: completed, four models across three seeds.
- Dense angle: completed, two and three layers across three seeds.
- Amplitude: completed, two, three and four layers across three seeds.
- Re-uploading: completed, two, three and four layers across three seeds.
- 8-qubit angle: completed, two and three layers across three seeds.
- Master aggregation: completed, 42 rows.
- Verification: 6 tests passed after aggregation.

## Captured stage evidence

```text
python run_all.py --retrain
Saved frozen splits: train=1200 / val=300 / test=500
Saved classical metrics: results/metrics/classical_baselines.csv
Dense angle completed L=2 and L=3 for seeds 42, 100, 2026
Amplitude completed L=2, L=3 and L=4 for seeds 42, 100, 2026
Re-uploading completed L=2, L=3 and L=4 for seeds 42, 100, 2026
8-qubit angle completed L=2 and L=3 for seeds 42, 100, 2026
Master aggregation completed: 42 rows (14 configurations x 3 seeds)
Verification: 6 passed
```
