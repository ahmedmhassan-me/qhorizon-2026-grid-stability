# Verification Results

Command: `.\.venv313\Scripts\python.exe -m pytest tests/test_verification.py -v`

Result: **6 passed** in 10.60 seconds.

The verification suite confirms:

- exact frozen split sizes and stratification;
- removal of target-leaking `stab` and collinear `p1`;
- every saved prediction recomputes the reported Accuracy, Macro F1, and ROC-AUC;
- all circuits remain within the 10-qubit limit;
- all 42 prediction and metric artifacts are complete;
- the report and PPTX deliverables exist;
- executed notebook outputs are preserved.
