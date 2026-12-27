# Demonstration Procedure — Mode 1: Recorded-Data Replay

1. Verify environment & run tests: `python -m pytest -v` (`41 passed`).
2. Run headless replay benchmark across all 4 real Kaggle scenarios: `python -m src.runtime.phase5_runner`.
3. Launch Streamlit console (on an environment with `streamlit` installed): `streamlit run app.py`.
4. Confirm top banner displays `RECORDED-DATA REPLAY — NOT A PHYSICAL SENSOR CONNECTION`.
5. Open **Page 1 (System Overview)** and **Page 2 (Transformer Measurements)** to inspect electrical/thermal availability (`17,647` paired rows).
6. Open **Page 8 (Replay Control Center)**, select `scenario_b_alarm_transition_validation`, click **Start**, and step (`Step +1` / `Run All`) to observe source vs. processing timestamps.
7. Open **Page 3 (AI Intelligence Center)** and **Page 5 (Reliability Center)** to inspect `thermal_only__logistic_regression__seed42` scores, local attributions, entropy, and OOD status.
8. Open **Page 7 (Alert Center)** to inspect generated alerts (`source_indicator_oti_alarm`, `ai_isolated_abnormal`, `oil_level_indicator_low_demo`), acknowledge, and resolve an alert.
9. Open **Page 11 (Experiment & Report Center)** to export prediction history CSV.
