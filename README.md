# Early readmission after discharge
Educational simulation by Dikshant Joshi. No patient records or clinical use.
Run python -m pip install numpy pandas pillow and then python analysis.py in this folder.
The script regenerates cohort.csv and prints the descriptive and model checks.
Fields: id = generated row key, age = years, prior = inpatient stays in preceding year, days = length of stay, early = inpatient return before day 30 (1 yes, 0 no).
Seed 172. Training rows 0-1799, validation 1800-2399, test 2400-2999.
For each evaluation batch the printed values are start row, event count, model captures at 90, ROC AUC, Brier, constant Brier, prior-only captures and mean score. Final subgroup rows show size, events, selected, captured for ages below 65 then 65+.
The logistic generator deliberately favors the fitted model. Do not infer effectiveness of outreach.
Reference: https://archive.ics.uci.edu/dataset/296/

