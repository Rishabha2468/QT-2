# Same Data, Different Answers: code and results

1. Put `diabetic_data.csv` (UCI, https://doi.org/10.24432/C5230J) in this folder.
2. `pip install pandas numpy scipy statsmodels scikit-learn lightgbm imbalanced-learn matplotlib`; in R: `install.packages(c("dplyr","car","pROC"))`
3. Run in order: `Rscript stage1.R`, `python e1.py`, `python e2.py`, `python e6.py`, `python e7.py`, `python figs.py`

| Script | What it does | Output |
|---|---|---|
| stage1.R | Classical analysis: chi-square, nested logistic models, checks (Table 2, Fig 1) | s1_chisq.csv, s1_nested.csv |
| common.py | Data preparation; every varied choice is an argument | |
| e1.py | 240-analysis multiverse (Fig 3, Fig 5) | e1_multiverse.csv |
| e2.py | Leakage (Fig 4 top), splits, later patients (Fig 7), rates by code | e3_leakage.csv, e2_validation.csv, e4_later.csv, e5_codes_*.csv |
| e6.py | Who gets flagged (Fig 6) | e6_overlap.csv, e6_who.csv |
| e7.py | Coin-flip test (Fig 4 bottom), training size and predictor sets (Fig 8), follow-up lists (Table 5), stability of variance shares (printed) | e7_coinflip.csv, e8_learning.csv, e9_predictors.csv, e10_list.csv |
| an.py | Prints the summary numbers quoted in the text | |
| figs.py | Draws the eight figures | figures/ |

`published_studies.csv` is the review behind Table 4 and Figure 2. Check each row against the paper before relying on it.
