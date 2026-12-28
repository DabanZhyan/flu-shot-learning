# Flu Shot Learning | Predicting vaccination from survey responses

Can survey answers help predict who received the H1N1 vaccine and who received the seasonal flu vaccine? Our three-person data mining project compared machine learning models on 26,707 labeled respondents from the National 2009 H1N1 Flu Survey. For each test respondent we estimated two separate probabilities.

**Best public ROC AUC 0.8638 · Rank #132 at submission · Five-fold mean ROC AUC 0.869749**

| DrivenData submission | Public ROC AUC | Rank when recorded |
|---|---:|---:|
| E4 · CatBoost, random forest and logistic regression | 0.8616 | #549 |
| Five model families with ten additional features | **0.8638** | **#132** |

The second submission gained 0.0022 AUC and moved up 417 places. Public ranks can change. The competition averages the ROC AUC for the two vaccines. This measures how well the model ranks vaccinated people above unvaccinated people. Accuracy depends on a separate decision cutoff.

## Run the final experiment in Google Colab

1. Get the four original CSVs using the [data guide](data/README.md). Keep the files on your computer.
2. Download [06_final_ensemble.ipynb](notebooks/06_final_ensemble.ipynb) using the download button on GitHub. Open [Google Colab](https://colab.research.google.com/) and choose **File → Upload notebook**.
3. Choose **Runtime → Run all**. When the file picker appears, select all four CSVs together. Skip the optional ZIP for a fresh run. Earlier notebooks are optional.
4. Keep the runtime connected. Training multiple models across five folds can take a while. Save both downloads when prompted. The competition file is `flu_shot_target_blend.csv`. The validation archive contains individual predictions, so keep it private.

## What we tried

- **Missing answers.** We compared median, nearest-neighbor and iterative imputation. Flags for unanswered questions helped, especially for H1N1.
- **Feature selection.** The 20 features chosen using SHAP nearly matched all 35 original questions. We retained all 35 for the competition.
- **Feature engineering.** We added six pairs of survey answers and four counts to the boosted models. Each new input uses only one respondent’s answers.
- **Model selection.** We stratified five folds by the four possible vaccination combinations. We compared weighted averages of probabilities for each vaccine separately. Both vaccines selected the same weights.

| Final component | Weight |
|---|---:|
| CatBoost with seeds 42, 123 and 2026 | 20% each, 60% total |
| LightGBM | 15% |
| XGBoost | 15% |
| Random forest | 5% |
| Logistic regression | 5% |

### Validation results

| Vaccine | Mean fold AUC | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| H1N1 | 0.873490 | 85.79% | 73.99% | 51.09% | 0.6045 |
| Seasonal flu | 0.866008 | 79.02% | 78.23% | 76.12% | 0.7716 |

The last four columns use out-of-fold predictions at a 0.50 cutoff. H1N1 recall shows that the classifier missed almost half of vaccinated respondents at this cutoff. We submitted continuous probabilities. Repeatedly choosing models on the same folds can make validation scores optimistic. These historical survey associations do not establish cause and effect.

## Project guide

| Location | Purpose |
|---|---|
| [Notebooks](notebooks/) | 01 explores models including a neural network. 02 and 03 cover baselines and additional analyses. These and 04_drive expect the CSVs in Google Drive under My Drive/colab_notebook. |
| [E4](notebooks/04_e4_upload.ipynb) | First submission using direct uploads |
| [Feature engineering](notebooks/05_feature_engineering.ipynb) | Original and enhanced CatBoost comparison |
| [Final ensemble](notebooks/06_final_ensemble.ipynb) | Complete second submission workflow |
| [Results](results/summary.csv) | Fold averages for each recipe. Target-specific and FiveModels coincide because both targets chose the same blend. |
| [Report](reports/Flu_Shot_Defense.html) | Download the HTML and open it in a browser for charts, interpretation and defense questions. Some exploratory experiments are documented only in the report. |

## Local alternative

Use Python 3.12 and the four CSVs in `data/raw/`. In PowerShell, open the repository folder and run the following commands. The dependencies are for the final Python script. Colab notebooks manage their own environment.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src/train.py
```

The script writes predictions, validation tables and cached runs under `output/`. Run it again to reuse completed folds. The tracked [results](results/) are the recorded experiment. Library versions and hardware can affect reruns. Keep raw files, generated predictions and notebook outputs out of commits.

[DrivenData problem description](https://www.drivendata.org/competitions/66/flu-shot-learning/page/211/) · [Competition rules](https://www.drivendata.org/competitions/66/flu-shot-learning/rules/)