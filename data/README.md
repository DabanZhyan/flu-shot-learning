# Survey files

Sign in to [DrivenData](https://www.drivendata.org/competitions/66/flu-shot-learning/), join Flu Shot Learning, accept the [rules](https://www.drivendata.org/competitions/66/flu-shot-learning/rules/) and open **Data download**. Save these four files with their original names.

| File | Purpose | Rows |
|---|---|---:|
| training_set_features.csv | 35 survey features | 26,707 |
| training_set_labels.csv | Two vaccination labels | 26,707 |
| test_set_features.csv | Unlabeled survey responses | 26,708 |
| submission_format.csv | Required order and column names | 26,708 |

Join on respondent_id. The labels are h1n1_vaccine and seasonal_vaccine. A value of 1 means vaccinated. Keep the two probabilities in that same order when submitting.

For Colab, use the upload prompt in notebook 06. For local training, create a raw subfolder here and place all four CSVs inside it. Keep these files off GitHub. The competition restricts redistribution. Do not privately share code or data outside your competition team.
