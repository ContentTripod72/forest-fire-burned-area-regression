# Forest Fire Burned-Area Regression

Predicting how many hectares a forest fire burns from weather and fire-index data, comparing a random forest and a gradient boosting regressor against simple mean/median baselines.

Summarized: this is a hard prediction problem. Both tuned models beat the hectare-based mean and median baselines on the log scale, but neither beats a baseline that predicts the training-set mean of ln(area + 1), and neither beats the simple baselines in hectares. Neither explains much of the variation in fire size. The project's value is in the full, leak-free pipeline and in an honest evaluation of that result.

## Motivation

I grew up near wildfire country, and forest management is a topic I care about. I chose this dataset to practice the full machine learning workflow on a problem where the honest answer is not "the model works great."

## Dataset 

[Forest Fires](https://doi.org/10.24432/C5D88D), UCI Machine Learning Repository (Cortez and Morais, 2007): 517 fires in Montesinho Natural Park, Portugal, with 12 features and no missing values.

| Feature | Description |
|---|---|
| X, Y | Location in the park (9×9 grid) |
| month, day | Month and day of the week |
| FFMC, DMC, DC, ISI | Fire Weather Index components |
| temp, RH, wind, rain | Temperature, relative humidity, wind, rain |
| **area** (target) | Burned area in hectares (0 to 1090.84) |

About 48% of fires (247 of 517) have a burned area of exactly 0, and the rest are heavily right-skewed (median 0.52 ha, mean 12.85 ha).

## Approach

1. **EDA:** zero vs nonzero fires, fires by month and day, and where in the park fires occur.
2. **Preprocessing:** the target is transformed with ln(area + 1) for training, month and day are one-hot encoded (29 features), and no scaling is applied because both models are tree-based. Predictions are converted back to hectares before scoring.
3. **Split:** 80/20 train/test (413 / 104), stratified on five fire-size bins so both sets get a similar mix of zero, small, and large fires.
4. **Tuning:** grid search with stratified 5-fold cross-validation on the training set only, scored by RMSE on the log scale. The test set is never used for tuning.
5. **Evaluation:** MAE, RMSE, and R² on the held-out test set, in hectares and on the log scale, against three baselines: the training-set mean and median in hectares, and the training mean of ln(area + 1), which is the fair baseline for the log scale. MAE is easy to read in hectares and is less affected by the few huge fires. RMSE punishes large misses more heavily. R² shows whether a model explains more variation than just predicting the mean. The log-scale versions are included because hectare metrics are dominated by a handful of extreme fires, so they say little about typical fires.

## Results

Tuned settings:

- **Random Forest:** `n_estimators=500`, `max_depth=3`, `min_samples_leaf=10`
- **Gradient Boosting:** `n_estimators=200`, `learning_rate=0.01`, `max_depth=1`

Cross-validated RMSE (log scale): baseline (training mean of ln(area + 1)) 1.3689, Random Forest 1.3682, Gradient Boosting 1.3571.

Test set (104 fires):

| Model | MAE (ha) | RMSE (ha) | R² (ha) | MAE (log) | RMSE (log) | R² (log) |
|---|---|---|---|---|---|---|
| Baseline: mean (ha) | 19.564 | **40.380** | -0.002 | 1.876 | 2.078 | -0.943 |
| Baseline: median (ha) | **14.136** | 42.586 | -0.114 | 1.147 | 1.663 | -0.245 |
| Baseline: log-mean | 14.268 | 42.135 | -0.091 | 1.200 | **1.491** | **-0.001** |
| Random Forest | 14.399 | 42.147 | -0.091 | 1.218 | 1.535 | -0.061 |
| Gradient Boosting | 14.283 | 42.159 | -0.092 | 1.203 | 1.507 | -0.023 |

Train vs test (the gap shows how much each model overfits):

| Model | MAE (ha) | RMSE (ha) | R² (ha) | MAE (log) | RMSE (log) | R² (log) |
|---|---|---|---|---|---|---|
| Random Forest (train) | 12.359 | 68.664 | -0.013 | 1.055 | 1.271 | 0.142 |
| Random Forest (test) | 14.399 | 42.147 | -0.091 | 1.218 | 1.535 | -0.061 |
| Gradient Boosting (train) | 12.515 | 68.946 | -0.022 | 1.104 | 1.332 | 0.058 |
| Gradient Boosting (test) | 14.283 | 42.159 | -0.092 | 1.203 | 1.507 | -0.023 |

Train RMSE in hectares is higher than test only because the 1090.84 ha fire is in the training set (the largest test fire is 212.88 ha). On the log scale, both models score a little better on train than on test, but the gap is small because the tuned models are shallow.

![Model comparison](plots/model_comparison.png)

### What Does It Show

- **In hectares, no model beats the baselines.** The mean baseline has the lowest RMSE and the median baseline has the lowest MAE. The original paper reported the same thing for RMSE.
- **On the log scale, the models beat the hectare-based baselines but not a fair log-scale baseline.** Predicting the training mean of ln(area + 1) gets a test RMSE (log) of 1.491, lower than Gradient Boosting (1.507) and Random Forest (1.535). The three are close, and with only 104 test fires I would not rank them.
- **Cross-validation and the test set disagree slightly.** In cross-validation, Gradient Boosting edged the same baseline (1.3571 vs 1.3689), but on the held-out test set it did not. Differences this small could easily be noise, though I did not test that.
- **The models explain very little.** Test R^2 on the log scale is about zero, and predictions fall in a narrow band (Random Forest: 0.84 to 6.14 ha; Gradient Boosting: 1.27 to 4.41 ha) even though actual fires range up to 212.88 ha in the test set.
- **Tuning favored shallow, heavily regularized models.** Deeper trees and faster learning fit the training data much better but did worse on validation data (see the tuning plots), so the data seems to hold little reliable signal for these features.
- **One extreme fire dominates RMSE in hectares.** The largest fire (1090.84 ha) landed in the training set, which is why train RMSE in hectares is higher than test RMSE.

![Random Forest tuning](plots/rf_tuning.png)
![Gradient Boosting tuning](plots/gb_tuning.png)

## Limitations

- Only 517 rows, and a single 80/20 split, so the test metrics are noisy.
- Small groups (for example December, 9 fires) produce unreliable averages in the EDA.
- Only the features in the dataset are used. Fire size likely depends on things not recorded here, such as terrain, fuel, and how quickly a fire was fought.

## Ideas for next steps

- Model "fire or no fire damage" (area = 0) separately from "how large," since nearly half the rows are zero.
- Repeated cross-validation or multiple random splits to measure how much the results move.
- Try other model families and feature engineering.

## How to run

```bash
git clone https://github.com/ContentTripod72/forest-fire-burned-area-regression.git
cd forest-fire-burned-area-regression
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

Running `main.py` prints every result and writes the plots to `plots/` and the results table to `results/`. Randomness is controlled with a fixed seed (`RANDOM_STATE = 42`). Developed with Python 3.13.

## Project structure

```
data/forestfires.csv        dataset
main.py                     full pipeline (EDA, preprocessing, tuning, evaluation)
plots/                      all generated figures
results/model_comparison.csv  final test-set metrics
results/train_vs_test.csv   train and test metrics for both models
requirements.txt            dependencies
```

## AI Usage
I used Ai to debug my code as well as well as check my logic when writing some functions of code. At the end I used it to grade myself and it caught grammar errors and some small bugs.

## Reference

Cortez, P. and Morais, A. (2007). "Forest Fires." UCI Machine Learning Repository. https://doi.org/10.24432/C5D88D
