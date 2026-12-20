# Linear Regression for Housing Price Prediction

Linear regression trained with batch gradient descent, written from scratch in NumPy. The model predicts house price from square footage on a 50,000-row Kaggle dataset. The project covers the full workflow: cleaning, a leakage-free train/test split, feature scaling, training, verification against an independent method, evaluation against a baseline, and experiments on learning rates and scaling.

**Headline result:** on 9,996 unseen houses the model's RMSE is **$50,448**, against **$76,494** for a predict-the-mean baseline (a **34% reduction**, R² of about 0.565). The test error is only 0.6% above the train error, and the learned weights match a least-squares fit to 0.006%.

## Data

- Source: [Housing Price Prediction Data](https://www.kaggle.com/datasets/muhammadbinimran/housing-price-prediction-data) on Kaggle. The dataset is not included in this repo; download it and save it as `housing_price_dataset.csv` next to the scripts.
- 50,000 rows with `SquareFeet`, `Bedrooms`, `Bathrooms`, `Neighborhood`, `YearBuilt` and `Price` (the target). There are no missing values or duplicates.
- **Cleaning:** 22 rows had negative prices, which are invalid. They were dropped before splitting (50,000 to 49,978 rows). Rule-based cleaning like this is safe to do before the split because it doesn't learn anything from the data.
- **Split:** the first 80% of rows for training (39,982) and the last 20% for testing (9,996), with no shuffling. The file's row order appears random, so both parts look alike.

## Method

- **Scaling:** min-max scaling, `(x - min) / (max - min)`, applied to both SquareFeet and Price. The min and max come from the **training set only** and are reused on the test set, so no information from the test data leaks into training. Predictions are converted back to dollars before any error is reported.
- **Model:** `price_scaled = w * x_scaled + b`
- **Cost:** `J(w, b) = (1 / 2m) * sum((w * x + b - y) ** 2)`
- **Gradients:** `dJ/dw = (1 / m) * sum((w * x + b - y) * x)` and `dJ/db = (1 / m) * sum(w * x + b - y)`
- **Update:** `w` and `b` are updated simultaneously with learning rate 0.3 (the old `w` is used for `b`'s update).
- **Stopping:** training stops when the cost changes by 1e-12 or less in one step, or after 15,000 iterations. A non-finite cost stops the run and is reported as divergence.

## Results

| Measure | Value |
|---|---|
| Train RMSE | $50,150 |
| Test RMSE | $50,448 (0.6% above train) |
| Baseline test RMSE (train mean for every house) | $76,494 |
| Improvement over baseline, test | 34.05% |
| R², test | about 0.565 |
| Iterations to converge | 460 |

In dollars, the fitted line says a house costs about **$99 more per extra square foot** (roughly $125,200 at 1,000 sq ft and $323,300 at 3,000 sq ft).

**The ceiling.** Even a perfect straight-line fit can't do much better. On the training data the best possible improvement over the baseline is 33.9%, so 34% on the test set is essentially at the ceiling. Prices in this dataset contain noise that SquareFeet cannot explain.

**Verification against an independent method.** Gradient descent is compared with `np.polyfit`, which solves least squares directly with no learning rate and no iterations. The result depends on the stopping tolerance:

| Tolerance | Iterations | Error in w | Error in b |
|---|---|---|---|
| 1e-8 | 226 | 0.597% | 0.511% |
| 1e-10 | 343 | 0.060% | 0.051% |
| 1e-12 | 460 | 0.006% | 0.005% |

A 100 times tighter tolerance gives roughly a 10 times smaller error for about 117 extra iterations. The final model uses 1e-12.

## Experiments

### Learning rate (scaled data, tolerance 1e-8)

| Learning rate | Iterations | Final cost | Outcome |
|---|---|---|---|
| 0.001 | 15,000 | 0.005449 | Too small: hit the iteration cap, still improving |
| 0.003 | 10,862 | 0.005222 | Slow, and stopped slightly early |
| 0.01 | 4,185 | 0.005204 | Works |
| 0.1 | 595 | 0.005197 | Works |
| 0.3 | 226 | 0.005197 | **Chosen:** reaches the best cost with a wide safety margin |
| 1 | 76 | 0.005197 | Works, but close to the edge |
| 1.5 | 77 | 0.005197 | Overshoots on the first step, so not faster than 1 |
| 1.8, 2, 3 | n/a | n/a | Diverged |

The best achievable cost on this data is about 0.005197. The learning rate has a sharp threshold, between 1.5 and 1.8 here. Below it, training converges. Above it, each step overshoots by more than the last and the cost explodes. 0.3 is about five times below the threshold, which leaves room if the data or the feature set changes.

![Scaled learning-rate sweep](results/lr_scaled.png)

### Why scaling matters (unscaled SquareFeet)

![Unscaled learning-rate sweep](results/lr_unscaled.png)

- On raw SquareFeet (values around 1,000 to 3,000), only learning rates of about 3e-7 or lower survive. Larger rates diverge.
- At the start, `dJ/dw` is about 2,000 times larger than `dJ/db`, because the raw feature is multiplied into the gradient. The learning rate must be tiny to keep `w` stable, which makes `b` move extremely slowly. On scaled data the two gradients are similar in size.
- The unscaled runs finish in 8 to 156 iterations, but they stop too early: the cost per step changes by less than the 1e-8 tolerance while `b` is still near 0 (the best value is about 0.053). The final cost is 0.00530, worse than the 0.00519 on scaled data. A stopping rule based on cost change cannot tell "converged" from "crawling".
- Running with a near-zero tolerance for 100,000 iterations (experiment 4, optional) still leaves `b` at about 0.0001.

## Limitations and next steps

- One feature only. A multi-feature version (SquareFeet, Bedrooms, Bathrooms, YearBuilt) using vectorized gradient descent is the planned next step. The other features are weakly correlated with price in this dataset, so only a small gain is expected.
- The dataset appears synthetic and noisy, so a lot of the error is irreducible. The model is a straight line and can't capture anything non-linear.
- Min-max scaling is sensitive to outliers, and test values beyond the training range would scale outside [0, 1]. This doesn't happen here: all test SquareFeet values are inside the training range.
- Neighbourhood (categorical) is not used.

## How to run

```
pip install -r requirements.txt
```

1. Download the dataset from Kaggle and save it as `housing_price_dataset.csv` in this folder.
2. `python splitting_data.py` drops invalid rows and writes `housing_train.csv` and `housing_test.csv`.
3. `python training.py` scales the data, trains the model and writes `train_to_evaluate.json` with the learned parameters.
4. `python evaluate.py` evaluates on the test set and prints the RMSE and the comparison with the baseline.
5. `python experiments.py` reruns the learning-rate, scaling and tolerance experiments and saves the plots to `results/`. It imports `training.py` (so it also reruns training) and needs `housing_train.csv` from step 2. An optional slow check can be enabled with `RUN_SLOW_CHECK = True` inside the file.

## Files

| File | Purpose |
|---|---|
| `splitting_data.py` | Cleaning and the 80/20 split |
| `training.py` | Scaling, cost, gradients, gradient descent; saves the trained parameters |
| `evaluate.py` | Test-set evaluation and baseline comparison |
| `experiments.py` | Learning-rate sweeps, scaling comparison, tolerance study |
| `results/` | Plots from the experiments |