# McCabe-Thiele Distillation Column: ML-Based Stage Prediction

Predicting the number of theoretical stages and the feed stage location of a binary
distillation column using machine learning, trained on synthetic data generated with the
McCabe-Thiele method.

## Project Overview
The McCabe-Thiele method is a classical chemical engineering technique for finding the number of
equilibrium stages in a binary distillation column, given the relative volatility, reflux ratio and
feed/product compositions. This project:

1. Implements the McCabe-Thiele stepping algorithm in Python
2. Generates a synthetic dataset of 5000 distillation column designs
3. Trains a linear regression baseline to predict the **number of theoretical stages** and the **feed stage**
4. Improves it with **polynomial features and Ridge regularization**, choosing the degree and penalty on a cross-validation set

## Dataset Generation
Random seed fixed (`np.random.seed(42)`). Each row is one column design:

| Variable | Description | Sampling range |
|---|---|---|
| `alpha` | Relative volatility | 1.5 - 10 |
| `xF` | Feed composition | 0.2 - 0.8 |
| `xD` | Distillate composition | sampled above the equilibrium curve at `xF`, capped at 0.99 |
| `R_min` | Minimum reflux ratio | derived from `alpha`, `xF`, `xD` (pinch point) |
| `R` | Actual reflux ratio | `R_factor` x `R_min`, with `R_factor` sampled 1.1 - 1.8 |
| `xB` | Bottoms composition | 0.001 - 0.05 (sampled independently) |

Result: 5000 rows, stage count 5 to 40, feed stage 2 to 17, no non-converged cases.

**Design decisions:**
- `xD` is sampled relative to the equilibrium curve, otherwise the specification can become physically invalid.
- `R` is sampled as a multiple of `R_min`, not independently, which would often give unrealistically low stage counts.
- `xB` is sampled independently of `xF`, in a fixed low range, because tying it to `xF` collapses its variance.
- Rows that fail to converge within 100 stages are flagged and excluded (none occurred in the final dataset).

## Exploratory Findings
Correlation with the targets (full 5000 rows):

| Feature | `stage_numbers` | `feed_stage` |
|---|---|---|
| `alpha` | -0.72 | -0.41 |
| `R` | 0.65 | 0.71 |

`xF`, `xD` and `xB` are weaker. Plots of stage count against `alpha` and `R_factor` show a curved,
inverse-shaped relationship, which is a problem for a purely linear model.

## Results

### 1. Linear regression baseline (notebook 01)
Features: 5 raw inputs plus `1/alpha`, `1/R` and their product, standardized with `StandardScaler`.
80/20 train/test split. Metrics are on the held-out test set (1000 rows).

| Target | Train R² | Test R² | Test RMSE |
|---|---|---|---|
| Number of stages | 0.84 | 0.84 | 1.50 |
| Feed stage | 0.69 | 0.71 | 0.87 |

### 2. Polynomial features + Ridge (notebook 02)
Every model is a pipeline: polynomial features, then scaling (fit on training data only), then regression.
Split: 4000 train / 500 cross-validation (CV) / 500 test. **All choices were made on the CV set; the test set has not been used yet.**

| Model | Columns | Stages CV RMSE | Feed stage CV RMSE |
|---|---|---|---|
| Linear (degree 1) | 8 | 1.57 | 0.91 |
| Polynomial degree 4, no penalty | 494 | 0.39 | 0.33 |
| Polynomial degree 5, no penalty | 1,286 | 0.57 | 0.51 |
| Polynomial degree 6, no penalty | 3,002 | 6.82 | 5.59 |
| Degree 4 + Ridge (best penalty, 1e-5) | 494 | 0.39 | 0.33 |
| Degree 5 + Ridge (best penalty) | 1,286 | 0.37 | 0.32 |
| Degree 6 + Ridge (best penalty, 1e-2) | 3,002 | 0.38 | 0.33 |

What the results show:
- **Linear regression underfits.** Train and CV error are close and both high, and the relationship is curved.
- **Higher degrees overfit.** Degree 4 is best without a penalty. Degrees 5 and 6 get worse because they have far more columns than the 4000 training rows can support.
- **Ridge rescues the high degrees** (degree 6 drops from 6.82 to about 0.38) **but does not beat degree 4.** Degrees 4, 5 and 6 end up within about 0.02 of each other, which is a tie on a 500-row CV set.
- **Chosen model: degree 4 with no penalty** (plain linear regression on the 494 degree-4 features). When models tie, the simpler one is preferred.

Note: the numbers in section 1 and section 2 come from different splits (a 1000-row test set vs. a 500-row CV set), so they are not directly comparable. The degree-1 row in section 2 is the like-for-like baseline.

## Limitations
- Synthetic data, constant relative volatility, saturated liquid feed (q=1)
- Model choices rest on a 500-row CV set, so differences smaller than about 0.02 RMSE are within noise
- With a degree-4 polynomial the two targets end up much closer (best CV R² of 0.99 for stages and 0.96 for the feed stage), so most of the feed stage gap in the linear baseline was model shape, not a narrower spread
- Only linear, polynomial and Ridge models so far; no tree-based or neural network models yet
- Final test-set performance is not reported yet

## Next
Neural network, Random Forest, XGBoost, feed stage as a classification problem, and a final comparison of all models on the test set.

## Files
- `01_linear_regression_baseline.ipynb`: data generation, exploration, linear baseline
- `02_polynomial_ridge.ipynb`: polynomial degree search and Ridge regularization
- `requirements.txt`: Python dependencies

## How to run
```
pip install -r requirements.txt
jupyter notebook 01_linear_regression_baseline.ipynb
jupyter notebook 02_polynomial_ridge.ipynb
```

## Author
Built by [iqras-dev](https://github.com/iqras-dev). Chemical Engineering background, transitioning into AI/ML engineering.
