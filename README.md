# CMSmark Advanced Models (MLP & XGBoost)

This repository contains the training and testing workflow for the **CMSmark advanced machine‑learning classification models** based on gene‑expression features.

- `training_mlp.py`: trains and evaluates a Multi‑Layer Perceptron (MLP) classifier.
- `training_xgboost.py`: trains and evaluates an XGBoost classifier.
- `run_mlp_xgboost.py`: convenience script that runs both training scripts in sequence.

All scripts assume that input data and feature files are located in the `../data` and `../features` folders (relative to the `models` directory), and that results are written to the `../result` folder.

## Requirements

- **Python**: 3.10+  
- **Python packages**:
  - `pandas`
  - `numpy`
  - `matplotlib`
  - `seaborn`
  - `scikit-learn`
  - `xgboost`

You can install the required packages with:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost
```

## Data and Splits

- **Input data**: `trainset.csv` and `testset.csv` (under `../data/`), with samples labeled by CMS class in the `prediction` column.
- **Train / external test split**: Both scripts perform an internal stratified 80/20 train/validation split on the training set and use an external, untouched test set for the final evaluation.
- **Class balance**: Class distributions for train and test are visualized as bar plots (e.g. `class_distribution_train_test.png`) in the corresponding `../result/.../validation` folders.

## Feature Selection Strategy

We apply several univariate feature‑selection analyses to define subsets of informative features, and **decided to continue with the ANOVA F‑test–derived feature sets for the final advanced models**.

- **ANOVA F‑test** (`anova_f_test.csv`):
  - `Excellent`
  - `Good`
  - `Excellent_Good` (combination of Excellent and Good features)
- **Mutual Information** (`mutual_information.csv`):
  - `Good`
  - `Moderate`
  - `Good_Moderate` (Good + Moderate features)
- **Feature–Label Correlation** (`feature_label_correlation.csv`):
  - `Good`
  - `Moderate`
  - `Good_Moderate` (Good + Moderate features)

For each analysis and group, we intersect the selected features with the available training features (excluding `prediction`, `Sample_ID`, and `test`) and train the models on:

- **Excellent / Good feature sets individually**, and  
- **Combined sets** (e.g. Excellent+Good or Good+Moderate), capturing both highly and moderately informative features.

Across all experiments, the **ANOVA F‑test “Excellent” feature group produced the best overall performance** for both MLP and XGBoost and is therefore used as the primary feature set for reporting final advanced‑model performance.

## Models and Training

For every selected feature group we train and evaluate:

- **MLP classifier** (`training_mlp.py`)
  - `StandardScaler` preprocessing.
  - Optional PCA on the selected features (configurable list of `n_components` inside the script).
  - Optional hyperparameter tuning with `GridSearchCV` over hidden layer sizes, activation functions, regularization (`alpha`) and learning rate.
  - Implemented using a `scikit‑learn` `Pipeline` so preprocessing is consistent across cross‑validation, validation and external test evaluation.
  - Saves metrics tables, confusion matrices, ROC curves and permutation‑based feature‑importance plots.

- **XGBoost classifier** (`training_xgboost.py`)
  - `StandardScaler` preprocessing.
  - Optional PCA.
  - Hyperparameter tuning with `GridSearchCV` over number of trees, depth, learning rate, subsampling and column sampling.
  - Implemented as a `scikit‑learn` `Pipeline` with `XGBClassifier`, allowing the same preprocessing and evaluation flow as for MLP.
  - Saves metrics tables, confusion matrices, ROC curves and native tree‑based feature‑importance plots (when PCA is not used).

### PCA Experiments

`training_mlp.py` supports PCA experiments analogous to the basic models:

- Multiple PCA dimensions can be configured (e.g. 10, 50, 100, 200, 300, 400).
- For each `n_components`, a dedicated subfolder (e.g. `pca10`, `pca50`, …) is created under the corresponding result directory.
- PCA is fitted only on the training portion inside the pipeline, and the same transformation is applied to validation and test sets.

## Evaluation on the Test Set

For both MLP and XGBoost, we evaluate on the external test set using the same feature subsets and (optionally) PCA settings. For each configuration the scripts compute and save:

- **Accuracy**
- **Macro‑averaged Precision**
- **Macro‑averaged Recall**
- **Macro‑averaged F1‑score**
- **Confusion matrices** (validation and test, as CSV and heatmap images)
- **One‑vs‑rest ROC curves** per CMS class, including AUC values

Key visual outputs include:

- **Class distribution (train vs test)** plots per feature‑selection setting.
- **MLP ROC curves (test set)** for ANOVA‑selected features, summarizing performance across CMS classes.
- **XGBoost ROC curves (test set)** for ANOVA‑selected features, providing a complementary tree‑based comparison.

Result directories under `../result` are organized by feature‑selection method (ANOVA, mutual information, feature–label correlation), feature group (e.g. Excellent, Good, Excellent_Good), model type and, when used, PCA setting.

## How to Run

1. **Prepare data**
   - Place `trainset.csv` and `testset.csv` in the `../data/` directory relative to this `advance` folder (i.e. under `application/models/data/`).
2. **Install dependencies**
   - Ensure the Python packages listed in **Requirements** are installed.
3. **Run both advanced models**
   - From the project root (or any directory), execute:
   ```bash
   python "application/models/advance/run_mlp_xgboost.py"
   ```
4. **Inspect results**
   - Outputs (metrics tables, confusion matrices, ROC curves, feature‑importance plots, PCA subfolders, etc.) will be written into the `../result/` subdirectories, organized by feature‑selection method, feature group, model type, and PCA configuration.

## Final Test‑Set Performance (ANOVA “Excellent” Features)

Using the **ANOVA F‑test Excellent feature subset**, the final external test‑set performance for the advanced models is:

| Metric     | XGBoost | MLP  |
|-----------|---------|------|
| Accuracy  | 0.92    | 0.91 |
| Precision | 0.93    | 0.93 |
| Recall    | 0.91    | 0.91 |
| F1‑score  | 0.92    | 0.92 |

<img width="800" height="700" alt="xgb_roc_curve_test" src="https://github.com/user-attachments/assets/13c1e4b9-7ae9-44dc-b33b-2b293b69eef9" />
<img width="800" height="700" alt="mlp_roc_curve_test" src="https://github.com/user-attachments/assets/737d65dd-e637-4c54-bfe7-045bb69878c8" />


## Contributing
Contributions are welcome! Please open an issue or submit a pull request for any enhancements or bug fixes.

## License
This project is licensed under the MIT License. See the LICENSE file for details.

