# Semiconductor Manufacturing Quality Prediction

**Industrial AI | Predictive quality | Sensor analytics | Machine learning**

A notebook-based study of pass/fail yield prediction in semiconductor manufacturing using high-dimensional process measurements. The project investigates whether redundant sensor variables can be removed while retaining useful classification performance.

## Project at a glance

| Observations | Numerical sensors | Original failures | PCA components |
|---:|---:|---:|---:|
| 1,567 | 590 | 104 (6.64%) | 60 |

## Engineering workflow

```mermaid
flowchart TD
 A[Sensor measurements] --> B[Missing values and feature filtering]
 B --> C[Exploratory analysis and outlier treatment]
 C --> D[SMOTE and train-test split]
 D --> E[Standard scaling and PCA]
 E --> F[Classifier comparison and tuning]
 F --> G[Gaussian Naive Bayes selection]
```

## Feature engineering

The original dataframe has 592 columns: 590 numerical sensor variables, a timestamp and a target. The notebook applies a 20% missingness threshold, mean imputation, constant-column removal, standard deviation filtering, correlation filtering and additional median-based filtering. It then applies PCA with 60 components.

![Feature reduction](assets/feature-reduction.png)

## Model comparison

![Model comparison](assets/model-comparison.png)

| Model | Recorded train accuracy | Recorded test accuracy |
|---|---:|---:|
| Logistic Regression | 77.69% | 73.69% |
| Logistic Regression Tuned | 77.64% | 77.64% |
| Decision Tree | 100.00% | 87.36% |
| Decision Tree Tuned | 96.97% | 86.45% |
| Random Forest | 100.00% | 97.49% |
| Random Forest Tuned | 100.00% | 97.72% |
| SVM | 100.00% | 76.08% |
| SVM Tuned | 78.22% | 74.03% |
| Gaussian NB | 90.87% | 85.99% |
| Gaussian NB Tuned | 90.87% | 86.45% |
| KNN | 79.15% | 68.56% |
| KNN Tuned | 100.00% | 73.58% |
| XGBoost | 100.00% | 96.13% |
| XGBoost Tuned | 100.00% | 96.01% |

The original notebook selects tuned Gaussian Naive Bayes (`var_smoothing=0.0012328467394420659`) and demonstrates in-memory pickle serialization. Its recorded test accuracy is 86.45%. Tuned Random Forest records 97.72%, but the notebook favors Naive Bayes because of its smaller train-test gap. This is a historical selection, not a verified deployment recommendation.

## Exploratory analysis gallery

### Notebook figure — cell 66

![Original notebook output 66](assets/notebook-cell-066-1.png)

### Notebook figure — cell 68

![Original notebook output 68](assets/notebook-cell-068-0.png)

### Notebook figure — cell 70

![Original notebook output 70](assets/notebook-cell-070-1.png)

### Notebook figure — cell 72

![Original notebook output 72](assets/notebook-cell-072-1.png)

### Notebook figure — cell 74

![Original notebook output 74](assets/notebook-cell-074-1.png)

### Notebook figure — cell 76

![Original notebook output 76](assets/notebook-cell-076-0.png)

### Notebook figure — cell 78

![Original notebook output 78](assets/notebook-cell-078-1.png)

### Notebook figure — cell 82

![Original notebook output 82](assets/notebook-cell-082-0.png)

### Notebook figure — cell 84

![Original notebook output 84](assets/notebook-cell-084-1.png)

### Notebook figure — cell 84

![Original notebook output 84](assets/notebook-cell-084-2.png)

### Notebook figure — cell 86

![Original notebook output 86](assets/notebook-cell-086-0.png)

### Notebook figure — cell 88

![Original notebook output 88](assets/notebook-cell-088-0.png)

### Notebook figure — cell 135

![Original notebook output 135](assets/notebook-cell-135-0.png)

### Notebook figure — cell 136

![Original notebook output 136](assets/notebook-cell-136-0.png)


## Validation limitations

- The original workflow applies SMOTE before splitting and fits several preprocessing operations on the full dataset. This introduces leakage risk; the recorded test results should not be interpreted as independent real-world performance.
- The encoded positive class is **pass (1)**, not failure (0). Reported positive-class recall is not failure detection recall.
- Some KNN and XGBoost confusion-matrix calculations reuse a stale prediction variable; their precision and recall are therefore not reproduced here. The tuned logistic regression row also appears inconsistent with the narrative; the table preserves the recorded values.
- The source CSV was not supplied. The notebook has not been rerun, and no trained model file is included. Some legacy APIs may need updates.
- A future validation should split original observations first, fit preprocessing and resampling only inside training folds, and evaluate on an untouched naturally imbalanced test set using failure recall, precision, PR-AUC and balanced accuracy.

## Repository contents

- [Original notebook](notebooks/GSD-FMT-Project.ipynb) — preserved code and outputs
- [Visual project report](docs/project-report.html) — open locally after extracting the repository
- [Recorded model results](docs/model-results.csv)
- `assets/` — original notebook figures and summary charts
- `data/` — dataset instructions

## Running locally

Place the authorized `signal-data.csv` in `notebooks/`, install the dependencies, and open the notebook from that directory. The requirements list is indicative, not a tested lockfile. The original notebook uses older scikit-learn APIs; compatibility changes may be needed.

```bash
python -m pip install -r requirements.txt
cd notebooks
jupyter notebook GSD-FMT-Project.ipynb
```

## Skills demonstrated

Python, pandas, NumPy, Matplotlib, seaborn, scikit-learn, imbalanced-learn, XGBoost, feature engineering, PCA, cross-validation, grid search and model evaluation.
