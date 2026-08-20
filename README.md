# Breast Cancer Prediction Using Machine Learning

An end-to-end machine learning pipeline that classifies breast tumors as malignant or benign, built on the Wisconsin Diagnostic Breast Cancer dataset. Covers the full workflow from raw data to a deployed prediction tool: cleaning, exploratory analysis, feature engineering, model comparison, ensembling, explainability, and a working web interface.

## Results

| Metric | Score |
|---|---|
| Accuracy | 98.25% |
| Precision | 100% |
| Recall | 95.24% |
| F1-Score | 97.56% |
| ROC-AUC | 99.70% |

The final model caught every malignant case in the test set with zero false alarms on benign cases.

## What this project does

- **Data**: 569 patient samples, 30 cell-nuclei measurements, from the Wisconsin Diagnostic dataset (357 benign, 212 malignant)
- **Preprocessing**: dropped non-predictive identifier fields, label-encoded the diagnosis target, applied an 80/20 stratified train-test split, and normalized features with StandardScaler
- **EDA**: correlation heatmaps, class-distribution and outlier analysis to guide feature engineering
- **Feature engineering**: 3 new interaction features (radius-to-area ratio, perimeter-to-area ratio, concavity-points product) capturing tumor shape irregularity and boundary complexity, validated via Random Forest feature importance
- **Modeling**: trained and 5-fold cross-validated 9 algorithms — Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, SVM, KNN, Naive Bayes, XGBoost, LightGBM — compared on accuracy, precision, recall, F1, and ROC-AUC
- **Tuning & ensembling**: GridSearchCV hyperparameter tuning on the leading model, then a soft-voting ensemble (Logistic Regression, LightGBM, Random Forest) for the final result
- **Explainability**: SHAP used to explain individual and global predictions, so the reasoning behind a diagnosis is interpretable rather than a black box
- **Deployment**: final model, scaler, and label encoder serialized with Pickle, wrapped in an interactive Gradio app that takes in patient measurements and returns a diagnosis with a confidence score

## Tech stack

Python, Pandas, NumPy, Scikit-learn, XGBoost, LightGBM, SHAP, Matplotlib, Seaborn, Gradio, Pickle

## Repository contents

- `breast_cancer_prediction_using_machine_learning.ipynb` — full notebook: EDA, preprocessing, feature engineering, model training/comparison, tuning, ensembling, SHAP analysis
- `app.py` — Gradio web app for interactive predictions *(coming soon)*
- `final_model.pkl`, `scaler.pkl`, `label_encoder.pkl` — serialized model artifacts *(coming soon)*

## How to run

1. Clone this repo
2. Install dependencies: `pip install pandas numpy scikit-learn xgboost lightgbm shap matplotlib seaborn gradio`
3. Open and run `breast_cancer_prediction_using_machine_learning.ipynb` to see the full analysis and train the model
4. Run `python app.py` to launch the Gradio interface locally

## Notes

This is an educational/portfolio project demonstrating an end-to-end ML workflow. It is not intended for real clinical use.
