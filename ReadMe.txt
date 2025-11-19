Requirements

Python 3.8+

pandas

numpy

scikit-learn

tensorflow (2.x)

joblib

matplotlib (for benchmarking plots)

----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------Usage

1. Train ANN Models

python train_aac_ann.py

This script:

Reads Updated_AAC_Formulations (3).xlsx

Performs feature engineering (water-to-binder, oxide ratios, interaction)

Builds and trains enhanced ANN architectures with early stopping

Saves preprocessing pipeline to scaler.pkl

Saves trained models as ann_<target>_enhanced.h5

2. Predict Strength on All Samples

python predict_aac_ann.py

This script:

Loads scaler.pkl and ann_*.h5

Applies identical feature engineering and scaling

Predicts compressive and flexural strength for every row

Writes results to concrete_strength_predictions.xlsx

3. Benchmark Models

python benchmark_aac_ann.py

This script:

Loads the trained ANN and scaler.pkl

Applies the same preprocessing

Splits data 70/30, trains Linear Regression & Random Forest baselines

Computes RMSE, MAE, R² for each model

Displays a comparison table and plots ANN residuals

--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

Improving Performance

Hyperparameter Tuning: Use Keras Tuner to search layer sizes, dropout, learning rates.

Feature Selection: Use RF importances or PCA to reduce input dimensionality.

Stacking/Ensembling: Combine ANN and tree-based predictions with a meta-learner.

Multi-output Learning: Train on multiple age targets simultaneously for shared representations.

Cross-validation: Validate with k-fold to ensure generalization.



