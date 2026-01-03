# Model Selection Table

These tables summarize the different machine learning models covered in Sprints 2, 3, and 4, as well as those referenced in Bishop (2006) Chapters 1-7. Each team member selected and trained a different model for initial evaluation on the chosen dataset.

## Classification Models

| Model Type                      | Description / Use Case                  | scikit-learn Classifier         | TensorFlow Classifier                  | Optimization (scipy/cvxopt) | Bishop 2006 Reference |
|---------------------------------|-----------------------------------------|---------------------------------|----------------------------------------|-----------------------------|-----------------------|
| Logistic Regression             | Linear classifier for binary/multiclass outcomes | LogisticRegression              | tf.keras.Sequential (Dense, sigmoid)   | scipy (custom)              | Ch. 4.3, 7.2         |
| Naive Bayes                     | Probabilistic classifier assuming feature independence | GaussianNB, MultinomialNB       | Custom (not standard)                  | --                          | Ch. 1.5.4, 2.3.6     |
| Linear Discriminant Analysis (LDA) | Discriminant analysis for classification | LinearDiscriminantAnalysis   | Custom (not standard)                  | --                          | Ch. 4.1, 4.1.3       |
| Support Vector Machine (SVM)    | Support vector machine for classification | SVC, LinearSVC                  | tf.keras.layers.Layer (custom)         | scipy/cvxopt (custom)       | Ch. 7.1, 7.2, 7.5    |
| Kernel Methods                  | Methods using kernel functions for non-linear classification | SVC (with kernel), KernelRidge  | tf.keras.layers.Layer (custom)         | scipy/cvxopt (custom)       | Ch. 6.1, 6.2, 7.1    |
| Neural Network (MLP, Perceptron)| Multi-layer perceptron for complex patterns | MLPClassifier, Perceptron       | tf.keras.Sequential (Dense, relu/softmax) | --                       | Ch. 5.1, 5.2, 5.3    |

## Regression Models

| Model Type                | Description / Use Case                  | scikit-learn Regressor          | TensorFlow Regressor                   | Optimization (scipy/cvxopt) | Bishop 2006 Reference |
|---------------------------|-----------------------------------------|---------------------------------|----------------------------------------|-----------------------------|-----------------------|
| Linear Regression         | Linear model for continuous targets     | LinearRegression                | tf.keras.Sequential (Dense, linear)    | scipy (custom)              | Ch. 3.1, 3.2         |
| Ridge/Lasso Regression    | Regularized linear regression to prevent overfitting | Ridge, Lasso                    | tf.keras.Sequential (Dense, linear)    | scipy (custom)              | Ch. 3.2, 3.3         |
| Support Vector Regression | Support vector machine for regression   | SVR                             | Custom (not standard)                  | scipy/cvxopt (custom)       | Ch. 7.5              |

**Note:**
- Focus on models covered in Sprints 2, 3, 4, and Bishop (2006) chapters 1-7.


---

## Team Member Model Evaluations

| Team Member | Model Type | Library/Classifier | Key Hyperparameters Tried | Optimization Method | Strengths | Weaknesses | Initial Results/Observations |
|-------------|------------|---------------------|---------------------------|---------------------|-----------|------------|------------------------------|
| Walter Chang | Support Vector Machine (SVM) | scikit-learn SVC | C (0.01-10, best ~3.16), kernel='rbf', gamma=0.05 | scikit-learn internal | High accuracy (98.6%), perfect AUC (1.0), good calibration, robust to overfitting | Potential overfitting on small datasets (229 samples), computationally intensive for large data | Test accuracy 98.6%, AUC 1.0, precision/recall/F1 near-perfect; OvR/OvO voting schemes tested; bootstrap CIs show uncertainty |
| Yihan Shi | Logistic Regression | scikit-learn LogisticRegression | penalty='l1', solver='liblinear', max_iter=1000 | scikit-learn internal (liblinear) | Interpretable coefficients, handles high-dimensional data with L1 regularization | Assumes linear relationships, no improved performance with image features, may not capture non-linear image patterns without feature extraction, sensitive to outliers/missing data | Tabular-only: Diagnosis accuracy ~0.86, AUC ~0.95; Severity accuracy ~0.94, AUC ~0.98. Combined (tabular+images): Diagnosis accuracy ~0.86, AUC ~0.94; Severity accuracy ~0.91, AUC ~0.94. L1 aids feature selection; images add ~65K features, boosting performance on small image subset (~100 patients). |
| Jasmeet (Jazz) Bhatia | Multilayer Perceptron (MLP) & Perceptron | scikit-learn MLPClassifier, Perceptron | hidden_layer_sizes=(64,32), activation='relu', alpha=1e-4, learning_rate_init=1e-3, batch_size=64, early_stopping=True | scikit-learn Adam (for MLP), stochastic gradient descent (for Perceptron) | Captures nonlinear tabular relationships; performs strongly on both Diagnosis and Severity; consistent AUCs ~0.94+; perceptron baseline matches MLP closely | Requires careful tuning to avoid overfitting; small dataset leads to high variance; combined image set limited (only 63 matches) | Tabular-only MLP: Diagnosis acc 0.8645, AUC 0.9444; Severity acc 0.8718, AUC 0.9419. Perceptron: Diagnosis acc 0.8774, AUC 0.9462; Severity acc 0.8462, AUC 0.9441. Combined (MLP+PCA): Diagnosis acc 0.6154, AUC 0.9091; Severity acc 1.0000 |
| Oscar Trujillo| Logistic Regression (v2) | scikit-learn LogisticRegression | penalty='l2', solver='saga'/'lbfgs', multi_class='auto', max_iter=5000, random_state=42 | scikit-learn internal (saga/lbfgs) | Version-compatible preprocessing pipeline, handles both tabular and image data with PCA dimensionality reduction, robust preprocessing with median imputation and standardization | Linear model limitations for complex patterns, requires PCA for high-dimensional image features, performance depends on feature engineering quality | Tabular-only: Diagnosis accuracy ~0.86, AUC ~0.97; Severity accuracy ~0.87, AUC ~0.94. Combined (tabular+images with PCA): Diagnosis accuracy ~0.62, AUC ~0.91; Severity accuracy ~1.00 |
---

## L1 vs L2 Regularization Comparison

L1 (Lasso) and L2 (Ridge) regularization are techniques used to prevent overfitting in linear models like Logistic Regression by adding a penalty term to the loss function. They differ in how they penalize model coefficients, leading to different behaviors in feature selection and model interpretability.

### Key Differences

| Aspect                  | L1 Regularization (Lasso)                          | L2 Regularization (Ridge)                          |
|-------------------------|---------------------------------------------------|---------------------------------------------------|
| **Penalty Term**       | Adds absolute value of coefficients: λ∑|w_i|     | Adds squared value of coefficients: λ∑w_i²       |
| **Feature Selection**  | Encourages sparsity; can shrink coefficients to zero, effectively performing feature selection | Shrinks coefficients towards zero but rarely to exactly zero; retains all features |
| **Interpretability**   | Produces simpler models with fewer features; easier to interpret which features are important | All features contribute; less interpretable but more stable |
| **Robustness to Outliers** | Less robust; sensitive to outliers due to absolute values | More robust; squared terms reduce outlier impact |
| **Computational Cost** | Can be slower for large datasets; requires solvers like liblinear | Generally faster; compatible with more solvers like saga/lbfgs |
| **Use Cases**          | High-dimensional data with many irrelevant features; when feature selection is desired | When all features are potentially relevant; prevents multicollinearity issues |

### Application in Team Models

- **Yihan Shi (Logistic Regression with L1)**: Uses L1 regularization (penalty='l1', solver='liblinear') for feature selection in high-dimensional tabular data. This helps identify key features but may discard potentially useful ones, leading to models that are more interpretable but possibly less robust to noise.
- **Oscar Trujillo (Logistic Regression v2 with L2)**: Employs L2 regularization (penalty='l2', solver='saga'/'lbfgs') for stability in preprocessing pipelines. L2 provides smoother coefficient shrinkage, better handling multicollinearity, and is more suitable for combined tabular+image data where all features might contribute.

- **L1**: use when sparsity and feature selection are priorities (e.g., in datasets with many irrelevant features).
- **L2**: use for general regularization, especially in correlated features or when computational efficiency is key.
- Elastic Net (combination of L1 and L2) can be considered for a balance of both approaches as a future step.


