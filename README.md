# ml-team-5-project

This repository contains the machine learning pipeline for appendicitis prediction using ultrasound imaging and clinical data from Team 5. The project includes data preprocessing, feature engineering, and multiple machine learning model implementations.

##  Project Structure

### Data Preprocessing
1. **[`Python-Data-Preprocessing/data_reduction.ipynb`](Python-Data-Preprocessing/data_reduction.ipynb)**: Ultrasound preprocessing pipeline using CLAHE normalization, denoising, and multi-scale Difference-of-Gaussians (DoG) filtering. Produces both normalized grayscale and feature-enhanced versions of each ultrasound frame

2. **[`Python-Data-Preprocessing/data_cleaning_csv.ipynb`](Python-Data-Preprocessing/data_cleaning_csv.ipynb)**: Numerical and categorical data cleaning pipeline for 782 patient records with 58 clinical, laboratory, and ultrasound-derived features

3. **[`Python-Data-Preprocessing/ultrasound_features.ipynb`](Python-Data-Preprocessing/ultrasound_features.ipynb)**: Feature extraction pipeline that computes quantitative features (GLCM textures, histograms, statistical moments) from processed ultrasound images for ML model integration

4. **[`Rust-Data-Preprocessing/`](rust_data_processing.md)**:High-performance Rust implementation of the ultrasound preprocessing pipeline (optimized for local development, won't work in coursera lab environment)

### Machine Learning Models
The `independent_model_dev/` folder contains multiple model implementations by team members:

#### Individual Model Development
- **[`logistic_regression_yihan/logististic_regression_eval.ipynb`](independent_model_dev/logistic_regression_yihan/logististic_regression_eval.ipynb)**: Logistic regression evaluation with tabular data only and combined tabular+image features
- **[`logistic_regresssion_oscar/logistic_regressionV2_eval.ipynb`](independent_model_dev/logistic_regresssion_oscar/logistic_regressionV2_eval.ipynb)**: Logistic regression pipelines with preprocessing and optional image integration
- **[`mlp_jazz/mlp_eval.ipynb`](independent_model_dev/mlp_jazz/mlp_eval.ipynb)**: Multi-layer perceptron (MLP) models with comprehensive evaluation including confusion matrix visualization
- **[`svm_walter/svm_baseline.ipynb`](independent_model_dev/svm_walter/svm_baseline.ipynb)**: Support Vector Machine baseline implementation
- **[`Model Evaluation`](independent_model_dev/Model_Selection.md)**: Summary of model selection process

### Model Evaluation
The `model_evaluation/` folder contains comprehensive model comparison and evaluation notebooks:

- **[`model_evaluation/svm_model_eval.ipynb`](model_evaluation/svm_model_eval.ipynb)**: Comprehensive SVM model evaluation with hyperparameter tuning, cross-validation, and detailed performance analysis across multiple metrics

---

##  Quick Start

### Prerequisites
- Python 3.12+
- Jupyter Lab/Notebook
- Required packages: pandas, numpy, scikit-learn, opencv-python, matplotlib

### 1. Setup Environment
```bash
# Clone the repository
git clone https://github.com/yihan-dartmouth/ml-team-5-project.git
cd ml-team-5-project

# Install Python dependencies using UV (recommended)
# source dartmouth_lab_uv.env  # Load UV environment for Dartmouth Lab only
uv sync

# Alternative: Install from pyproject.toml
# pip install -e .

# Or install from requirements.txt
# pip install -r requirements.txt
```

### 2. Data Preparation
```bash
# Download and prepare ultrasound images (optional - for image-based models)
./download_and_extract.sh

# Alternative: Manual steps
# curl -L -o US_Pictures.zip "https://zenodo.org/records/7669442/files/US_Pictures.zip?download=1"
# unzip US_Pictures.zip
# mv US_Pictures Raw-Imageset

# Run preprocessing pipeline
cd Python-Data-Preprocessing
jupyter lab data_reduction.ipynb        # Process ultrasound images
jupyter lab data_cleaning_csv.ipynb     # Clean tabular data
jupyter lab ultrasound_features.ipynb   # Extract image features
```

### 3. Run Machine Learning Models
**If running in the dartmouth lab, you might need to shut down the kernels so only the current notebook is running**

```bash
# Navigate to model development folder
cd ../independent_model_dev

# Run any model notebook 
jupyter lab logistic_regression_yihan/logististic_regression_eval.ipynb
# or
jupyter lab mlp_jazz/mlp_eval.ipynb
# or
jupyter lab svm_walter/svm_baseline.ipynb

# For comprehensive model evaluation
cd ../model_evaluation
jupyter lab svm_model_eval.ipynb
```

---

##  Model Features

### Data Sources
- **Clinical Data**: 782 patient records with 58 features (demographics, lab results, clinical observations)
- **Ultrasound Images**: Processed ultrasound frames with feature extraction
- **Targets**: Binary classification for appendicitis diagnosis and severity assessment

### Implemented Models
- **Logistic Regression**: L1/L2 regularization, tabular-only and multimodal
- **Support Vector Machines**: RBF kernel with hyperparameter tuning
- **Multi-Layer Perceptrons**: Neural networks with dropout and early stopping


### Evaluation Metrics
- Accuracy, Precision, Recall, F1-Score
- ROC-AUC curves
- Confusion matrices with visualization
- Cross-validation results

---

##  Technical Details

### Image Processing Pipeline
- CLAHE (Contrast Limited Adaptive Histogram Equalization)
- Non-local means denoising
- Multi-scale Difference of Gaussians filtering
- Feature extraction and dimensionality reduction

### Data Preprocessing
- Missing value imputation (median for numeric, mode for categorical)
- Age-sex stratified imputation for clinical data
- One-hot encoding for categorical variables
- Standard scaling for numerical features

---
