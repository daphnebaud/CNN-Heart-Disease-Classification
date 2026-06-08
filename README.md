# 🫀 Deep Learning for 12-Lead ECG Classification

An end-to-end PyTorch pipeline designed to classify cardiovascular anomalies directly from raw 12-lead Electrocardiogram (ECG) time-series signals. 

Unlike standard image classification, clinical physiological data features co-occurring conditions. This project tackles a complex **multi-label classification** problem to predict the simultaneous presence of multiple cardiac diseases.

## 📊 The Dataset
Trained on the [PTB-XL dataset](https://physionet.org/content/ptb-xl/1.0.3/), containing ~21,800 clinical 10-second 12-lead ECG records mapped to 5 diagnostic superclasses. 
*The data is heavily imbalanced and non-exclusive:*
- **NORM:** Normal (43.6%)
- **MI:** Myocardial Infarction (25.1%)
- **STTC:** ST/T Change (24.0%)
- **CD:** Conduction Disturbance (22.5%)
- **HYP:** Hypertrophy (12.2%)

## 🛠️ Architecture & Engineering
Built with a focus on robust clinical data handling and preventing data leakage:
- **Architecture:** Custom 1D Convolutional Neural Network (`nn.Conv1d`) tailored for multivariate time-series, utilizing Batch Normalization, Adaptive Pooling, and Dropout.
- **Handling Imbalance:** Implemented a weighted Binary Cross-Entropy loss (`BCEWithLogitsLoss`) with explicit `pos_weight` tensors to heavily penalize missing rare diseases.
- **Robust Evaluation:** Strict train/val/test stratification using official metadata folds to ensure zero patient overlap. L2 Regularization and Early Stopping were used to prevent overfitting.

## 📈 Results
Because patients often exhibit multiple conditions, the model was evaluated using multi-label specific metrics rather than simple subset accuracy:
- **Label-wise Accuracy:** **87.2%** (Hamming Loss: 0.1278)
- **Macro F1-Score:** **0.72** (Indicating strong, balanced performance across rare and common classes)

## 💻 Tech Stack
- **Deep Learning:** PyTorch (`torch`, `torch.nn`)
- **Data Engineering:** NumPy, Pandas, Scikit-learn (`MultiLabelBinarizer`)
- **Biomedical Signals:** `wfdb` (PhysioNet APIs)
- **Visualization:** Matplotlib, Seaborn

## 🚀 How to Run
1. Clone the repository.
2. Install dependencies: `pip install torch pandas numpy scikit-learn wfdb matplotlib seaborn`
3. Download the PTB-XL dataset from PhysioNet and update the `zip_path` in the notebook.
4. Run the notebook cell by cell.
