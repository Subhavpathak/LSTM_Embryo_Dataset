# 🧫 Human Embryo Time-Lapse Classification using LSTM

This repository implements a sequence-based Deep Learning pipeline to classify developmental phases of human embryos from time-lapse imagery. Because embryonic development is an inherently temporal and chronological process, this project leverages an LSTM (Long Short-Term Memory) architecture to capture morphological transitions over time, resulting in more robust predictions compared to single-frame classification approaches.

## ✨ Key Features

- **Sequence-Based Temporal Modeling:** Uses sliding windows of 10 consecutive frames to provide temporal context, allowing the model to learn visual transition patterns between developmental stages.
- **Hybrid Custom Loss Function:** Combines **Weighted Cross-Entropy** (to handle severe dataset class imbalance) with a novel **Ordinal Phase Distance Penalty**. The ordinal penalty ensures the model respects the strict biological chronological order of embryo development (e.g., heavily penalizing a prediction of a late-stage blastocyst when the embryo is actually at a 2-cell stage).
- **High-Speed Training:** Utilizes a frozen MobileNetV2 pre-trained backbone to extract 1280-dimensional feature vectors as a one-time pre-processing step. This allows the LSTM to train rapidly entirely in memory.
- **Robust Data Pipeline:** Implements video-wise Train/Val/Test splitting to prevent data leakage (ensuring frames from the same embryo do not cross splits) and uses a `WeightedRandomSampler` to actively oversample minority classes.

## 🧬 Biological Phases (16 Classes)

The model predicts 16 distinct developmental phases in biological chronological order:

1. `tPB2` - Second polar body extrusion
2. `tPNa` - Pronuclei appearance
3. `tPNf` - Pronuclei fading
4. `t2` - 2-cell
5. `t3` - 3-cell
6. `t4` - 4-cell
7. `t5` - 5-cell
8. `t6` - 6-cell
9. `t7` - 7-cell
10. `t8` - 8-cell
11. `t9+` - 9+ cells
12. `tM` - Morula
13. `tSB` - Start of blastulation
14. `tB` - Blastocyst
15. `tEB` - Expanded blastocyst
16. `tHB` - Hatching blastocyst

## 🏗️ Architecture Overview

```text
Input Frames (224x224 RGB)
       │
       ▼
[ Frozen MobileNetV2 Feature Extractor ]
       │
       ▼
Sequence of 1280-d Feature Vectors (Seq Len = 10)
       │
       ▼
[ 3-Layer LSTM (Hidden Dim = 256, Dropout = 0.3) ]
       │
       ▼
Last Time-Step Hidden State
       │
       ▼
[ Linear Classifier ] ──> 16 Phase Logits
```

## 🛠️ Setup & Requirements

**Prerequisites:**
- Python 3.8+
- PyTorch & Torchvision
- Pandas, NumPy, Scikit-learn
- Matplotlib, Seaborn, PIL

**Installation:**
```bash
pip install torch torchvision pandas numpy scikit-learn matplotlib seaborn torchsummary
```

**Dataset:**
The project uses the [Human Embryo Dataset](https://www.kaggle.com/datasets/abhishekbuddiga06/embryo-dataset). Download the dataset and update the `IMAGE_DIR` and `ANNOT_DIR` variables in the configuration section of the code.

## 🚀 Usage

The entire pipeline is contained within the `embryo_lstm_classification.ipynb` Jupyter Notebook. 

To run the pipeline:
1. Open the notebook in Jupyter Notebook, JupyterLab, or Google Colab/Kaggle.
2. Update the path configuration in the second cell to point to your local or mounted dataset directories.
3. Run the notebook sequentially:
   - **Step 1:** Data parsing, annotation mapping, and building frame-level datasets.
   - **Step 2:** CNN Feature Extraction (this step processes all images and caches features in memory; it may take a few minutes).
   - **Step 3-4:** Sequence generation, video-wise splitting, and PyTorch DataLoader creation.
   - **Step 5-6:** Model initialization and Custom Loss definition.
   - **Step 7:** Model training with Early Stopping, followed by evaluation.

## 📊 Evaluation Metrics

The model's performance is continuously monitored and evaluated using:
- **Overall Accuracy and Loss Tracking** over epochs.
- **Detailed Classification Report** (Precision, Recall, F1-Score per developmental phase).
- **Confusion Matrix** to visually verify predictions. A successful training run will show a strong diagonal, and any misclassifications should be tightly clustered adjacent to the diagonal (indicating errors only between neighboring developmental stages, successfully enforced by the Ordinal Loss).
