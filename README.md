<div align="center">

# Aquila-Optimized Brain Tumor Classification with Explainable AI

**From conference-accepted research to an interactive MRI classification web application**

![ICT4SD 2026](https://img.shields.io/badge/ICT4SD%202026-Accepted-2E7D32)
![Springer](https://img.shields.io/badge/Springer-LNNS-orange)
![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Web%20Application-000000?logo=flask&logoColor=white)
![XAI](https://img.shields.io/badge/XAI-Grad--CAM%2B%2B%20%7C%20LIME%20%7C%20SHAP-6D28D9)
![License](https://img.shields.io/badge/License-MIT-blue)

**EfficientNet-B0 + Aquila Optimizer · ConvNeXt-Tiny + Aquila Optimizer**

[Research & Publication](#research--publication) • [Results](#experimental-results) • [Explainable AI](#explainable-ai) • [Web Application](#web-application) • [Getting Started](#getting-started)

</div>

---

> 🎓 **Research Milestone**
>
> The collaborative research paper **"Optimization-Driven Multi-Class Brain Tumor Classification Using EfficientNet-B0 and Aquila Optimizer"** has been accepted for **Oral Presentation and Publication in Springer's Lecture Notes in Networks and Systems (LNNS)** at the **International Conference ICT4SD 2026, Goa, India**.

**Primary Research & Implementation:** Bhuvankumar A. Patri  
**Conference Paper:** Collaborative research (all co-authors listed in the publication section).

---

## 🧠 Project Overview

Brain tumor classification from MRI involves more than predicting a class label. Model performance, class-wise reliability, interpretability and practical usability are all important when developing AI systems for medical imaging research.

This project combines deep learning with the **Aquila Optimizer (AO)**, a metaheuristic optimization algorithm used to tune training hyperparameters.

The framework focuses on two complementary contributions:

- **Academic Research:** Aquila-optimized EfficientNet-B0, forming the foundation of the accepted ICT4SD 2026 conference paper.
- **Practical Implementation:** Aquila-optimized ConvNeXt-Tiny, integrated into an end-to-end Flask web application with Explainable AI (XAI).

| | Research Track | Application Track |
|:--|:--|:--|
| **Architecture** | EfficientNet-B0 | ConvNeXt-Tiny |
| **Optimization** | Aquila Optimizer | Aquila Optimizer |
| **Test Accuracy** | **99.47%** | **99.69%** |
| **MCC** | 0.9929 | 0.9959 |
| **mAP** | 0.9999 | 1.0000 |
| **Primary Contribution** | Conference-accepted research | End-to-end inference and explainability |
| **Implementation** | [Research Notebook](model_experiments/efficientnet-b0-ao.ipynb) | [Training Notebook](model_experiments/convnext-ao.ipynb) · [Flask Application](app1.py) |

> The accepted conference paper specifically covers the EfficientNet-B0 + AO research. The ConvNeXt model, Explainable AI integration and Flask application are separate extensions of the broader project.

---

## 🚀 Key Contributions

- Optimization-driven multi-class brain tumor classification using EfficientNet-B0 and ConvNeXt-Tiny.
- Hyperparameter optimization using the Aquila Optimizer.
- Test classification accuracy exceeding **99%** for both architectures.
- Achievement of a reported mAP of **1.0000** using ConvNeXt-Tiny + AO.
- Class-wise performance evaluation using recall, MCC, confusion matrices and classification reports.
- Integration of three complementary Explainable AI techniques: **Grad-CAM++, LIME and SHAP**.
- Development of an interactive Flask-based MRI classification dashboard.
- Automated PDF report generation.
- Reproducible preprocessing, training and evaluation workflows.

---

## Research & Publication

### 🎓 EfficientNet-B0 + Aquila Optimizer

This research investigates optimization-driven multi-class brain tumor classification using EfficientNet-B0 and Aquila-based hyperparameter tuning.

The model achieved **99.47% test accuracy**, an MCC of **0.9929** and an mAP of **0.9999**, with **100% recall for the No Tumor class** on the evaluated test set.

### Accepted Research Paper

**Optimization-Driven Multi-Class Brain Tumor Classification Using EfficientNet-B0 and Aquila Optimizer**

| Publication Details | Information |
|:--|:--|
| **Conference** | ICT4SD 2026 |
| **Location** | Goa, India |
| **Proceedings Series** | Springer Lecture Notes in Networks and Systems (LNNS) |
| **Presentation Type** | Oral Presentation |
| **Publication Status** | Accepted for Presentation and Publication |
| **Research Architecture** | EfficientNet-B0 + Aquila Optimizer |

### Authors

- Bhuvankumar A. Patri
- ChinmayKumar Guptha E. P.
- Rakshith B. G.
- Charan Arya K.
- Vidyadevi G. Biradar

**Research Implementation:** [`efficientnet-b0-ao.ipynb`](model_experiments/efficientnet-b0-ao.ipynb)

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[Brain Tumor MRI Dataset] --> B[Preprocessing and Data Augmentation]
    B --> C[Training and Validation Split]

    C --> D[EfficientNet-B0]
    C --> E[ConvNeXt-Tiny]

    D --> F[Aquila Hyperparameter Optimization]
    E --> G[Aquila Hyperparameter Optimization]

    F --> H[Model Training and Test Evaluation]
    G --> I[Model Training and Test Evaluation]

    H --> J[ICT4SD 2026 Research Track]

    I --> K[Trained ConvNeXt Model]
    K --> L[Flask Inference Application]

    L --> M[Predicted MRI Class]
    L --> N[Grad-CAM++, LIME and SHAP]

    M --> O[Results Dashboard and PDF Report]
    N --> O
```

The two models share a preprocessing and evaluation approach but serve different project objectives.

**Only ConvNeXt-Tiny + AO is used by the Flask application and Explainable AI pipeline.**

---

## 📂 Dataset

The experiments use the **Kaggle Brain Tumor MRI dataset**, containing **7,023 MRI images** across four classes.

| Class | Description |
|:--|:--|
| Glioma | MRI images labeled as glioma tumor |
| Meningioma | MRI images labeled as meningioma tumor |
| Pituitary | MRI images labeled as pituitary tumor |
| No Tumor | MRI images labeled as having no tumor |

### Dataset Summary

| Attribute | Value |
|:--|:--|
| Total MRI Images | 7,023 |
| Training Directory Images | 5,712 |
| Test Images | 1,311 |
| Classification Type | Multi-Class |
| Number of Classes | 4 |
| Model Input Resolution | 224 × 224 |

- Separate `Training/` and `Testing/` directories.
- Dataset loading through PyTorch's `ImageFolder`.
- Class labels automatically extracted from the directory structure.
- Designated test images used for final performance evaluation.

---

## 🔬 Methodology

### 1. Data Preprocessing & Augmentation

A consistent preprocessing approach was used across the two architectures.

| Training Transformations | Validation & Test Transformations |
|:--|:--|
| Resize to `224 × 224` | Resize to `224 × 224` |
| Random Horizontal Flip | No random augmentation |
| Random Rotation (`±20°`) | ImageNet normalization |
| Color Jitter (brightness and contrast) | |
| ImageNet normalization | |

### 2. Data Splitting

The stratified single-split approach uses:

- **80% Training**
- **20% Validation**
- Stratification using `train_test_split` to preserve class balance.
- Designated test set for final evaluation.

The respective notebooks contain the exact model-specific experimental settings.

### 3. Model Architectures

#### EfficientNet-B0

A computationally efficient convolutional neural network that balances network depth, width and input resolution.

Used as the primary architecture for the conference-accepted research.

#### ConvNeXt-Tiny

A modern convolutional neural network initialized with ImageNet-pretrained weights.

Used as the inference architecture for the Flask application and Explainable AI pipeline.

For both architectures:

- Classification heads adapted for four output classes.
- Dropout regularization incorporated into training.
- Hyperparameters optimized using the Aquila Optimizer.

### 4. Training Configuration

| Component | Configuration |
|:--|:--|
| Loss Function | `CrossEntropyLoss` |
| Training Optimizer | `AdamW` |
| Learning Rate Scheduler | `CosineAnnealingLR` |
| Mixed Precision Training | `torch.cuda.amp` |
| Batch Size | Approximately 26–32 (configuration-dependent) |
| Training Duration | Up to 20 epochs |
| Regularization | Dropout |
| Early Stopping | Enabled |

### 5. Aquila Optimizer (AO)

The Aquila Optimizer is a nature-inspired metaheuristic optimization algorithm based on the hunting behavior of Aquila eagles.

In this framework, AO is used for hyperparameter search, while AdamW performs gradient-based model weight updates during training.

#### Optimization Targets

- Learning Rate
- Dropout Probability
- Batch Size

#### Reported ConvNeXt + AO Configuration

| Hyperparameter | Optimized Value |
|:--|:--|
| Learning Rate | ~`1.33e-4` |
| Dropout Probability | ~`0.27` |
| Batch Size | ~`26` |

The respective research notebooks contain the model-specific optimization and training implementations.

### 6. Evaluation Metrics

| Metric | Purpose |
|:--|:--|
| Accuracy | Overall classification correctness |
| MCC | Balanced evaluation of classification performance |
| mAP | Precision-recall ranking performance across classes |
| Class-wise Recall | Ability to correctly identify actual samples of each class |
| Confusion Matrix | Analysis of correct and incorrect classifications |
| Classification Report | Class-wise precision, recall and F1-score |
| ROC-AUC | Ability to distinguish between classes across decision thresholds |

---

## Experimental Results

**Test Set: 1,311 MRI Images**

| Model | Optimization | Accuracy | MCC | mAP | Misclassifications |
|:--|:--|--:|--:|--:|--:|
| EfficientNet-B0 | Aquila | **99.47%** | 0.9929 | 0.9999 | 7 |
| ConvNeXt-Tiny | Aquila | **99.69%** | **0.9959** | **1.0000** | **4** |

### Performance Highlights

<div align="center">

| EfficientNet-B0 + AO | ConvNeXt-Tiny + AO |
|:---:|:---:|
| **99.47% Accuracy** | **99.69% Accuracy** |
| 1,304 / 1,311 Correct Predictions | 1,307 / 1,311 Correct Predictions |
| 100% No Tumor Class Recall | 100% Meningioma Class Recall |
| Conference-Accepted Research | Flask Application Inference Model |

</div>

### Key Observations

- Both architectures achieved test classification accuracy above 99%.
- ConvNeXt-Tiny + AO achieved fewer misclassifications and slightly higher aggregate evaluation metrics.
- EfficientNet-B0 + AO achieved **100% recall for the No Tumor class** on the evaluated test set.
- ConvNeXt-Tiny + AO achieved **100% recall for the Meningioma class** on the evaluated test set.
- ROC-AUC values were reported to be close to 1.0.
- Differences in class-wise performance highlight the importance of evaluation beyond overall accuracy.

### Why Class-wise Recall Matters

In medical image classification, recall is particularly important because false negatives may result in missed cases within a tumor class.

However, perfect recall for the No Tumor class does not establish that all tumor cases were detected.

Similarly, a reported mAP of 1.0000 represents a rounded ranking metric and does not imply perfect classification or calibrated prediction probabilities.

These results reflect performance on the evaluated dataset and should not be interpreted as evidence of clinical diagnostic reliability.

---

## Explainable AI

High classification accuracy alone does not explain why a model produces a particular prediction.

To complement model predictions, three Explainable AI techniques are integrated exclusively with the **ConvNeXt-Tiny + Aquila Optimizer** model.

| Method | Explanation |
|:--|:--|
| **Grad-CAM++** | Generates heatmaps highlighting image regions contributing to a class prediction. |
| **LIME** | Identifies influential local image regions or superpixels affecting a prediction. |
| **SHAP** | Estimates the contribution of image features to a model prediction. |

### Multi-Level Explainability Framework

```mermaid
flowchart TD
    A[Input MRI Image] --> B[ConvNeXt-Tiny + AO]
    B --> C[Predicted Class]
    B --> D[Grad-CAM++]
    B --> E[LIME]
    B --> F[SHAP]

    D --> G[Activation Heatmap]
    E --> H[Local Region Importance]
    F --> I[Feature Attribution]

    C --> J[Explainable Results Dashboard]
    G --> J
    H --> J
    I --> J
```

Together, these methods provide complementary ways to inspect the image features influencing model decisions.

The generated visualizations explain model behavior and do not establish clinically verified tumor boundaries.

---

## Web Application

### 🌐 ConvNeXt-Tiny + Aquila Optimizer | Flask + Explainable AI

The Flask application translates the trained deep learning model into an interactive research prototype for MRI classification.

Rather than limiting the project to experimental notebooks, the application allows users to upload MRI images, obtain classification results, inspect Explainable AI visualizations and generate PDF reports.

### Application Features

| Feature | Functionality |
|:--|:--|
| **User Authentication** | Login-based access to the application |
| **MRI Upload** | Upload MRI images through the web interface |
| **Real-Time Prediction** | Four-class MRI classification |
| **Explainable AI** | Grad-CAM++, LIME and SHAP visualizations |
| **Results Dashboard** | Presentation of model-generated predictions |
| **Clinical-Style Feedback** | Structured presentation of classification results |
| **PDF Report Generation** | Export results in a downloadable PDF report |

### Application Workflow

```mermaid
flowchart LR
    A[User Login] --> B[Upload MRI]
    B --> C[Image Preprocessing]
    C --> D[ConvNeXt + AO]
    D --> E[Predicted Class]
    D --> F[XAI Visualizations]
    E --> G[Results Dashboard]
    F --> G
    G --> H[PDF Report]
```

**Application Entry Point:** [`app1.py`](app1.py)

**Model Checkpoint:** `model/final_convnext_ao.pth`

The application uses the trained ConvNeXt model for inference. EfficientNet-B0 is maintained as the separate academic research implementation.

---

## 🛠️ Technology Stack

| Category | Technologies |
|:--|:--|
| Programming Language | Python |
| Deep Learning | PyTorch |
| Model Architectures | EfficientNet-B0, ConvNeXt-Tiny |
| Hyperparameter Optimization | Aquila Optimizer |
| Training Optimization | AdamW |
| Explainable AI | Grad-CAM++, LIME, SHAP |
| Web Framework | Flask |
| Frontend | HTML, CSS, JavaScript |
| Experimentation | Jupyter Notebook |
| Evaluation | Scikit-learn |
| Hardware Acceleration | CUDA |

---

## 📁 Repository Structure

```text
brain-tumor-classification-xai/
│
├── model_experiments/
│   ├── efficientnet-b0-ao.ipynb
│   └── convnext-ao.ipynb
│
├── static/
├── templates/
├── utils/
│
├── app1.py
├── evaluate_dataset.py
├── generate_train_features.py
├── results_train.csv
├── results_test.csv
│
├── requirements.txt
├── runtime.txt
├── Procfile
├── .gitignore
├── LICENSE
└── README.md
```

### Repository Components

| File / Directory | Description |
|:--|:--|
| `efficientnet-b0-ao.ipynb` | Conference research implementation |
| `convnext-ao.ipynb` | ConvNeXt training and optimization |
| `static/` | Web application assets |
| `templates/` | Web application interface |
| `utils/` | Supporting application utilities |
| `app1.py` | Flask application entry point |
| `evaluate_dataset.py` | Dataset and model evaluation |
| `generate_train_features.py` | Training feature generation |
| `results_train.csv` | Stored training-related results |
| `results_test.csv` | Stored test-related results |
| `requirements.txt` | Python dependencies |
| `runtime.txt` | Python runtime configuration |
| `Procfile` | Application deployment configuration |

The trained ConvNeXt checkpoint is loaded or downloaded at runtime. Application-generated files, including local user databases, are not intended to be committed to the public repository.

---

## Getting Started

### Prerequisites

- Python 3.10
- pip
- Git
- CUDA-enabled PyTorch environment recommended for GPU-accelerated processing.

### 1. Clone the Repository

```bash
git clone https://github.com/bhuvan-patri/brain-tumor-classification-xai.git
```

### 2. Navigate to the Project

```bash
cd brain-tumor-classification-xai
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Flask Application

```bash
python app1.py
```

### 5. Open the Application

Visit:

```text
http://127.0.0.1:5000
```

The application is designed to load or download the trained ConvNeXt checkpoint at runtime.

To reproduce the training experiments, use the corresponding Jupyter notebooks under `model_experiments/` with the original dataset directory structure.

---

## 🔁 Reproducibility

The project maintains separate research and application implementations to support reproducibility.

### EfficientNet-B0 Research

Open:

```text
model_experiments/efficientnet-b0-ao.ipynb
```

This notebook contains the EfficientNet-B0 training and Aquila-based optimization implementation.

### ConvNeXt-Tiny Research

Open:

```text
model_experiments/convnext-ao.ipynb
```

This notebook contains the ConvNeXt training and optimization implementation associated with the inference model.

### Flask Application

Run:

```bash
python app1.py
```

The application performs inference using the trained ConvNeXt model without requiring EfficientNet-B0 training.

---

## 📌 Limitations

- Reported performance is specific to the evaluated Kaggle dataset.
- External clinical validation has not been established.
- High test accuracy does not guarantee generalization to independent hospital datasets.
- Explainable AI visualizations describe model behavior rather than medically verified tumor boundaries.
- The reported results do not independently establish the performance improvement attributable to the Aquila Optimizer.

---

## 🔭 Future Work

- Model quantization and lightweight inference optimization.
- GPU-enabled scalable cloud deployment using Docker and containerized infrastructure.
- External validation using independent hospital datasets.
- Patient-level evaluation to assess generalization.
- Multi-modal learning with additional imaging modalities and patient metadata.
- Quantitative evaluation of Explainable AI techniques through clinician-centered studies.

---

## 🏁 Conclusion

This project brings together academic research, optimization-driven deep learning and practical AI application development for multi-class brain tumor classification.

The **EfficientNet-B0 + Aquila Optimizer** framework represents the conference-accepted research contribution, while **ConvNeXt-Tiny + Aquila Optimizer** extends the project into an interactive Flask application with integrated Explainable AI.

With reported test accuracies of **99.47% and 99.69%**, respectively, the two architectures demonstrate promising performance on the evaluated dataset.

Beyond classification, the project emphasizes model interpretability, reproducibility and the practical integration of trained deep learning models into a usable web application.

---

## 📚 Citation

If you use the EfficientNet-B0 research in your work, please cite the following collaborative paper.

```bibtex
@inproceedings{patri2026efficientnet,
  title={Optimization-Driven Multi-Class Brain Tumor Classification Using EfficientNet-B0 and Aquila Optimizer},
  author={Bhuvankumar A. Patri and ChinmayKumar Guptha E. P. and Rakshith B. G. and Charan Arya K. and Vidyadevi G. Biradar},
  booktitle={ICT4SD 2026},
  publisher={Springer LNNS},
  year={2026},
  note={Accepted for publication}
}
```

*This citation reflects the accepted publication status. Final proceedings details can be added when available.*

---

## ⚠️ Medical Disclaimer

This project is intended exclusively for **research and educational purposes**.

The application is not a clinically validated medical diagnostic system. Its predictions, visual explanations and generated PDF reports must not be used as substitutes for professional medical assessment, diagnosis or treatment.

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

<div align="center">

### Research · Optimization · Explainability · Application

**Developed by Bhuvankumar A. Patri**

If you find this project useful for research or academic purposes, consider starring the repository and citing the research.

⭐

</div>
