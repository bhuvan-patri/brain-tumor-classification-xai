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

[Getting started](#getting-started) • [Example output](#example-output) • [Research and publication](#research-and-publication) • [Results](#experimental-results) • [Explainable AI](#explainable-ai) • [Web application](#web-application)

</div>

---

**Check the saved predictions** with [`python verify_results.py`](verify_results.py) using only Python. The [Flask dashboard](#getting-started) can also display the reports without model weights. Analyzing a new image requires a trained ConvNeXt checkpoint.

> 🎓 **Research Milestone**
>
> The collaborative research paper **"Optimization-Driven Multi-Class Brain Tumor Classification Using EfficientNet-B0 and Aquila Optimizer"** has been accepted for **Oral Presentation and Publication in Springer's Lecture Notes in Networks and Systems (LNNS)** at the **International Conference ICT4SD 2026, Goa, India**.

Bhuvankumar A. Patri led the research and implementation. The [publication section](#research-and-publication) lists all co-authors of the conference paper.

---

## 🧠 Project Overview

Brain tumor classification from MRI involves more than predicting a class label. Model performance, class-wise reliability, interpretability and practical usability are all important when developing AI systems for medical imaging research.

This project combines deep learning with the **Aquila Optimizer (AO)**, a metaheuristic optimization algorithm used to tune training hyperparameters.

The project has two parts.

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
| **Implementation** | [Research Notebook](model_experiments/efficientnet-b0-aq.ipynb) | [Training Notebook](model_experiments/convnext-aq.ipynb) · [Flask Application](app1.py) |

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

## Research and Publication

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

[Open the EfficientNet-B0 research notebook](model_experiments/efficientnet-b0-aq.ipynb)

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

The notebooks split the 5,712 images in the training directory into two groups.

- **80% Training**
- **20% Validation**

The split uses `train_test_split` with stratification to preserve class balance. The 1,311 test images stay separate for final evaluation.

The respective notebooks contain the exact model-specific experimental settings.

### 3. Model Architectures

#### EfficientNet-B0

A computationally efficient convolutional neural network that balances network depth, width and input resolution.

Used as the primary architecture for the conference-accepted research.

#### ConvNeXt-Tiny

A modern convolutional neural network initialized with ImageNet-pretrained weights.

Used as the inference architecture for the Flask application and Explainable AI pipeline.

Both architectures use the following settings.

- Classification heads adapted for four output classes.
- Dropout regularization incorporated into training.
- Hyperparameters optimized using the Aquila Optimizer.

### 4. Training Configuration

| Component | Configuration |
|:--|:--|
| Loss Function | `CrossEntropyLoss` |
| Training Optimizer | `AdamW` |
| Learning Rate Scheduler | `CosineAnnealingLR` |
| Mixed Precision Training | `torch.amp` with CUDA |
| Batch Size | 16 for EfficientNet-B0 and 26 for ConvNeXt-Tiny |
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

#### Optimized settings from the saved notebook runs

| Hyperparameter | [EfficientNet-B0](model_experiments/efficientnet-b0-aq.ipynb) | [ConvNeXt-Tiny](model_experiments/convnext-aq.ipynb) |
|:--|--:|--:|
| Learning rate | `3.4253e-4` | `1.3320e-4` |
| Dropout probability | 0.1852 | 0.2694 |
| Batch size | 16 | 26 |

Learning rates and dropout probabilities are rounded. Each notebook prints its full settings under `FINAL OUTPUT`.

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

**Test set of 1,311 MRI images**

| Model | Optimization | Accuracy | MCC | mAP | Misclassifications |
|:--|:--|--:|--:|--:|--:|
| EfficientNet-B0 | Aquila | **99.47%** | 0.9929 | 0.9999 | 7 |
| ConvNeXt-Tiny | Aquila | **99.69%** | **0.9959** | **1.0000** | **4** |

### Example output

The [saved ConvNeXt predictions](results_test.csv) include both correct and incorrect classifications. For example, the model assigned 96.59% confidence to the wrong class for `Te-gl_0259.jpg`.

| Test image | Dataset label | Predicted label | Model confidence |
|:--|:--|:--|--:|
| `Te-glTr_0003.jpg` | Glioma | Glioma | 99.97% |
| `Te-gl_0259.jpg` | Glioma | Meningioma | 96.59% |
| `Te-no_0104.jpg` | No Tumor | Glioma | 73.10% |

![ConvNeXt test confusion matrix. Four errors include one glioma predicted as meningioma, one no-tumor image predicted as glioma and two pituitary cases predicted as meningioma.](static/confusion_matrix_test.png)

Rows show dataset labels and columns show predictions. The four diagonal cells add up to 1,307 correct predictions.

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

With the trained checkpoint installed, users can upload a research image, inspect the predicted class and explanation maps, and generate a PDF report.

### Application Features

| Feature | Functionality |
|:--|:--|
| **User Authentication** | Login-based access to the application |
| **MRI Upload** | Upload MRI images through the web interface |
| **Prediction** | Four-class MRI classification |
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

The Flask entry point [`app1.py`](app1.py) looks for `model/final_convnext_aq.pth` on the first image upload.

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
| Compute | CPU for the Flask app, optional CUDA for notebook training |

---

## Repository contents

| File or directory | Purpose |
|:--|:--|
| [`efficientnet-b0-aq.ipynb`](model_experiments/efficientnet-b0-aq.ipynb) | EfficientNet-B0 research reported in the conference paper |
| [`convnext-aq.ipynb`](model_experiments/convnext-aq.ipynb) | ConvNeXt training, evaluation and checkpoint export |
| [`app1.py`](app1.py) | Local Flask dashboard and PDF reports |
| [`utils/explainers1.py`](utils/explainers1.py) | Grad-CAM++, LIME and SHAP implementations |
| [`templates/`](templates/) and [`static/`](static/) | Dashboard pages, styles and confusion matrices |
| [`results_train.csv`](results_train.csv) and [`results_test.csv`](results_test.csv) | Saved ConvNeXt predictions for the two dataset splits |
| [`verify_results.py`](verify_results.py) | Recalculate test accuracy from the saved predictions |
| [`evaluate_dataset.py`](evaluate_dataset.py) and [`generate_train_features.py`](generate_train_features.py) | Offline evaluation utilities that require local dataset paths and weights |
| [`requirements.txt`](requirements.txt) | Dependencies for the local CPU application |

---

## Getting Started

### 1. Get the source

Download and extract the source ZIP, or use Git to clone the repository.

```bash
git clone https://github.com/bhuvan-patri/brain-tumor-classification-xai.git
cd brain-tumor-classification-xai
```

### 2. Check the saved results

From the project folder, run this command with Python 3.10. It reads `results_test.csv` using only the standard library. No GPU, trained weights or dataset download is required.

```bash
python verify_results.py
```

The included test set gives the following output.

```text
Correct predictions   1,307 / 1,311
Test accuracy         99.69%
Misclassifications    4
  Glioma -> Meningioma   1
  No Tumor -> Glioma   1
  Pituitary -> Meningioma   2
```

This checks the arithmetic behind the [example output](#example-output). It does not run inference or retrain the model.

### 3. Run the local dashboard

Use **Python 3.10** with pip. The pinned PyTorch packages use the CPU. Keep this research prototype on your own computer and use only non-identifying research images.

**Windows PowerShell**

```powershell
py -3.10 -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m flask --app app1 run --host 127.0.0.1 --port 5000
```

**Linux**

```bash
python3.10 -m venv venv
venv/bin/python -m pip install -r requirements.txt
venv/bin/python -m flask --app app1 run --host 127.0.0.1 --port 5000
```

Open [the local dashboard](http://127.0.0.1:5000/), choose **Register**, create a local account and sign in. **Train Report** and **Test Report** show the saved results without loading a model. The [health endpoint](http://127.0.0.1:5000/health) returns `{"ok":true}` when the server is running. It does not check the weights.

To check the installation, stop the server with Ctrl+C and run the [automated tests](tests/test_release.py) from the project folder. These tests use a temporary database and simulate an unavailable checkpoint.

| Platform | Test command |
|:--|:--|
| Windows PowerShell | `.\venv\Scripts\python.exe -m unittest discover -s tests -v` |
| Linux | `venv/bin/python -m unittest discover -s tests -v` |

### 4. Analyze a new image

The source download excludes model weights and MRI images. For inference, create a `model` folder next to `app1.py` and put a trusted ConvNeXt state dictionary at **`model/final_convnext_aq.pth`**. The [ConvNeXt notebook](model_experiments/convnext-aq.ipynb) exports this file.

If the file is missing, the app tries Google Drive on the first upload. If the download fails, the dashboard shows the required path. Place the file there and retry. The [EfficientNet-B0 notebook](model_experiments/efficientnet-b0-aq.ipynb) produces a different model.

With the server running, select **Choose File**, pick a de-identified PNG or JPEG and select **Upload & Analyze**. Explanation maps can take several minutes on CPU. Once the analysis finishes, inspect the dashboard and download the PDF report.

---

## Reproducing the training experiments

Both notebooks use KaggleHub to load `bhuvankumarapatri/brain-tumor` with `Training/` and `Testing/` directories. Run them in a separate Kaggle notebook environment with dataset access and a GPU for training. The final export cells use `/kaggle/working`.

- [EfficientNet-B0](model_experiments/efficientnet-b0-aq.ipynb) includes the `efficientnet-pytorch` installation cell and saves `final_effnet_aq.pth`.
- [ConvNeXt-Tiny](model_experiments/convnext-aq.ipynb) saves `final_convnext_aq.pth`. Copy that file to the local app's `model/` folder to use your trained weights.

The reported scores belong to the saved experimental runs. Retraining can produce different results.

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
