# 🌿 PlantCare AI — Plant Disease Detection

> **Understand your plant. Detect disease earlier.**

PlantCare AI is a modern, high-performance, visually stunning AI SaaS application for early plant disease detection. The application is powered by an end-to-end, fundamental Multi-Layer Perceptron (MLP) built strictly from scratch using **NumPy** (Perceptron $z=Wx+b$, ReLU, Sigmoid, Tanh, Softmax, Forward/Backpropagation, Categorical Cross-Entropy Loss, Gradient Descent), packaged in a Streamlit web application.

---

## 🌟 Key Product Features

- **🔬 Leaf Image Analysis**: Drag-and-drop plant leaf image classification with immediate AI prediction.
- **📊 Top-3 Probabilities**: Transparent probability breakdown across candidate plant health conditions.
- **🛡️ Low Confidence Safeguard**: Automatic warning triggered if prediction confidence is below threshold (<40%) to handle out-of-domain images gracefully.
- **🌱 Structured Agricultural Insights**: Detailed overview, visual symptoms, organic treatments, and long-term prevention guidelines for each condition.
- **🧠 Interactive Neural Network Playground**:
  - **Perceptron Simulator**: Adjust $x_1, x_2$, weights, and bias to inspect pre-activation $z$ and post-activation output $a$ in real-time.
  - **Activation Functions Visualizer**: Interactive curves for Sigmoid, ReLU, Tanh, and Softmax.
  - **Forward & Backprop Flow**: Visual step-by-step mathematical flow diagram.
- **📈 Model Insights & Analytics**: Real-time evaluation metrics (Accuracy, Precision, Recall, F1-Score), training loss/accuracy curves, and styled confusion matrix.
- **📥 Diagnostic Summary Report Export**: Download plain-text analysis reports for field record-keeping.

---

## 🛠️ Technology Stack

- **Core Language**: Python 3.10+
- **Machine Learning Core**: Pure NumPy (`src/model.py`)
- **Image Preprocessing**: Pillow (PIL), NumPy (`src/preprocessing.py`)
- **Web SaaS Framework**: Streamlit with custom CSS (`app.py`, `src/utils.py`)
- **Metrics & Visualization**: Scikit-Learn, Matplotlib (`src/evaluation.py`)
- **Model Serialization**: Joblib (`models/plant_disease_model.pkl`)

---

## ⚙️ Core ML Pipeline Architecture

```text
Leaf Image -> RGB Conversion -> Resize (32x32) -> Normalization [0,1] -> Flatten (3072)
                                                                             ↓
Softmax (5 Output Classes) <- ReLU (64 Neurons) <- ReLU (128 Neurons) <- Input Layer (3072 Features)
```

---

## 📁 Repository Structure

```text
Deep_learing/
├── app.py                      # Main Streamlit SaaS application
├── train.py                    # Standalone CLI/script for model training & evaluation
├── config.py                   # Central settings, hyperparams & disease database
├── requirements.txt            # Python dependencies
├── README.md                   # Product README
├── .gitignore                  # Git ignore rules
│
├── src/
│   ├── __init__.py
│   ├── model.py                 # Pure-NumPy MLP (activations, forward, backward, loss)
│   ├── preprocessing.py         # Image validation, resize, normalization, feature extraction
│   ├── evaluation.py            # Metrics & confusion matrix utilities
│   ├── disease_info.py          # Plant disease metadata, symptoms, & organic treatments
│   └── utils.py                 # Custom CSS injector & summary download generator
│
├── data/
│   ├── dataset/                 # Class directories (Healthy, Tomato_Early_Blight, etc.)
│   └── sample_generator.py      # Helper to create starter dataset images out-of-the-box
│
├── models/
│   └── plant_disease_model.pkl  # Serialized trained model weights & metadata
│
├── outputs/
│   ├── metrics.json             # Serialized evaluation metrics
│   ├── training_metrics.png     # Loss & accuracy visual curves
│   └── confusion_matrix.png     # Heatmap visualization
│
└── tests/
    ├── test_model.py            # Unit tests for NumPy MLP math & gradient accuracy
    ├── test_preprocessing.py    # Unit tests for image pipeline
    └── test_app_logic.py        # Unit tests for disease database & evaluation
```

---

## 🚀 Local Setup & Installation

### 1. Clone & Set Up Environment
```bash
git clone https://github.com/your-username/plantcare-ai.git
cd plantcare-ai

# Create virtual environment
python -m venv venv
# Activate on Windows:
venv\Scripts\activate
# Activate on Linux/macOS:
source venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Generate Sample Dataset & Train Model
```bash
# Automatically populates data/dataset and trains models/plant_disease_model.pkl
python train.py --epochs 40 --lr 0.01 --batch_size 32
```

### 4. Launch Streamlit Application
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## 🧪 Running Automated Tests

Run `pytest` to execute unit tests across the ML model core, preprocessing, and disease knowledge base:
```bash
pytest tests/ -v
```

---

## 🌐 Deployment Instructions (Streamlit Community Cloud)

1. Push your repository to GitHub (ensure `requirements.txt`, `config.py`, `models/plant_disease_model.pkl`, and `outputs/` are included).
2. Log into [Streamlit Community Cloud](https://streamlit.io/cloud).
3. Click **New app**, select your repository, branch (`main`), and set Main file path to `app.py`.
4. Click **Deploy!**

---

## ⚠️ Agricultural Disclaimer

PlantCare AI predictions are generated using a fundamental Multi-Layer Perceptron (MLP) visual classification model for educational and preliminary visual scanning purposes. It is not intended to replace certified agronomist evaluation or laboratory foliage diagnosis.
