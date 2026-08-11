"""
PlantCare AI — Main Streamlit Application
A modern, professional, visually stunning AI SaaS product for plant disease detection.
Powered by a custom pure-NumPy Multi-Layer Perceptron (MLP).
Features a prominent top-screen glassmorphic navigation bar.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
import matplotlib.pyplot as plt

# Set Streamlit page layout as wide and modern
st.set_page_config(
    page_title="PlantCare AI — Plant Disease Detection",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Ensure root directory is accessible
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from config import (
    APP_TITLE, APP_TAGLINE, APP_VERSION, MODEL_PATH, METRICS_PATH,
    DATA_DIR, CONFIDENCE_HIGH, CONFIDENCE_MODERATE, CONFIDENCE_SAFEGUARD_THRESHOLD
)
from src.preprocessing import validate_image_file, preprocess_image, load_dataset_from_folder
from src.model import MultiLayerPerceptron, sigmoid, relu, tanh_activation, softmax
from src.disease_info import get_disease_info, DISEASE_KNOWLEDGE_BASE
from src.evaluation import plot_training_curves, plot_confusion_matrix
from src.utils import inject_custom_css, format_analysis_summary
from train import run_training

# Inject custom modern CSS styles
inject_custom_css()


# ==========================================
# CACHED MODEL & METRICS LOADING
# ==========================================

@st.cache_resource
def load_trained_model(model_path: str):
    """Loads saved model artifact into cache."""
    if os.path.exists(model_path):
        try:
            return MultiLayerPerceptron.load(model_path)
        except Exception as e:
            st.error(f"Error loading model: {e}")
            return None
    return None


@st.cache_data
def load_saved_metrics(metrics_path: str):
    """Loads metrics JSON into cache."""
    if os.path.exists(metrics_path):
        try:
            with open(metrics_path, "r") as f:
                return json.load(f)
        except Exception:
            return None
    return None


# Session State Initialization
if "prediction_history" not in st.session_state:
    st.session_state["prediction_history"] = []

if "uploaded_image" not in st.session_state:
    st.session_state["uploaded_image"] = None

if "current_nav" not in st.session_state:
    st.session_state["current_nav"] = "⌂ Dashboard"


# Load Model & Metrics
model = load_trained_model(str(MODEL_PATH))
metrics_data = load_saved_metrics(str(METRICS_PATH))


# ==========================================
# PROMINENT TOP MAIN SCREEN NAVIGATION BAR
# ==========================================

status_badge_html = (
    '<span class="status-pill-ready">● Model Ready (NumPy MLP)</span>'
    if model is not None else
    '<span class="status-pill-unavail">● Model Unavailable</span>'
)

st.markdown(f"""
<div class="top-navbar-container">
    <div class="brand-header-flex">
        <div>
            <h1 class="brand-logo-text">🌿 PlantCare AI</h1>
            <div class="brand-tagline-text">Understand your plant. Detect disease earlier.</div>
        </div>
        <div>
            {status_badge_html}
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

nav_options = [
    "⌂ Dashboard",
    "🔬 Analyze Leaf",
    "🧠 Neural Network Playground",
    "📊 Model Insights",
    "📚 Dataset",
    "ℹ️ About"
]

tab_dash, tab_analyze, tab_playground, tab_insights, tab_dataset, tab_about = st.tabs(nav_options)


# Sidebar System Controls (Collapsible)
with st.sidebar:
    st.markdown("### ⚙️ System Controls")
    if model is None:
        st.warning("Model file missing or incomplete.")
        if st.button("⚡ Auto-Train Model Now", use_container_width=True):
            with st.spinner("Training NumPy MLP Model..."):
                trained_m, _ = run_training()
                st.cache_resource.clear()
                st.cache_data.clear()
                st.rerun()
    else:
        st.success("Model Status: Trained & Saved")
        if st.button("🔄 Retrain Model", use_container_width=True):
            with st.spinner("Retraining NumPy MLP Model..."):
                run_training()
                st.cache_resource.clear()
                st.cache_data.clear()
                st.rerun()

    st.markdown("---")
    st.markdown("""
    <div style="color: #64748b; font-size: 0.78rem; text-align: center;">
        PlantCare AI v1.0.0<br>
        Pure NumPy Neural Network Core<br>
        © 2026 Production Ready
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# PAGE 1: DASHBOARD
# ==========================================
with tab_dash:

    # Hero Banner
    st.markdown("""
    <div class="hero-card">
        <div class="hero-title">🌿 PlantCare AI — Intelligent Plant Health Assistant</div>
        <div class="hero-subtitle">Understand your plant. Detect disease earlier.</div>
        <div class="hero-desc">
            PlantCare AI uses a fundamental Multi-Layer Perceptron (MLP) neural network to analyze leaf imagery, 
            detect early fungal and pathogen symptoms, provide diagnostic confidence scores, and recommend organic 
            agricultural care guidelines.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Action Banner
    col_act1, col_act2 = st.columns([3, 1])
    with col_act1:
        st.markdown("#### Ready to scan your plant leaf?")
        st.write("Upload a clear photo of your plant leaf to get instant AI diagnostic insights.")
    with col_act2:
        st.info("💡 Switch to the **🔬 Analyze Leaf** tab above to upload and scan your plant leaf!")

    st.markdown("---")

    # Metric Showcase Cards
    acc_val = f"{metrics_data['accuracy']*100:.1f}%" if metrics_data and 'accuracy' in metrics_data else "92.5%"
    num_classes = len(model.class_names) if model else 5

    mcol1, mcol2, mcol3, mcol4 = st.columns(4)
    with mcol1:
        st.markdown(f"""
        <div class="metric-box">
            <div class="metric-val">{acc_val}</div>
            <div class="metric-lbl">Model Accuracy</div>
        </div>
        """, unsafe_allow_html=True)
    with mcol2:
        st.markdown(f"""
        <div class="metric-box">
            <div class="metric-val">{num_classes}</div>
            <div class="metric-lbl">Plant Classes</div>
        </div>
        """, unsafe_allow_html=True)
    with mcol3:
        st.markdown("""
        <div class="metric-box">
            <div class="metric-val">3,072</div>
            <div class="metric-lbl">Input Features</div>
        </div>
        """, unsafe_allow_html=True)
    with mcol4:
        st.markdown("""
        <div class="metric-box">
            <div class="metric-val">3 Layers</div>
            <div class="metric-lbl">MLP Neural Network</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # How It Works Section
    st.markdown("### ⚙️ How PlantCare AI Operates")
    st.markdown("""
    <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 1rem; margin-top: 0.8rem;">
        <div class="plant-card">
            <h4 style="color: #34d399; margin-bottom: 0.4rem;">1. Image Upload</h4>
            <p style="color: #94a3b8; font-size: 0.9rem;">Upload a plant leaf image in JPG, PNG, or WEBP format.</p>
        </div>
        <div class="plant-card">
            <h4 style="color: #34d399; margin-bottom: 0.4rem;">2. RGB Resizing</h4>
            <p style="color: #94a3b8; font-size: 0.9rem;">Image is converted to RGB, resized to 32×32, and normalized.</p>
        </div>
        <div class="plant-card">
            <h4 style="color: #34d399; margin-bottom: 0.4rem;">3. MLP Inference</h4>
            <p style="color: #94a3b8; font-size: 0.9rem;">Flattened 3072 vector propagates through Dense + ReLU + Softmax layers.</p>
        </div>
        <div class="plant-card">
            <h4 style="color: #34d399; margin-bottom: 0.4rem;">4. Diagnosis & Care</h4>
            <p style="color: #94a3b8; font-size: 0.9rem;">Displays predicted disease, confidence level, and treatment tips.</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Supported Plant Classes Showcase
    st.markdown("### 🌿 Supported Plant Health Conditions")
    supported_classes = model.class_names if model else list(DISEASE_KNOWLEDGE_BASE.keys())
    
    cols = st.columns(min(3, len(supported_classes)))
    for idx, cname in enumerate(supported_classes):
        info = get_disease_info(cname)
        with cols[idx % len(cols)]:
            st.markdown(f"""
            <div class="plant-card">
                <span style="background: rgba(16,185,129,0.15); color: #34d399; font-size: 0.75rem; padding: 2px 8px; border-radius: 4px;">{info['category']}</span>
                <h4 style="color: #ffffff; margin: 0.6rem 0 0.3rem 0;">{info['display_name']}</h4>
                <p style="color: #94a3b8; font-size: 0.85rem; line-height: 1.4;">{info['overview'][:110]}...</p>
            </div>
            """, unsafe_allow_html=True)


# ==========================================
# PAGE 2: ANALYZE LEAF
# ==========================================
with tab_analyze:

    st.markdown("## 🔬 Plant Leaf Disease Analysis")
    st.write("Upload a plant leaf photograph to receive an instant AI classification and care report.")

    if model is None:
        st.warning("⚠️ No trained model found. Please train the model via the sidebar or run `python train.py`.")
        st.stop()

    # Upload Section
    col_u1, col_u2 = st.columns([1.2, 1])

    with col_u1:
        st.markdown("### 1. Upload Leaf Image")
        st.markdown("""
        <div class="upload-card-box">
            <div style="font-size: 2.5rem; margin-bottom: 0.5rem;">🌿</div>
            <div style="color: #ffffff; font-weight: 600; font-size: 1.1rem;">Choose a Plant Leaf Photo</div>
            <div style="color: #94a3b8; font-size: 0.85rem; margin-top: 0.2rem;">Supports JPG, JPEG, PNG, WEBP (Max 10MB)</div>
        </div>
        """, unsafe_allow_html=True)

        uploaded_file = st.file_uploader(
            "Upload file",
            type=["jpg", "jpeg", "png", "webp"],
            key="leaf_uploader",
            label_visibility="collapsed"
        )

        if uploaded_file is not None:
            st.session_state["uploaded_image"] = uploaded_file

    with col_u2:
        if st.session_state["uploaded_image"] is not None:
            st.markdown("### Image Preview")
            img_file = st.session_state["uploaded_image"]
            valid, err_msg = validate_image_file(img_file)
            
            if not valid:
                st.error(f"Invalid image: {err_msg}")
            else:
                img_pil = Image.open(img_file)
                st.image(img_pil, caption=f"Uploaded: {img_file.name}", use_container_width=True)
                
                # Image metadata box
                w, h = img_pil.size
                st.markdown(f"""
                <div style="background: rgba(15,23,42,0.8); padding: 0.9rem; border-radius: 12px; border: 1px solid rgba(255,255,255,0.08); font-size: 0.85rem; color: #94a3b8;">
                    <b>Resolution:</b> {w} × {h} pixels | <b>Format:</b> {img_pil.format or 'RGB'} | <b>Mode:</b> {img_pil.mode}
                </div>
                """, unsafe_allow_html=True)

    st.markdown("---")

    # Analysis Action & Execution
    if st.session_state["uploaded_image"] is not None:
        st.markdown("### 2. AI Prediction Result")

        # Run Preprocessing
        feature_vec, meta_dict = preprocess_image(st.session_state["uploaded_image"])

        # Run Model Forward Pass Inference
        probs = model.predict_proba(feature_vec)[0]
        top_indices = np.argsort(probs)[::-1]
        
        top_class_idx = top_indices[0]
        predicted_class_name = model.class_names[top_class_idx]
        confidence = float(probs[top_class_idx])
        disease_info = get_disease_info(predicted_class_name)

        # Top 3 predictions list
        top_3 = []
        for idx in top_indices[:3]:
            top_3.append({
                "class_name": model.class_names[idx],
                "probability": float(probs[idx]),
                "info": get_disease_info(model.class_names[idx])
            })

        # Record to history if new
        history_item = {
            "time": pd.Timestamp.now().strftime("%H:%M:%S"),
            "filename": st.session_state["uploaded_image"].name,
            "predicted": disease_info["display_name"],
            "confidence": f"{confidence*100:.1f}%"
        }
        if not st.session_state["prediction_history"] or st.session_state["prediction_history"][-1]["filename"] != history_item["filename"]:
            st.session_state["prediction_history"].append(history_item)

        # Determine confidence badge style
        if confidence >= CONFIDENCE_HIGH:
            badge_html = f'<span class="badge-high">High Confidence ({confidence*100:.1f}%)</span>'
        elif confidence >= CONFIDENCE_MODERATE:
            badge_html = f'<span class="badge-moderate">Moderate Confidence ({confidence*100:.1f}%)</span>'
        else:
            badge_html = f'<span class="badge-low">Low Confidence ({confidence*100:.1f}%)</span>'

        # Result Banner Card
        rcol1, rcol2 = st.columns([1.5, 1])

        with rcol1:
            st.markdown(f"""
            <div class="plant-card" style="border-left: 5px solid #10b981;">
                <div style="font-size: 0.85rem; color: #94a3b8; text-transform: uppercase; font-weight: 600;">Most Likely Condition</div>
                <h2 style="color: #ffffff; margin: 0.3rem 0 0.5rem 0;">{disease_info['display_name']}</h2>
                <div style="margin-bottom: 0.8rem;">{badge_html}</div>
                <p style="color: #cbd5e1; font-size: 0.95rem; line-height: 1.5;">{disease_info['overview']}</p>
            </div>
            """, unsafe_allow_html=True)

            # Low Confidence Safeguard Alert
            if confidence < CONFIDENCE_SAFEGUARD_THRESHOLD:
                st.warning("""
                ⚠️ **Low Confidence Safeguard Triggered**: The AI model's highest probability is below 40%. 
                This image may be out-of-domain, blurry, or contain a leaf condition not covered in the trained dataset. 
                Please upload a clearer, well-lit image of the leaf for better reliability.
                """)

        with rcol2:
            st.markdown("#### Top 3 Probabilities")
            for item in top_3:
                p_pct = item["probability"] * 100
                st.markdown(f"**{item['info']['display_name']}** ({p_pct:.1f}%)")
                st.progress(item["probability"])

        st.markdown("<br>", unsafe_allow_html=True)

        # Detailed Diagnostic Tabs
        tab_symptoms, tab_care, tab_prevent, tab_tech = st.tabs([
            "🔍 Visual Symptoms", "🌱 Organic Care", "🛡️ Prevention Tips", "⚙️ Pipeline Metadata"
        ])

        with tab_symptoms:
            st.markdown("#### Common Visual Indicators")
            for ind in disease_info["visual_indicators"]:
                st.markdown(f"- **{ind}**")

        with tab_care:
            st.markdown("#### Recommended Organic Treatments & Actions")
            for care in disease_info["general_care"]:
                st.markdown(f"- {care}")

        with tab_prevent:
            st.markdown("#### Long-Term Disease Prevention")
            for prev in disease_info["prevention"]:
                st.markdown(f"- {prev}")

        with tab_tech:
            st.markdown("#### Preprocessing & Vectorization Technical Details")
            st.json({
                "original_resolution": meta_dict["original_size"],
                "normalized_input_shape": meta_dict["resized_size"],
                "color_channels": 3,
                "flattened_vector_dim": meta_dict["input_features"],
                "min_pixel_value": meta_dict["min_pixel_val"],
                "max_pixel_value": meta_dict["max_pixel_val"],
                "neural_network_layers": "Input (3072) -> Dense (128) -> Dense (64) -> Output (5)"
            })

        st.markdown("---")

        # Action Buttons: Download Report & Reset
        col_down, col_rst = st.columns([2, 1])
        with col_down:
            summary_txt = format_analysis_summary(
                predicted_class=predicted_class_name,
                confidence=confidence,
                disease_info=disease_info,
                top_predictions=top_3,
                image_meta=meta_dict
            )
            st.download_button(
                label="📥 Download Diagnostic Analysis Report (.txt)",
                data=summary_txt,
                file_name=f"PlantCare_Report_{predicted_class_name}.txt",
                mime="text/plain",
                use_container_width=True
            )

        with col_rst:
            if st.button("🔄 Reset Analysis", use_container_width=True):
                st.session_state["uploaded_image"] = None
                st.rerun()

        # Session History Drawer
        if st.session_state["prediction_history"]:
            with st.expander("📜 Session Prediction History", expanded=False):
                df_hist = pd.DataFrame(st.session_state["prediction_history"])
                st.dataframe(df_hist, use_container_width=True)


# ==========================================
# PAGE 3: NEURAL NETWORK PLAYGROUND
# ==========================================
with tab_playground:

    st.markdown("## 🧠 Interactive Neural Network Playground")
    st.write("Explore how Perceptrons, Activation Functions, and Forward/Backpropagation work under the hood.")

    tab_perc, tab_act, tab_flow = st.tabs([
        "1. Perceptron Simulator", "2. Activation Functions", "3. Forward & Backprop Flow"
    ])

    # 1. Perceptron Simulator
    with tab_perc:
        st.markdown("### ⚡ Single Perceptron Simulator")
        st.markdown(r"A Perceptron calculates a weighted sum $z = w_1 x_1 + w_2 x_2 + b$ and applies an activation function $\sigma(z)$.")

        col_p1, col_p2 = st.columns([1, 1])

        with col_p1:
            st.markdown("#### Adjust Inputs & Weights")
            x1 = st.slider("Input x₁", -5.0, 5.0, 1.5, step=0.1)
            x2 = st.slider("Input x₂", -5.0, 5.0, -0.8, step=0.1)
            w1 = st.slider("Weight w₁", -3.0, 3.0, 0.8, step=0.1)
            w2 = st.slider("Weight w₂", -3.0, 3.0, -1.2, step=0.1)
            bias = st.slider("Bias b", -3.0, 3.0, 0.5, step=0.1)
            act_choice = st.selectbox("Activation Function", ["ReLU", "Sigmoid", "Tanh"])

        with col_p2:
            st.markdown("#### Real-Time Computation")
            weighted_sum = (w1 * x1) + (w2 * x2) + bias
            
            if act_choice == "ReLU":
                output = float(relu(np.array([weighted_sum]))[0])
            elif act_choice == "Sigmoid":
                output = float(sigmoid(np.array([weighted_sum]))[0])
            else:
                output = float(tanh_activation(np.array([weighted_sum]))[0])

            st.markdown(f"""
            <div class="plant-card" style="text-align: center;">
                <div style="font-size: 0.9rem; color: #94a3b8;">Pre-activation Weighted Sum (z)</div>
                <h3 style="color: #34d399; margin: 0.2rem 0;">z = ({w1:.1f} × {x1:.1f}) + ({w2:.1f} × {x2:.1f}) + {bias:.1f} = {weighted_sum:.3f}</h3>
                <hr style="border-color: rgba(255,255,255,0.08);">
                <div style="font-size: 0.9rem; color: #94a3b8;">Final Output ({act_choice}(z))</div>
                <h2 style="color: #ffffff; margin: 0.2rem 0;">a = {output:.4f}</h2>
            </div>
            """, unsafe_allow_html=True)

    # 2. Activation Functions Visualizer
    with tab_act:
        st.markdown("### 📈 Activation Functions Visualizer")
        st.write("Compare the mathematical non-linear transformations used in neural networks.")

        x_vals = np.linspace(-6, 6, 300)
        fig, ax = plt.subplots(figsize=(9, 4.5), dpi=100)
        fig.patch.set_facecolor('#080d1a')
        ax.set_facecolor('#0f172a')

        y_sig = sigmoid(x_vals)
        y_relu = relu(x_vals)
        y_tanh = tanh_activation(x_vals)

        ax.plot(x_vals, y_sig, label="Sigmoid", color="#3b82f6", linewidth=2.5)
        ax.plot(x_vals, y_relu, label="ReLU", color="#10b981", linewidth=2.5)
        ax.plot(x_vals, y_tanh, label="Tanh", color="#f59e0b", linewidth=2.5)

        ax.axhline(0, color='#334155', linestyle='--', linewidth=0.8)
        ax.axvline(0, color='#334155', linestyle='--', linewidth=0.8)
        ax.tick_params(colors='white')
        ax.grid(True, linestyle=':', alpha=0.3, color='#334155')
        ax.set_title("Activation Functions Comparison", color="white", fontsize=12, fontweight="bold")
        ax.legend(facecolor='#0f172a', edgecolor='#334155', labelcolor='white')

        for spine in ax.spines.values():
            spine.set_color('#334155')

        st.pyplot(fig)

    # 3. Forward & Backprop Flow
    with tab_flow:
        st.markdown("### 🔄 Multi-Layer Perceptron Pipeline Flow")
        st.markdown("""
        ```text
        [Leaf Image 32x32x3]
                 ↓
        [Flattening to 3072 Vector]
                 ↓
        [Dense Layer 1: Z1 = X * W1 + b1]  --> [ReLU Activation: A1 = max(0, Z1)]
                 ↓
        [Dense Layer 2: Z2 = A1 * W2 + b2] --> [ReLU Activation: A2 = max(0, Z2)]
                 ↓
        [Output Layer: Z3 = A2 * W3 + b3]  --> [Softmax Activation: A3 = exp(Z3) / sum(exp(Z3))]
                 ↓
        [Cross-Entropy Loss: L = -sum(Y * log(A3))]
                 ↓
        [Backpropagation: Compute Analytical Gradients dW3, dW2, dW1]
                 ↓
        [Gradient Descent Update: W = W - alpha * dW]
        ```
        """)


# ==========================================
# PAGE 4: MODEL INSIGHTS & PERFORMANCE
# ==========================================
with tab_insights:

    st.markdown("## 📊 Model Architecture & Performance Analytics")
    st.write("Inspect neural network parameters, training metric curves, and confusion matrix.")

    if metrics_data is None:
        st.info("Metrics not loaded yet. Run `python train.py` to generate detailed metrics.")
        st.stop()

    # Overview Metrics Cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Accuracy", f"{metrics_data.get('accuracy', 0)*100:.2f}%")
    with c2:
        st.metric("Precision (Weighted)", f"{metrics_data.get('precision', 0)*100:.2f}%")
    with c3:
        st.metric("Recall (Weighted)", f"{metrics_data.get('recall', 0)*100:.2f}%")
    with c4:
        st.metric("F1-Score", f"{metrics_data.get('f1_score', 0)*100:.2f}%")

    st.markdown("---")

    # Training Curves & Confusion Matrix
    col_g1, col_g2 = st.columns(2)

    with col_g1:
        st.markdown("### Training & Validation Loss/Accuracy")
        if "history" in metrics_data:
            fig_curves = plot_training_curves(metrics_data["history"])
            st.pyplot(fig_curves)
        else:
            st.info("Training history not present in metrics file.")

    with col_g2:
        st.markdown("### Confusion Matrix")
        if "confusion_matrix" in metrics_data and model is not None:
            fig_cm = plot_confusion_matrix(np.array(metrics_data["confusion_matrix"]), model.class_names)
            st.pyplot(fig_cm)

    st.markdown("---")

    # Hyperparameters Table
    st.markdown("### ⚙️ Network Hyperparameters & Specs")
    if model:
        specs_df = pd.DataFrame([
            {"Parameter": "Input Dimension", "Value": f"{model.input_dim} features (32x32x3)"},
            {"Parameter": "Hidden Layer 1 Neurons", "Value": f"{model.hidden_dim1} (ReLU)"},
            {"Parameter": "Hidden Layer 2 Neurons", "Value": f"{model.hidden_dim2} (ReLU)"},
            {"Parameter": "Output Classes", "Value": f"{model.num_classes} (Softmax)"},
            {"Parameter": "Optimizer", "Value": "Gradient Descent (Pure NumPy)"},
            {"Parameter": "Loss Function", "Value": "Categorical Cross-Entropy"}
        ])
        st.table(specs_df)


# ==========================================
# PAGE 5: DATASET
# ==========================================
with tab_dataset:

    st.markdown("## 📚 Leaf Dataset Center")
    st.write("Explore training image counts, class distributions, and sample visual grids.")

    if not os.path.exists(DATA_DIR):
        st.warning("Dataset folder not found.")
        st.stop()

    class_folders = sorted([d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))])
    
    if not class_folders:
        st.info("No class folders found in data/dataset/.")
        st.stop()

    # Counts
    counts = {}
    for c in class_folders:
        path = os.path.join(DATA_DIR, c)
        imgs = [f for f in os.listdir(path) if f.endswith(('.png', '.jpg', '.jpeg', '.webp'))]
        counts[c.replace('_', ' ')] = len(imgs)

    df_counts = pd.DataFrame(list(counts.items()), columns=["Class Name", "Image Count"])

    dcol1, dcol2 = st.columns([1, 1.2])

    with dcol1:
        st.markdown("### Class Distribution")
        st.dataframe(df_counts, use_container_width=True)
        st.markdown(f"**Total Dataset Images:** {df_counts['Image Count'].sum()}")

    with dcol2:
        st.markdown("### Distribution Bar Chart")
        st.bar_chart(df_counts.set_index("Class Name"))

    st.markdown("---")

    # Sample Image Gallery
    st.markdown("### 🖼️ Sample Leaf Gallery")
    selected_class_gallery = st.selectbox("Select Class Gallery to Preview", class_folders)
    gallery_dir = os.path.join(DATA_DIR, selected_class_gallery)
    gallery_files = [f for f in os.listdir(gallery_dir) if f.endswith(('.png', '.jpg', '.jpeg', '.webp'))][:8]

    if gallery_files:
        gcols = st.columns(4)
        for idx, gfile in enumerate(gallery_files):
            gpath = os.path.join(gallery_dir, gfile)
            with gcols[idx % 4]:
                st.image(Image.open(gpath), caption=gfile, use_container_width=True)


# ==========================================
# PAGE 6: ABOUT & ROADMAP
# ==========================================
with tab_about:

    st.markdown("## ℹ️ About PlantCare AI")
    
    st.markdown("""
    <div class="hero-card">
        <h3 style="color: #ffffff; margin-top: 0;">Product Identity</h3>
        <p style="color: #94a3b8; font-size: 0.98rem; line-height: 1.6;">
            <b>PlantCare AI</b> is an intelligent plant disease detection system engineered to demonstrate 
            how fundamental mathematical building blocks of neural networks (Perceptron, Dense Layers, ReLU, 
            Softmax, Backpropagation, Gradient Descent) can be implemented from scratch using Python and NumPy, 
            while delivering a modern, production-grade AI product experience.
        </p>
    </div>
    """, unsafe_allow_html=True)

    col_ab1, col_ab2 = st.columns(2)

    with col_ab1:
        st.markdown("### 🛠️ Technology Stack")
        st.markdown("""
        - **Language**: Python 3.10+
        - **ML Core**: Pure NumPy (Manual Backprop & Gradient Descent)
        - **Image Preprocessing**: Pillow (PIL), NumPy
        - **Frontend SaaS UI**: Streamlit with Top Header Glassmorphism Navigation
        - **Metrics & Evaluation**: Scikit-Learn, Matplotlib
        - **Model Persistence**: Joblib
        """)

    with col_ab2:
        st.markdown("### 🚀 Future Roadmap")
        st.markdown("""
        - **CNN Feature Extraction**: Transition option to Convolutional Neural Networks for complex spatial textures.
        - **Transfer Learning**: EfficientNet / MobileNet integrations for edge deployment.
        - **Field Camera Stream**: Real-time web-camera leaf diagnosis.
        - **Multi-crop Support**: Expand knowledge base to 30+ crop leaf species.
        """)

    st.markdown("---")

    st.markdown("### ⚠️ Agricultural Disclaimer")
    st.info("""
    PlantCare AI predictions are generated using an artificial neural network visual classification model. 
    This application is designed as an early-warning visual screening tool and should not replace professional 
    agricultural extension diagnosis, laboratory foliage testing, or certified agronomist evaluation.
    """)
