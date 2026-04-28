# app.py
import streamlit as st
import tensorflow as tf
import torch
import torch.nn as nn
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
import cv2

# Page configuration
st.set_page_config(
    page_title="🐱 Dog vs Cat Detection | DL Models",
    page_icon="🐾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        text-align: center;
        padding: 1rem;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 10px;
        margin-bottom: 2rem;
    }
    .model-card {
        padding: 1.5rem;
        border-radius: 10px;
        background: #f8f9fa;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin: 1rem 0;
    }
    .metric-box {
        text-align: center;
        padding: 1rem;
        border-radius: 8px;
        background: white;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    .highlight {
        color: #667eea;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

# Title
st.markdown('<div class="main-header"><h1>🐾 Dog vs Cat Detection System</h1><p>Deep Learning Model Comparison & Prediction</p></div>', unsafe_allow_html=True)

# Sidebar
st.sidebar.markdown("## 🎯 Navigation")
page = st.sidebar.radio(
    "Select Page",
    ["📊 Dashboard", "🔮 Make Prediction", "📈 Model Comparison", "📁 Dataset Info", "ℹ️ About"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📋 Model Versions Available")
st.sidebar.markdown("""
- **TensorFlow**: V1, V1.1, V1.2
- **PyTorch**: V1
""")

# Model performance data
model_performance = {
    'TF V1': {'accuracy': 0.8979, 'loss': 0.9775, 'val_accuracy': 0.7006, 'val_loss': 1.4726, 
              'test_accuracy': 0.6916, 'test_loss': 1.2345},
    'TF V1.1': {'accuracy': 0.8247, 'loss': 0.7380, 'val_accuracy': 0.8259, 'val_loss': 0.7018,
               'test_accuracy': 0.8259, 'test_loss': 0.7018},
    'TF V1.2': {'accuracy': 0.9733, 'loss': 0.2328, 'val_accuracy': 0.8866, 'val_loss': 0.4909,
               'test_accuracy': 0.8866, 'test_loss': 0.4909},
    'PyTorch V1': {'accuracy': 0.902, 'loss': 0.2395, 'val_accuracy': 0.71, 'val_loss': 0.6486,
                  'test_accuracy': 0.71, 'test_loss': 0.6486}
}

# Model paths and configurations
MODEL_CONFIGS = {
    'TF V1': {
        'path': 'models/TF/V1/model_TF_V1.h5',
        'input_size': (128, 128),
        'framework': 'tf'
    },
    'TF V1.1': {
        'path': 'models/TF/V1.1/model_TF_V1.1.h5',
        'input_size': (96, 96),
        'framework': 'tf'
    },
    'TF V1.2': {
        'path': 'models/TF/V1.2/model_TF_V1.2.h5',
        'input_size': (96, 96),
        'framework': 'tf'
    },
    'PyTorch V1': {
        'path': 'models/PYTorch/V1/model.pt',
        'input_size': (128, 128),
        'framework': 'pytorch'
    }
}

@st.cache_resource
def load_models():
    """Load pre-trained models"""
    models = {}
    try:
        # Load TensorFlow models
        for model_name in ['TF V1', 'TF V1.1', 'TF V1.2']:
            config = MODEL_CONFIGS[model_name]
            try:
                models[model_name] = tf.keras.models.load_model(config['path'], compile=False)
                st.sidebar.success(f"✅ {model_name} loaded")
            except:
                st.sidebar.warning(f"⚠️ {model_name} not found at {config['path']}")
                models[model_name] = None
        
        # Load PyTorch model
        try:
            models['PyTorch V1'] = torch.jit.load(MODEL_CONFIGS['PyTorch V1']['path'], map_location='cpu')
            models['PyTorch V1'].eval()
            st.sidebar.success("✅ PyTorch V1 loaded")
        except:
            st.sidebar.warning(f"⚠️ PyTorch V1 not found at {MODEL_CONFIGS['PyTorch V1']['path']}")
            models['PyTorch V1'] = None
            
    except Exception as e:
        st.sidebar.error(f"Error loading models: {e}")
    
    return models

def preprocess_image_tf(image, target_size):
    """Preprocess image for TensorFlow models"""
    # Convert PIL to numpy array
    img_array = np.array(image)
    # Convert RGB to BGR for OpenCV compatibility (if needed)
    if len(img_array.shape) == 2:  # Grayscale
        img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
    elif img_array.shape[2] == 4:  # RGBA
        img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2RGB)
    
    # Resize
    img_array = cv2.resize(img_array, target_size)
    # Normalize
    img_array = img_array / 255.0
    
    return img_array

def preprocess_image_pytorch(image, target_size):
    """Preprocess image for PyTorch models"""
    # Convert PIL to numpy array
    img_array = np.array(image)
    if len(img_array.shape) == 2:  # Grayscale
        img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
    elif img_array.shape[2] == 4:  # RGBA
        img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2RGB)
    
    # Resize
    img_array = cv2.resize(img_array, target_size)
    # Normalize
    img_array = img_array / 255.0
    # Transpose from (H, W, C) to (C, H, W)
    img_array = np.transpose(img_array, (2, 0, 1))
    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)
    
    return img_array

def predict_image(model, image_array, model_name):
    """Make prediction using loaded model"""
    config = MODEL_CONFIGS[model_name]
    framework = config['framework']
    
    if framework == 'tf':
        # Add batch dimension
        input_tensor = np.expand_dims(image_array, axis=0)
        prediction = model.predict(input_tensor, verbose=0)
        
        if prediction[0][0] > 0.5:
            pred_class = "Cat 🐱"
            confidence = float(prediction[0][0])
        else:
            pred_class = "Dog 🐕"
            confidence = float(1 - prediction[0][0])
            
    else:  # PyTorch
        # Convert to tensor
        input_tensor = torch.from_numpy(image_array).float()
        
        with torch.no_grad():
            output = model(input_tensor)
            probability = torch.sigmoid(output)
            
            if probability[0] > 0.5:
                pred_class = "Cat 🐱"
                confidence = float(probability[0])
            else:
                pred_class = "Dog 🐕"
                confidence = float(1 - probability[0])
    
    return pred_class, confidence

# Dashboard Page
if page == "📊 Dashboard":
    st.markdown("## 📊 Model Performance Dashboard")
    
    col1, col2, col3, col4 = st.columns(4)
    
    # Best model metrics
    with col1:
        st.metric("🎯 Best Accuracy (TF V1.2)", "88.66%", "Test")
    with col2:
        st.metric("📉 Lowest Loss (TF V1.2)", "0.4909", "Test")
    with col3:
        st.metric("🚀 Total Models", "4", "3 TF + 1 PyTorch")
    with col4:
        st.metric("📈 Improvement", "+18.75%", "V1.1 to V1.2")
    
    st.markdown("---")
    
    # Performance comparison charts
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📊 Accuracy Comparison")
        fig = go.Figure()
        models = list(model_performance.keys())
        train_acc = [model_performance[m]['accuracy'] * 100 for m in models]
        val_acc = [model_performance[m]['val_accuracy'] * 100 for m in models]
        test_acc = [model_performance[m]['test_accuracy'] * 100 for m in models]
        
        fig.add_trace(go.Bar(name='Training', x=models, y=train_acc, marker_color='#667eea'))
        fig.add_trace(go.Bar(name='Validation', x=models, y=val_acc, marker_color='#764ba2'))
        fig.add_trace(go.Bar(name='Test', x=models, y=test_acc, marker_color='#f093fb'))
        
        fig.update_layout(
            barmode='group',
            yaxis_title='Accuracy (%)',
            plot_bgcolor='rgba(0,0,0,0)',
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("### 📉 Loss Comparison")
        fig = go.Figure()
        train_loss = [model_performance[m]['loss'] for m in models]
        val_loss = [model_performance[m]['val_loss'] for m in models]
        test_loss = [model_performance[m]['test_loss'] for m in models]
        
        fig.add_trace(go.Bar(name='Training', x=models, y=train_loss, marker_color='#fa709a'))
        fig.add_trace(go.Bar(name='Validation', x=models, y=val_loss, marker_color='#fee140'))
        fig.add_trace(go.Bar(name='Test', x=models, y=test_loss, marker_color='#30cfd0'))
        
        fig.update_layout(
            barmode='group',
            yaxis_title='Loss',
            plot_bgcolor='rgba(0,0,0,0)',
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Model progression
    st.markdown("---")
    st.markdown("### 📈 Model Evolution (TensorFlow)")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="model-card">
            <h4 style="color: #667eea;">TF V1 (Baseline)</h4>
            <p style="color: #000;">📊 Test Accuracy: <span class="highlight">69.16%</span></p>
            <p style="color: #000;">📉 Test Loss: <span class="highlight">1.2345</span></p>
            <p style="color: #000;">⚠️ Overfitting detected</p>
            <p style="color: #000;">📝 Less training data</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="model-card">
            <h4 style="color: #764ba2;">TF V1.1</h4>
            <p style="color: #000;">📊 Test Accuracy: <span class="highlight">82.59%</span></p>
            <p style="color: #000;">📉 Test Loss: <span class="highlight">0.7018</span></p>
            <p style="color: #000;">✅ Improved generalization</p>
            <p style="color: #000;">🔄 Architecture optimization</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="model-card">
            <h4 style="color: #f093fb;">TF V1.2 (Best)</h4>
            <p style="color: #000;">📊 Test Accuracy: <span class="highlight">88.66%</span></p>
            <p style="color: #000;">📉 Test Loss: <span class="highlight">0.4909</span></p>
            <p style="color: #000;">🏆 Best performing model</p>
            <p style="color: #000;">📈 +19.5% improvement</p>
        </div>
        """, unsafe_allow_html=True)

# Prediction Page
elif page == "🔮 Make Prediction":
    st.markdown("## 🔮 Predict Dog or Cat")
    
    # Load models
    models = load_models()
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("### 📤 Upload Image")
        uploaded_file = st.file_uploader("Choose an image...", type=['jpg', 'jpeg', 'png'])
        
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            st.image(image, caption='Uploaded Image', use_column_width=True)
            
            st.markdown("### ⚙️ Prediction Settings")
            framework = st.selectbox("Select Framework", ["TensorFlow", "PyTorch"])
            
            if framework == "TensorFlow":
                model_version = st.selectbox("Select Model Version", ["TF V1.2", "TF V1.1", "TF V1"])
            else:
                model_version = st.selectbox("Select Model Version", ["PyTorch V1"])
    
    with col2:
        st.markdown("### 🎯 Prediction Results")
        
        if uploaded_file is not None:
            if st.button("🚀 Make Prediction", type="primary"):
                # Check if model is loaded
                if models.get(model_version) is None:
                    st.error(f"❌ Model {model_version} is not loaded. Please check the model path.")
                else:
                    with st.spinner(f"Processing image with {model_version}..."):
                        try:
                            # Get model config
                            config = MODEL_CONFIGS[model_version]
                            
                            # Preprocess image based on framework
                            if config['framework'] == 'tf':
                                img_array = preprocess_image_tf(image, config['input_size'])
                            else:
                                img_array = preprocess_image_pytorch(image, config['input_size'])
                            
                            # Make prediction
                            pred_class, confidence = predict_image(models[model_version], img_array, model_version)
                            
                            st.success("Prediction Complete!")
                            
                            # Display results
                            col1_result, col2_result = st.columns(2)
                            
                            with col1_result:
                                # Choose color based on prediction
                                color = "135deg, #ff6b6b 0%, #ee5a24 100%" if "Dog" in pred_class else "135deg, #667eea 0%, #764ba2 100%"
                                
                                st.markdown(f"""
                                <div style='text-align: center; padding: 2rem; background: linear-gradient({color}); 
                                border-radius: 15px; color: white;'>
                                    <h2 style='font-size: 3rem; margin: 0;'>{pred_class}</h2>
                                    <p style='font-size: 1.2rem; margin-top: 1rem;'>Confidence: {confidence:.1%}</p>
                                </div>
                                """, unsafe_allow_html=True)
                            
                            with col2_result:
                                # Confidence gauge
                                fig = go.Figure(go.Indicator(
                                    mode = "gauge+number",
                                    value = confidence * 100,
                                    domain = {'x': [0, 1], 'y': [0, 1]},
                                    title = {'text': "Confidence Score"},
                                    gauge = {
                                        'axis': {'range': [0, 100]},
                                        'bar': {'color': "#667eea"},
                                        'steps': [
                                            {'range': [0, 50], 'color': "#ff6b6b"},
                                            {'range': [50, 75], 'color': "#ffd93d"},
                                            {'range': [75, 100], 'color': "#6bcf7f"}
                                        ],
                                        'threshold': {
                                            'line': {'color': "red", 'width': 4},
                                            'thickness': 0.75,
                                            'value': 90
                                        }
                                    }
                                ))
                                fig.update_layout(height=300)
                                st.plotly_chart(fig, use_container_width=True)
                            
                            # Model info
                            st.markdown("---")
                            st.markdown(f"""
                            **Model Used:** {model_version}  
                            **Framework:** {config['framework'].upper()}  
                            **Input Size:** {config['input_size'][0]}x{config['input_size'][1]}  
                            **Raw Probability:** {confidence:.4f}
                            """)
                            
                        except Exception as e:
                            st.error(f"Error during prediction: {str(e)}")
                            st.info("Please make sure the model is properly loaded and the image format is correct.")
        else:
            st.info("👆 Please upload an image to get started!")
            
            # Show example if no image uploaded
            st.markdown("---")
            st.markdown("### 📝 Example Images")
            col1_ex, col2_ex = st.columns(2)
            with col1_ex:
                if Path("cat.jpg").exists():
                    st.image("cat.jpg", caption="Example Cat", use_column_width=True)
            with col2_ex:
                if Path("dog.jpg").exists():
                    st.image("dog.jpg", caption="Example Dog", use_column_width=True)

# Model Comparison Page
elif page == "📈 Model Comparison":
    st.markdown("## 📈 Detailed Model Comparison")
    
    # Create comparison dataframe
    df = pd.DataFrame(model_performance).T
    df.index.name = 'Model'
    df = df.reset_index()
    
    # Style the dataframe
    st.markdown("### 📊 Performance Metrics Table")
    st.dataframe(
        df.style.background_gradient(subset=['test_accuracy'], cmap='RdYlGn')
        .format({
            'accuracy': '{:.2%}',
            'val_accuracy': '{:.2%}',
            'test_accuracy': '{:.2%}',
            'loss': '{:.4f}',
            'val_loss': '{:.4f}',
            'test_loss': '{:.4f}'
        }),
        use_container_width=True
    )
    
    # Add model specifications
    st.markdown("### 🔧 Model Specifications")
    spec_df = pd.DataFrame({
        'Model': ['TF V1', 'TF V1.1', 'TF V1.2', 'PyTorch V1'],
        'Input Size': ['128x128', '96x96', '96x96', '128x128'],
        'Framework': ['TensorFlow', 'TensorFlow', 'TensorFlow', 'PyTorch'],
        'Model Format': ['.h5', '.h5', '.h5', 'TorchScript (.pt)'],
        'Training Data': ['Limited', 'Extended', 'Full Dataset', 'Limited']
    })
    st.table(spec_df)
    
    st.markdown("---")
    
    # Radar chart
    st.markdown("### 🎯 Model Performance Radar")
    categories = ['Training Acc', 'Val Acc', 'Test Acc', 'Low Loss']
    
    fig = go.Figure()
    for model in model_performance.keys():
        values = [
            model_performance[model]['accuracy'] * 100,
            model_performance[model]['val_accuracy'] * 100,
            model_performance[model]['test_accuracy'] * 100,
            (1 - model_performance[model]['test_loss']) * 100
        ]
        fig.add_trace(go.Scatterpolar(
            r=values,
            theta=categories,
            fill='toself',
            name=model
        ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 100]
            )),
        showlegend=True,
        height=500
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Improvement analysis
    st.markdown("---")
    st.markdown("### 📈 Model Improvement Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Training Improvements")
        improvements_df = pd.DataFrame({
            'Metric': ['Accuracy', 'Loss Reduction'],
            'V1 to V1.1': ['-7.32%', '+24.5%'],
            'V1.1 to V1.2': ['+14.86%', '+68.5%'],
            'Overall': ['+7.54%', '+93%']
        })
        st.table(improvements_df)
    
    with col2:
        st.markdown("#### Overfitting Analysis")
        overfit_df = pd.DataFrame({
            'Model': ['TF V1', 'TF V1.1', 'TF V1.2', 'PyTorch V1'],
            'Train-Val Gap': ['19.73%', '-0.12%', '8.67%', '19.2%'],
            'Status': ['⚠️ High', '✅ Optimal', '⚠️ Moderate', '⚠️ High']
        })
        st.table(overfit_df)

# Dataset Info Page
elif page == "📁 Dataset Info":
    st.markdown("## 📁 Dataset Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📊 Dataset Structure")
        st.code("""
        ├── PetImages/
        │   ├── Cat/
        │   │   ├── cat1.jpg
        │   │   ├── cat2.jpg
        │   │   └── ...
        │   └── Dog/
        │       ├── dog1.jpg
        │       ├── dog2.jpg
        │       └── ...
        └── PetImagesTest/
            ├── Cat/
            └── Dog/
        """)
    
    with col2:
        st.markdown("### 📈 Dataset Statistics")
        dataset_stats = pd.DataFrame({
            'Category': ['Training Cats', 'Training Dogs', 'Test Cats', 'Test Dogs'],
            'Count (V1)': ['~1000', '~1000', '~200', '~200'],
            'Count (V1.2)': ['~5000', '~5000', '~1000', '~1000'],
        })
        st.table(dataset_stats)
    
    st.markdown("---")
    st.markdown("### 🖼️ Sample Images")
    col1, col2 = st.columns(2)
    
    with col1:
        if Path("cat.jpg").exists():
            st.image("cat.jpg", caption="Sample Cat Image", use_column_width=True)
        else:
            st.info("Sample cat image not found")
    
    with col2:
        if Path("dog.jpg").exists():
            st.image("dog.jpg", caption="Sample Dog Image", use_column_width=True)
        else:
            st.info("Sample dog image not found")

# About Page
elif page == "ℹ️ About":
    st.markdown("## ℹ️ About This Project")
    
    st.markdown("""
    ### 🎯 Project Overview
    This deep learning project implements binary classification for distinguishing between dogs and cats
    using both TensorFlow and PyTorch frameworks.
    
    ### 🏗️ Model Architecture
    - **Base Architecture**: Convolutional Neural Network (CNN)
    - **Input Size**: V1 (both TF and PyTorch) → (128,128,3), V1.1 & V1.2 → (96,96,3)
    - **Output**: Binary classification (Dog/Cat)
    
    ### 📈 Model Versions
    1. **TF V1**: Initial model with limited data (128x128 input)
    2. **TF V1.1**: Improved architecture with better generalization (96x96 input)
    3. **TF V1.2**: Optimized model with best performance (96x96 input)
    4. **PyTorch V1**: PyTorch implementation (128x128 input, TorchScript format)
    
    ### 🔑 Key Features
    - Multiple framework support (TensorFlow & PyTorch)
    - Real-time prediction with actual model inference
    - Model performance comparison
    - Interactive visualizations
    - Support for different input sizes
    
    ### 📊 Best Results
    - **Model**: TF V1.2
    - **Test Accuracy**: 88.66%
    - **Test Loss**: 0.4909
    
    ### 🛠️ Technologies Used
    - TensorFlow 2.x
    - PyTorch (TorchScript)
    - Streamlit
    - Plotly
    - OpenCV
    - NumPy & Pandas
    - PIL (Python Imaging Library)
    """)
    
    st.markdown("---")
    st.markdown("### 📞 Contact & Links")
    st.markdown("""
    - 📧 Email: erfansadeghiiii99@gmail.com
    - 🔗 GitHub: https://github.com/erfan-sadeghiii/CNN-TF-vs-PyTorch-Pet-Classifier.git
    """)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; padding: 1rem;'>
    <p>Built with ❤️ using Streamlit | Last Updated: April 2026</p>
    <p style='font-size: 0.8rem; color: #888;'>Dog vs Cat Detection System v1.0</p>
</div>
""", unsafe_allow_html=True)