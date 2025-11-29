import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import os
import gdown

# --- 1. CONFIGURATION ---
st.set_page_config(page_title="Brain Tumor Classifier (PyTorch)", layout="wide")
st.title("🧠 Brain Tumor AI: PyTorch Edition")
st.write("Compare the performance of a classic **VGG16** vs. modern **EfficientNetB0**.")

# Define device (CPU for inference on local machine)
device = torch.device('cpu')

# --- 2. MODEL DEFINITIONS (Must match training code exactly) ---
def get_vgg_structure():
    model = models.vgg16(weights=None) # We load structure only
    # Recreate the classifier head exactly as in training
    model.classifier[6] = nn.Sequential(
        nn.Linear(4096, 1024),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(1024, 4)
    )
    return model

def get_effnet_structure():
    model = models.efficientnet_b0(weights=None) # Load structure only
    # Recreate the classifier head exactly as in training
    model.classifier[1] = nn.Sequential(
        nn.Dropout(p=0.2, inplace=True),
        nn.Linear(1280, 4)
    )
    return model

# --- 3. LOAD MODELS ---
@st.cache_resource
def load_pytorch_models():
    # File paths (Ensure these match what you downloaded)
    vgg_path = 'vgg16_baseline.pth'
    eff_path = 'efficientnet_final.pth'
    
    if not os.path.exists(vgg_path) or not os.path.exists(eff_path):
        gdown.download(id="1yobNyr2pabtcWoVCUleI-FQ9zcr_cdA1", output=vgg_path, quiet=False)
        gdown.download(id="18_pkfT3YNFjRl9dXG_uNB9eGuergVFGa", output=eff_path, quiet=False)

    try:
        # Load VGG
        model_vgg = get_vgg_structure()
        # map_location='cpu' is crucial if trained on GPU
        model_vgg = torch.load(vgg_path, map_location=device, weights_only=False)
        model_vgg.eval() # Set to evaluation mode (turns off Dropout)
        
        # Load EfficientNet
        model_eff = get_effnet_structure()
        model_eff = torch.load(eff_path, map_location=device, weights_only=False)
        model_eff.eval()
        
        return model_vgg, model_eff
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None, None

with st.spinner("Loading PyTorch Models..."):
    model_vgg, model_eff = load_pytorch_models()

if model_vgg is None:
    st.stop()

# --- 4. PREPROCESSING (Must match training) ---
# PyTorch transforms make this easy and robust
inference_transforms = transforms.Compose([
    transforms.Resize((150, 150)),
    transforms.Grayscale(num_output_channels=3), # FORCE RGB (3 Channels)
    transforms.ToTensor(), # Converts 0-255 to 0.0-1.0
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Classes (Alphabetical order from ImageFolder)
class_names = ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary']

# --- 5. UI & PREDICTION ---
st.sidebar.header("Input Options")
uploaded_file = st.sidebar.file_uploader("Upload an MRI Scan", type=["jpg", "png", "jpeg"])

if uploaded_file:
    # A. Display
    image = Image.open(uploaded_file)
    col1, col2 = st.columns([1, 2])
    with col1:
        st.image(image, caption="Uploaded Scan", use_container_width=True)
    
    # B. Preprocess
    # Apply transforms and add Batch dimension (1, 3, 150, 150)
    input_tensor = inference_transforms(image).unsqueeze(0).to(device)
    
    # C. Predict
    with torch.no_grad(): # Disable gradient calculation for speed
        # VGG Inference
        output_vgg = model_vgg(input_tensor)
        prob_vgg = torch.nn.functional.softmax(output_vgg, dim=1)[0]
        conf_vgg, pred_vgg = torch.max(prob_vgg, 0)
        
        # EfficientNet Inference
        output_eff = model_eff(input_tensor)
        prob_eff = torch.nn.functional.softmax(output_eff, dim=1)[0]
        conf_eff, pred_eff = torch.max(prob_eff, 0)

    # D. Display Results
    st.divider()
    col_a, col_b = st.columns(2)
    
    with col_a:
        st.subheader("🤖 VGG16 (Baseline)")
        label_vgg = class_names[pred_vgg.item()]
        
        if label_vgg == class_names[pred_eff.item()]:
             st.info(f"Prediction: **{label_vgg}**")
        else:
             st.warning(f"Prediction: **{label_vgg}**")
             
        st.progress(float(conf_vgg))
        st.caption(f"Confidence: {conf_vgg*100:.1f}%")
        with st.expander("See full probabilities"):
            st.bar_chart(dict(zip(class_names, prob_vgg.tolist())))

    with col_b:
        st.subheader("🚀 EfficientNet (Main)")
        label_eff = class_names[pred_eff.item()]
        st.success(f"Prediction: **{label_eff}**")
        st.progress(float(conf_eff))
        st.caption(f"Confidence: {conf_eff*100:.1f}%")
        with st.expander("See full probabilities"):
            st.bar_chart(dict(zip(class_names, prob_eff.tolist())))

else:
    st.info("Please upload an MRI image from the sidebar to start.")