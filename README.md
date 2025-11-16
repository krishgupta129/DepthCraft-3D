# DepthCraft-Automated-3D-Model-Generation-from-2D-Images-Using-AI-Driven-Depth-Estimation-
Stunning 3D Studio Pro is an AI-powered web application that transforms 2D images into professional 3D models instantly. Built with cutting-edge deep learning technology using PyTorch and Depth Anything V2, it democratizes 3D content creation for artists, developers, and hobbyists.
# Core AI & ML
torch>=2.0.0
torchvision>=0.15.0
transformers>=4.35.0

# Image Processing
opencv-python>=4.8.0
Pillow>=10.0.0
scipy>=1.11.0
matplotlib>=3.7.0

# Web Interface
gradio>=4.0.0

# 3D Processing
numpy>=1.24.0
trimesh>=4.0.0  # Optional for advanced mesh operations

# Background Removal
rembg>=2.0.50
onnxruntime>=1.16.0

# Additional Tools
tqdm>=4.65.0
requests>=2.31.0

INSTALLATION:
Option 1: Quick Install

# Clone the repository
git clone https://github.com/yourusername/stunning-3d-studio-pro.git
cd stunning-3d-studio-pro

# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# Install all dependencies
pip install -r requirements.txt

# Run the application
python app.py


Manual:
# Install PyTorch (CPU version)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# For CUDA 11.8 (GPU version)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Install core dependencies
pip install opencv-python numpy Pillow gradio transformers matplotlib scipy

# Install background removal (optional)
pip install rembg onnxruntime

# Install additional features
pip install tqdm requests


Basic Usage:
# Run the application
python app.py

# The app will launch at http://localhost:7860
