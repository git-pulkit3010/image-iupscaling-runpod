# First, install NumPy 1.x BEFORE anything else
pip install "numpy==1.26.4"

# Then install PyTorch with CUDA support
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install OpenCV (headless for servers, compatible with NumPy 1.x)
pip install "opencv-python-headless==4.9.0.80"

# Install Real-ESRGAN and dependencies
pip install realesrgan basicsr facexlib gfpgan

# Install remaining requirements
pip install Pillow python-dotenv requests