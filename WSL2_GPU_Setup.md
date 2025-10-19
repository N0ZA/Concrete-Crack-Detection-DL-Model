## Run TensorFlow (GPU) via WSL2 on Windows

Use this guide later to run `Concrete_Crack_InceptionV3.ipynb` with GPU in Ubuntu on WSL2.

### Steps
- Enable WSL2 and install Ubuntu: run `wsl --install -d Ubuntu` in an elevated PowerShell, then reboot if prompted.
- Install latest NVIDIA GPU driver on Windows (see `https://www.nvidia.com/Download/index.aspx`).
- In Ubuntu (WSL), update and install tools: `sudo apt update && sudo apt -y upgrade && sudo apt -y install build-essential git python3-venv python3-pip`.
- Install CUDA user-space libs: `sudo apt -y install nvidia-cuda-toolkit` (driver is provided by Windows for WSL2).
- Create venv and upgrade pip: `python3 -m venv ~/.venvs/tf-gpu && source ~/.venvs/tf-gpu/bin/activate && python -m pip install --upgrade pip`.
- Install packages: `pip install "tensorflow>=2.12,<2.17" scikit-learn matplotlib numpy jupyter nbconvert`.
- Verify GPU: `python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"` (should show at least one GPU).
- Open project in WSL2:
  - Option A (slower IO): `cd /mnt/c/Users/moham_jvk4ynn/Documents/Projects/Concrete-Crack-Detection-DL-Model`
  - Option B (faster IO): copy into home: `cp -r /mnt/c/Users/moham_jvk4ynn/Documents/Projects/Concrete-Crack-Detection-DL-Model ~/Concrete-Crack-Detection-DL-Model && cd ~/Concrete-Crack-Detection-DL-Model`
- Run notebook headlessly (GPU): `jupyter nbconvert --to notebook --execute Concrete_Crack_InceptionV3.ipynb --output Concrete_Crack_InceptionV3.gpu.ran.ipynb --ExecutePreprocessor.timeout=0`.
- Or run interactively: `jupyter notebook Concrete_Crack_InceptionV3.ipynb` → Kernel → Restart & Run All.

### Troubleshooting
- No GPU listed (`[]`): ensure WSL version is 2 (`wsl --list --verbose`), otherwise `wsl --set-version Ubuntu 2`.
- OOM: reduce `BATCH_SIZE` in the notebook (e.g., 16 or 8).
- Mixed precision issues: comment out the mixed-precision policy in the notebook.

### Expected outputs
- Saved model: `best_inceptionv3_crack.keras`
- Executed notebook: `Concrete_Crack_InceptionV3.gpu.ran.ipynb`



