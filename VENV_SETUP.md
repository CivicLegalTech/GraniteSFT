# Python virtual environment setup

These commands create an isolated environment on Windows. They do not download a model or dataset. Run them from the project root when you are ready to install dependencies.

## Create and activate

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version
python -m pip install --upgrade pip
```

If the Python launcher is unavailable, use the installed Python 3.11 executable to create the environment.

## Install policy retrieval dependencies

Install the lightweight dependencies for the working local policy assistant:

```powershell
python -m pip install -r requirements.txt
```

## Optional QLoRA/SFT dependencies

The QLoRA/SFT training workflow is not implemented yet. If you are preparing an environment for future experiments, first install the PyTorch build selected for your operating system and CUDA runtime, then install the optional package set:

```powershell
python -m pip install -r requirements-training.txt
```

Do not install a CUDA toolkit just to use a PyTorch wheel. The NVIDIA driver must be new enough for the selected wheel, and the installed `bitsandbytes` build must support Windows and the chosen CUDA setup.

## Verify the optional training runtime

Run these checks only after installing `requirements-training.txt`:

```powershell
nvidia-smi
python -c "import torch; print('torch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('CUDA build:', torch.version.cuda); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
python -c "import bitsandbytes as bnb; print('bitsandbytes:', bnb.__version__)"
```

If CUDA is unavailable, stop before training and resolve the PyTorch/driver compatibility first. A visible GPU in `nvidia-smi` alone does not confirm that PyTorch or 4-bit quantization works.

## Exit the environment

```powershell
deactivate
```