# Source this to run the Python ONNX Runtime code with the CUDA execution provider.
# onnxruntime-gpu is installed into third_party/ort-gpu (pip --target, not into the venv, so the CPU
# onnxruntime package of the venv stays untouched); CUDA 13 / cuDNN 9 libraries come from the PyTorch
# wheels of the venv plus nvidia-curand in third_party/cuda-extra. Not used by CI.
_repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
_site="$(python -c "import site; print(site.getsitepackages()[0])")"
export PYTHONPATH="$_repo/third_party/ort-gpu:$_repo/src${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$_site/nvidia/cu13/lib:$_site/nvidia/cudnn/lib:$_repo/third_party/cuda-extra/nvidia/cu13/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
