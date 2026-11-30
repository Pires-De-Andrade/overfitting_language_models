export PROJ=/raid/$USER/projetos/overfitting_language_models
cd "$PROJ"
export UV_CACHE_DIR=/raid/$USER/.cache/uv
export UV_PYTHON_INSTALL_DIR=/raid/$USER/.local/uv-python
export UV_PYTHON_PREFERENCE=only-managed     # Python do uv (traz os headers que o Triton/torch.compile precisa)
export HF_HOME=/raid/$USER/.cache/huggingface
export PIP_CACHE_DIR=/raid/$USER/.cache/pip
export TORCHINDUCTOR_CACHE_DIR=/raid/$USER/.cache/inductor
export TRITON_CACHE_DIR=/raid/$USER/.cache/triton
export XDG_CACHE_HOME=/raid/$USER/.cache
PY=$PROJ/.venv/bin/python
