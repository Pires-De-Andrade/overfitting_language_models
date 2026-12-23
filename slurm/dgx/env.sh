# Ambiente do cluster DGX. Código na home (NFS, igual em todos os nós); venv, dados, runs e caches
# no /raid local do nó (manual do cluster: nada pesado na home). A pasta shared/ (na home) guarda só
# a fila de tarefas, os logs e os resultados pequenos de cada run, para juntar o que roda em nós diferentes.
export REPO=$HOME/overfitting_language_models
export NODE_ROOT=/raid/$USER/memgen
export SHARED=$REPO/shared
export UV_CACHE_DIR=/raid/$USER/.cache/uv
export UV_PYTHON_INSTALL_DIR=/raid/$USER/.local/uv-python
export UV_PYTHON_PREFERENCE=only-managed
export UV_PROJECT_ENVIRONMENT=$NODE_ROOT/.venv
export HF_HOME=/raid/$USER/.cache/huggingface
export TORCH_HOME=/raid/$USER/.cache/torch
export TORCHINDUCTOR_CACHE_DIR=/raid/$USER/.cache/inductor
export TRITON_CACHE_DIR=/raid/$USER/.cache/triton
export XDG_CACHE_HOME=/raid/$USER/.cache
export PIP_CACHE_DIR=/raid/$USER/.cache/pip
export PY=$NODE_ROOT/.venv/bin/python
mkdir -p "$NODE_ROOT"
ln -sfn "$REPO/configs" "$NODE_ROOT/configs"
ln -sfn "$REPO/resources" "$NODE_ROOT/resources"
cd "$NODE_ROOT"
export PYTHONPYCACHEPREFIX=$NODE_ROOT/.pycache      # bytecode local do nó (evita .pyc velho via NFS)
