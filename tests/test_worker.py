"""Escolha de GPU do executor da fila (slurm/dgx/worker.py): onde cabe e a reserva para tarefas grandes."""
import importlib.util
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def worker(tmp_path, monkeypatch):
    for k, v in {"REPO": ROOT, "SHARED": tmp_path / "shared", "NODE_ROOT": tmp_path / "node", "PY": "python"}.items():
        monkeypatch.setenv(k, str(v))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,7")
    monkeypatch.delenv("MG_MAX_PER_GPU", raising=False)
    spec = importlib.util.spec_from_file_location("worker_sob_teste", ROOT / "slurm" / "dgx" / "worker.py")
    w = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(w)
    w.GPU_GB = 80  # independe do nome do nó
    return w


def task(mem, exclusive=False):
    return {"id": f"t{mem}", "mem_gb": mem, "exclusive": exclusive}


def test_cabe_na_gpu_de_menos_memoria(worker):
    load = {"1": [task(30)], "7": [task(14)]}
    assert worker.choose_gpu(task(20), load, {}, set()) == ("7", None)


def test_limites_de_memoria_de_vagas_e_exclusiva(worker):
    full = {"1": [task(14)] * 3, "7": [task(70)]}
    assert worker.choose_gpu(task(14), full, {}, set()) == (None, "7")  # GPU 1 sem vaga, GPU 7 sem memória
    assert worker.choose_gpu(task(14), {"1": [task(14)], "7": [task(10, exclusive=True)]}, {}, set()) == ("1", None)
    assert worker.choose_gpu(task(30, exclusive=True), {"1": [task(14)], "7": []}, {}, set()) == ("7", None)
    assert worker.choose_gpu(task(20), {"1": [task(14)], "7": []}, {"7": 70.0}, set()) == ("1", None)  # terceiros


def test_tarefa_grande_reserva_a_gpu_de_menos_tarefas(worker):
    load = {"1": [task(14)] * 3, "7": [task(14), task(20)]}
    gpu, hold = worker.choose_gpu(task(64), load, {}, set())
    assert gpu is None and hold == "7"
    # a reservada fica fora para as próximas, mesmo as pequenas que caberiam nela
    assert worker.choose_gpu(task(14), load, {}, {"7"})[0] is None
    # quando a reservada esvazia, a grande entra nela
    assert worker.choose_gpu(task(64), {"1": load["1"], "7": []}, {}, set()) == ("7", None)


def test_sem_reserva_se_nunca_caberia(worker):
    assert worker.choose_gpu(task(90), {"1": [], "7": []}, {}, set()) == (None, None)
    assert worker.choose_gpu(task(50), {"1": [], "7": [task(14)]}, {"1": 40.0, "7": 40.0}, set()) == (None, None)
