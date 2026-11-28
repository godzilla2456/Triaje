import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.demo import EJEMPLOS  # noqa: E402
from src.modelo import ModeloTriaje  # noqa: E402


@pytest.fixture(scope="session")
def modelo():
    return ModeloTriaje()


@pytest.fixture()
def ejemplos():
    return {k: dict(v) for k, v in EJEMPLOS.items()}


@pytest.fixture()
def ruta_db(tmp_path):
    return tmp_path / "triaje_test.db"
