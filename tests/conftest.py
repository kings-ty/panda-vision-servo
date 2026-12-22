import pytest

from panda_core.sim import SimScene


@pytest.fixture(scope="session")
def scene():
    s = SimScene()
    yield s
    s.close()
