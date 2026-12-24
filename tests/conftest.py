import os
import tempfile
from pathlib import Path

import pytest

# Keep the tests (and the processes they start) away from the user's state cache.
_CACHE = tempfile.TemporaryDirectory(prefix="reward-check-test-")
os.environ["REWARD_CHECK_CACHE"] = _CACHE.name

from reward_check.keyframes import STAGES  # noqa: E402
from reward_check.model import find_model_dir, load_model  # noqa: E402
from reward_check.poses import load_stage  # noqa: E402
from reward_check.render import prepare_gl  # noqa: E402

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
prepare_gl()  # before anything imports mujoco, so the render tests can run headless


@pytest.fixture(scope="session")
def model():
    try:
        find_model_dir()
    except FileNotFoundError as e:
        pytest.exit(f"Go1 model needed for the tests: {e}", returncode=2)
    return load_model()


@pytest.fixture(scope="session")
def stages(model):
    return {name: load_stage(model, name) for name in STAGES}


@pytest.fixture(scope="session")
def static_walk(model):
    """The first walk keyframes, whose step poses had no joint velocities."""
    return load_stage(model, Path(__file__).parent / "fixtures" / "walk_static.yaml")


@pytest.fixture(scope="session")
def examples():
    return lambda name: (EXAMPLES / f"{name}.py").read_text()


@pytest.fixture(scope="session")
def llm_reply():
    return lambda name: (Path(__file__).parent / "fixtures" / "cloud_llm" / f"walk_reward_{name}.reply.md").read_text()


@pytest.fixture(scope="session")
def example_path():
    return lambda name: os.fspath(EXAMPLES / f"{name}.py")


@pytest.fixture(scope="session")
def go1(model):
    """The folder holding go1.xml (the `model` fixture already checked it exists)."""
    return str(find_model_dir())
