import pathlib
import pytest

from backend import database as db
from backend.demo import DemoDiarizer, DemoTranscriber
from backend.models import Settings
from backend.pipeline import PipelineRun


@pytest.fixture()
def settings(tmp_path):
    s = Settings(data_dir=tmp_path)
    s.ensure_dirs()
    db.init_db(s.db_path)
    return s


@pytest.fixture()
def conn(settings):
    c = db.connect(settings.db_path)
    yield c
    c.close()


@pytest.fixture()
def demo_session(settings, conn):
    """A completed session produced by the DEMO adapters (synthetic data, used only to exercise the code)."""
    db.create_session(conn, "s1", "demo.wav", audio_duration_s=60.0, audio_format="wav")
    PipelineRun(settings, "s1", pathlib.Path("unused.wav"), 60.0, DemoTranscriber(), DemoDiarizer()).run()
    return "s1"
