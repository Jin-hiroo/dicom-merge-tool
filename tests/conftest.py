import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core import blend, dicom_io, resample      # noqa: E402
from app.core.transform import RigidTransform       # noqa: E402
from tests.make_phantom import build                # noqa: E402


@pytest.fixture(scope="session")
def phantom(tmp_path_factory):
    """セッション中 1 回だけ合成 DICOM を生成する。"""
    return build(tmp_path_factory.mktemp("phantom"))


@pytest.fixture(scope="session")
def scratch(tmp_path_factory):
    return tmp_path_factory.mktemp("scratch")


@pytest.fixture(scope="session")
def volumes(phantom, scratch):
    return tuple(dicom_io.load_series(dicom_io.scan_folder(phantom[k])[0], scratch)
                 for k in ("folder_a", "folder_b"))


@pytest.fixture(scope="session")
def truth(phantom):
    """B を正解の位置へ戻す 4x4。"""
    c = phantom["correction"]
    return RigidTransform(tx=c[0], ty=c[1], tz=c[2]).matrix()


@pytest.fixture(scope="session")
def merged(volumes, truth, scratch):
    """正解の変換で feather 融合した結果 (書き出し・セッションの試験で共有する)。"""
    return resample.merge_volumes(*volumes, truth, mode=blend.MODE_FEATHER,
                                  scratch_dir=scratch)[0]
