"""剛体変換の検証。"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from app.core.transform import RigidTransform, UndoStack, initial_placement, inv44


@pytest.mark.parametrize("kw, point, expected", [
    ({}, (1.0, 2.0, 3.0), (1.0, 2.0, 3.0)),
    ({"tx": 3.0, "ty": -2.0, "tz": 7.5}, (1.0, 1.0, 1.0), (4.0, -1.0, 8.5)),
    # 中心まわりに回る = 中心点が動かない
    ({"rz": 90.0, "center": (10.0, 20.0, 30.0)}, (10.0, 20.0, 30.0), (10.0, 20.0, 30.0)),
    ({"rz": 90.0}, (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
])
def test_matrix_moves_points(kw, point, expected):
    m = RigidTransform(**kw).matrix()
    assert np.allclose((m @ [*point, 1.0])[:3], expected, atol=1e-9)


def test_rotation_stays_orthonormal_and_inverts():
    assert np.allclose(RigidTransform().matrix(), np.eye(4))
    t = RigidTransform(tx=5, ty=-3, tz=2, rx=33, ry=-77, rz=125, center=(1.0, 2.0, 3.0))
    r = t.matrix()[:3, :3]
    assert np.allclose(r @ r.T, np.eye(3), atol=1e-9)
    assert np.isclose(np.linalg.det(r), 1.0)
    assert np.allclose(t.matrix() @ inv44(t.matrix()), np.eye(4), atol=1e-9)


def test_undo_redo():
    s = UndoStack()
    s.push({"tx": 0.0})
    s.push({"tx": 1.0})
    assert s.undo({"tx": 2.0}) == {"tx": 1.0}
    assert s.undo({"tx": 1.0}) == {"tx": 0.0}
    assert s.undo({"tx": 0.0}) is None
    assert s.redo({"tx": 0.0}) == {"tx": 1.0}


def test_initial_placement_centroid(volumes):
    va, vb = volumes
    m = initial_placement(va, vb, "centroid")
    assert np.allclose(va.center_world(), vb.center_world(m), atol=1e-6)


def test_inv44_matches_numpy_and_rejects_singular():
    rng = np.random.default_rng(0)
    for _ in range(20):
        m = np.eye(4)
        m[:3] = rng.normal(size=(3, 4))
        if abs(np.linalg.det(m[:3, :3])) > 1e-6:
            assert np.allclose(inv44(m), np.linalg.inv(m), atol=1e-9)
    with pytest.raises(np.linalg.LinAlgError):
        inv44(np.diag([0.0, 0.0, 0.0, 1.0]))


def test_inv44_avoids_lapack_in_thread():
    """★ スレッド内で落ちないこと (np.linalg.inv は QThread の既定スタックで SIGBUS になる)。"""
    with ThreadPoolExecutor(1) as pool:
        r = pool.submit(inv44, RigidTransform(tx=1.0, ty=2.0, tz=3.0).matrix()).result()
    assert np.allclose(r[:3, 3], [-1.0, -2.0, -3.0])
