import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "alaric"))

import convert_poses  # noqa: E402
from library import Library  # noqa: E402
from poses import write_arc_file  # noqa: E402


def _library(rotamers, ends):
    return Library(
        sequence="AA",
        coordinates=np.empty((len(ends), 0, 3)),
        nprimary=len(ends),
        template=np.empty(0),
        atom_mask=None,
        conformer_mask=None,
        replacement_mask=None,
        conformer_mapping=None,
        rotaconformers=rotamers,
        rotaconformers_index=np.array(ends, dtype=np.uint64),
    )


def _write_pool(path, index, rows):
    write_arc_file(
        path,
        np.array([index, 0, -index], dtype=np.int16),
        np.array([[0, -1, 0]], dtype=np.int16),
        np.array([len(rows)], dtype=np.uint32),
        np.array(rows, dtype=np.uint16),
        bucket_size=2,
    )


@pytest.mark.parametrize("as_matrices", [False, True])
def test_convert_preserves_pose_order_and_rotation_convention(tmp_path, monkeypatch, as_matrices):
    vectors = np.array([[0, 0, 0.25], [0, 0.5, 0], [0.75, 0, 0]], dtype=np.float32)
    rotamers = Rotation.from_rotvec(vectors).as_matrix() if as_matrices else vectors
    library = _library(rotamers, [2, 2, 3])
    monkeypatch.setattr(convert_poses, "_load_library", lambda *_: library)
    _write_pool(tmp_path / "poses-1.arc", 1, [(2, 0, 0), (0, 1, 0)])
    _write_pool(tmp_path / "poses-2.arc.zst", 2, [(0, 0, 0), (2, 0, 0)])

    expected_conf = np.array([2, 0, 0, 2], dtype=np.int32)
    expected_dofs = np.column_stack((
        -vectors[[2, 1, 0, 2]],
        np.array([[2, -1, -2], [2, -1, -2], [4, -1, -4], [4, -1, -4]])
        * convert_poses.GRID_SPACING,
    ))
    for pose_range, indices, rows in (
        (None, None, [0, 1, 2, 3]),
        ((2, 3), None, [1, 2]),
        (None, np.array([3, 0, 3, 1]), [3, 0, 3, 1]),
        (None, np.array([], dtype=np.int64), []),
    ):
        dofs, conf = convert_poses.convert_arc_dir(tmp_path, pose_range, "AA", pose_indices=indices)
        assert dofs.dtype == np.float64
        assert conf.dtype == np.int32
        np.testing.assert_allclose(dofs, expected_dofs[rows], atol=1e-14)
        np.testing.assert_array_equal(conf, expected_conf[rows])


def test_convert_rejects_rotamer_index_from_next_conformer(tmp_path, monkeypatch):
    library = _library(np.zeros((3, 3), dtype=np.float32), [2, 3])
    monkeypatch.setattr(convert_poses, "_load_library", lambda *_: library)
    _write_pool(tmp_path / "poses-1.arc", 1, [(0, 2, 0)])

    with pytest.raises(ValueError, match=r"Rotamer index 2 out of range for conformer 0"):
        convert_poses.convert_arc_dir(tmp_path, None, "AA")
