"""DICOM 書き出しの検証 (中核は読み戻してジオメトリと HU が完全に一致すること)。"""
import dataclasses
import itertools
import re

import numpy as np
import pydicom
import pytest
from pydicom.dataset import validate_file_meta

from app.core import export_dicom

# CT Image IOD の必須属性 (他ソフトで開けるかの最低条件)。Type 1 は値も必要、Type 2 は空でもよい
CT_TYPE1 = ("SOPClassUID SOPInstanceUID StudyInstanceUID SeriesInstanceUID Modality "
            "FrameOfReferenceUID ImageType Rows Columns BitsAllocated BitsStored HighBit "
            "PixelRepresentation SamplesPerPixel PhotometricInterpretation RescaleIntercept "
            "RescaleSlope PixelData").split()
CT_TYPE2 = ("PatientName PatientID PatientBirthDate PatientSex StudyDate StudyTime StudyID "
            "AccessionNumber SeriesNumber InstanceNumber ImagePositionPatient "
            "ImageOrientationPatient PixelSpacing SliceThickness").split()


@pytest.fixture(scope="module")
def exported(merged, tmp_path_factory):
    out = tmp_path_factory.mktemp("dicom_out") / "series"
    info = export_dicom.export_volume_to_dicom(merged, out)
    return info, out, [pydicom.dcmread(str(f)) for f in sorted(out.glob("*.dcm"))]


def test_roundtrip_is_exact(merged, exported, scratch):
    """★ 1 スライス 1 ファイルで、読み戻すとジオメトリも HU も変わらないこと。"""
    info, out, files = exported
    assert info["files"] == len(files) == merged.shape_zyx[0]
    back = export_dicom.read_back_volume(out, scratch)
    assert back.shape_zyx == merged.shape_zyx
    for attr in ("spacing", "origin", "direction"):
        assert np.allclose(getattr(back, attr), getattr(merged, attr), atol=1e-6)
    assert np.allclose(back.world_bounds(), merged.world_bounds(), atol=1e-6)
    assert np.array_equal(np.asarray(back.array), np.asarray(merged.array))


def test_header_identity_and_storage(merged, exported):
    info, _, files = exported
    ds = files[0]
    # 元データそのものと取り違えられないよう DERIVED であること
    assert {"DERIVED", "SECONDARY"} <= set(ds.ImageType)
    assert ds.DerivationDescription and ds.Modality == "CT"
    # 患者・検査は引き継ぎ、シリーズと FrameOfReference は新規
    assert str(ds.PatientID) == "PHANTOM001" and "PHANTOM" in str(ds.PatientName)
    assert ds.StudyInstanceUID == merged.meta["study_uid"]
    assert ds.SeriesInstanceUID == info["series_uid"] != merged.meta.get("series_uid", "")
    assert ds.FrameOfReferenceUID == info["frame_of_reference"]
    # PixelSpacing=[行(y), 列(x)]、16bit 符号なし + intercept で格納
    assert np.isclose(float(ds.PixelSpacing[0]), merged.spacing[1])
    assert np.isclose(float(ds.PixelSpacing[1]), merged.spacing[0])
    assert ds.PixelRepresentation == 0 and ds.pixel_array.min() >= 0
    assert (float(ds.RescaleIntercept), float(ds.RescaleSlope)) == (-1024.0, 1.0)
    missing1 = [t for t in CT_TYPE1 if not hasattr(ds, t) or getattr(ds, t) in (None, "")]
    assert not missing1, f"Type 1 属性が不足: {missing1}"
    assert not [t for t in CT_TYPE2 if not hasattr(ds, t)]


def test_every_slice_is_consistent(merged, exported):
    """ファイルメタが正しく、UID とスライス位置が揃っていること。"""
    _, _, files = exported
    for ds in files[:3]:
        validate_file_meta(ds.file_meta, enforce_standard=True)
        assert ds.file_meta.MediaStorageSOPInstanceUID == ds.SOPInstanceUID
        assert ds.file_meta.TransferSyntaxUID == pydicom.uid.ExplicitVRLittleEndian
    assert len({str(ds.SOPInstanceUID) for ds in files}) == len(files)
    assert len({str(ds.SeriesInstanceUID) for ds in files}) == 1
    assert len({str(ds.FrameOfReferenceUID) for ds in files}) == 1
    z = [float(ds.ImagePositionPatient[2]) for ds in files]
    assert np.allclose(np.diff(z), merged.spacing[2], atol=1e-6)
    assert np.isclose(z[0], merged.origin[2], atol=1e-6)


def test_threshold_option_zeroes_soft_tissue(merged, tmp_path, scratch):
    """閾値を指定すると、それ未満が空気に置き換わること (骨は残る)。"""
    export_dicom.export_volume_to_dicom(merged, tmp_path / "thr", threshold=250)
    arr = np.asarray(export_dicom.read_back_volume(tmp_path / "thr", scratch).array)
    assert arr.max() >= 250
    assert not np.any((arr > -1000) & (arr < 250))


def test_cancel_removes_partial_files(merged, tmp_path):
    calls, out = itertools.count(), tmp_path / "cancelled"     # 4 回目の問い合わせで中断
    assert export_dicom.export_volume_to_dicom(
        merged, out, cancel_cb=lambda: next(calls) >= 3) is None
    assert not list(out.iterdir())


def test_cancel_while_draining(merged, tmp_path):
    """最後のスライスを渡した後の中断でも None を返し、書いたファイルを消すこと。"""
    seen, out = [], tmp_path / "late"
    out.mkdir()
    old = out / "IM00001.dcm"
    old.write_bytes(b"original")
    assert export_dicom.export_volume_to_dicom(
        merged, out, progress_cb=lambda p, _: seen.append(p),
        cancel_cb=lambda: 100 in seen) is None
    assert list(out.iterdir()) == [old] and old.read_bytes() == b"original"


def test_publish_failure_keeps_later_files(merged, tmp_path):
    """先頭の書き出し先がディレクトリでも後続の既存ファイルを壊さない。"""
    first, second = tmp_path / "IM00001.dcm", tmp_path / "IM00002.dcm"
    first.mkdir()
    second.write_bytes(b"original")
    with pytest.raises((PermissionError, IsADirectoryError)):
        export_dicom.export_volume_to_dicom(merged, tmp_path)
    assert set(tmp_path.iterdir()) == {first, second}
    assert first.is_dir() and second.read_bytes() == b"original"


def _existing(folder, names):
    old = {folder / n: n.encode() for n in names}
    for p, data in old.items():
        p.write_bytes(data)
    return old


@pytest.mark.parametrize("names", [("IM00001.dcm", "IM00002.dcm", "IM00003.dcm"),
                                   ("IM00002.dcm", "IM00003.dcm")])
def test_cancel_while_publishing_restores_files(merged, tmp_path, names):
    """置き換えの途中で中断しても、置いた分を消して元のファイルを戻すこと。"""
    old = _existing(tmp_path, names)
    first = tmp_path / "IM00001.dcm"
    placed = lambda: first.is_file() and first.read_bytes() != b"IM00001.dcm"  # noqa: E731
    assert export_dicom.export_volume_to_dicom(merged, tmp_path, cancel_cb=placed) is None
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == old


@pytest.mark.parametrize("calls", [1, 2, 3])      # 退避の直後 / 置いた直後 / 2 枚目の退避の直後
def test_interrupt_while_publishing_restores_files(merged, tmp_path, monkeypatch, calls):
    """名前の変更の合間で割り込まれても、元のファイルを戻し一時ファイルも残さないこと。"""
    old = _existing(tmp_path, ("IM00001.dcm", "IM00002.dcm"))
    replace, count = export_dicom.os.replace, itertools.count(1)

    def flaky(src, dst):
        replace(src, dst)
        if next(count) == calls:
            raise KeyboardInterrupt
    monkeypatch.setattr(export_dicom.os, "replace", flaky)
    with pytest.raises(KeyboardInterrupt):
        export_dicom.export_volume_to_dicom(merged, tmp_path)
    monkeypatch.undo()
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == old


def test_interrupt_while_restoring_finishes_rollback(merged, tmp_path, monkeypatch):
    """戻している最中に割り込まれても、全部戻してから割り込みを伝えること。"""
    old = _existing(tmp_path, ("IM00001.dcm", "IM00002.dcm"))
    (tmp_path / "IM00003.dcm").mkdir()                   # 3 枚目で置き換えに失敗させる
    replace = export_dicom.os.replace

    def flaky(src, dst):
        replace(src, dst)
        if str(src).endswith(".1.bak"):                  # 2 枚目を戻した直後に Ctrl-C
            raise KeyboardInterrupt
    monkeypatch.setattr(export_dicom.os, "replace", flaky)
    with pytest.raises(KeyboardInterrupt):
        export_dicom.export_volume_to_dicom(merged, tmp_path)
    monkeypatch.undo()
    assert {p: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()} == old
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "IM00001.dcm", "IM00002.dcm", "IM00003.dcm"]


@pytest.mark.parametrize("names", [("IM00001.dcm", "IM00003.dcm"), ("IM00003.dcm",)])
def test_publish_failure_midway_restores_files(merged, tmp_path, names):
    """途中の書き出し先で失敗しても、先に置いた分を消して元のファイルを戻すこと。"""
    old = _existing(tmp_path, names)
    (tmp_path / "IM00002.dcm").mkdir()
    with pytest.raises((PermissionError, IsADirectoryError)):
        export_dicom.export_volume_to_dicom(merged, tmp_path)
    assert {p: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()} == old
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted({*names, "IM00002.dcm"})


def test_failure_keeps_existing_files(merged, tmp_path, monkeypatch):
    """書き出しに失敗しても、この呼び出しが開いていない既存ファイルは消さないこと。"""
    old = {tmp_path / n: n.encode() for n in ("IM00001.dcm", "IM00002.dcm", "keep.txt")}
    for p, data in old.items():
        p.write_bytes(data)
    monkeypatch.setattr(export_dicom, "_stored_pixels", lambda *_: 1 / 0)    # 画素の変換で失敗
    with pytest.raises(ZeroDivisionError):
        export_dicom.export_volume_to_dicom(merged, tmp_path)
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == old


def test_non_contiguous_volume(volumes, tmp_path, scratch):
    """転置などで C 連続でないボリュームも、元と同じ値で書き出せること。"""
    va = volumes[0]
    vol = dataclasses.replace(va, array=np.asarray(va.array).transpose(0, 2, 1), path=None)
    export_dicom.export_volume_to_dicom(vol, tmp_path / "t")
    back = export_dicom.read_back_volume(tmp_path / "t", scratch)
    assert np.array_equal(np.asarray(back.array), vol.array)


def test_folder_naming(merged, volumes, tmp_path):
    a = export_dicom.unique_dir(tmp_path, "series")
    b = export_dicom.unique_dir(tmp_path, "series")
    assert a != b and a.exists() and b.exists()
    # 日本語名から数字だけ残った "1_3" のような名前を作らないこと
    assert export_dicom.sanitize_name("結合結果 #1 (3 シリーズ)") == "MERGED"
    assert export_dicom.sanitize_name("結合結果") == "MERGED"
    assert export_dicom.sanitize_name("CT_head-01") == "CT_head-01"
    name = export_dicom.dicom_folder_name(merged)
    assert name.startswith("MERGED_CT_2series_") and re.fullmatch(r"[A-Za-z0-9._-]+", name)
    plain = export_dicom.dicom_folder_name(volumes[0])
    assert re.fullmatch(r"[A-Za-z0-9._-]+", plain) and len(plain) > 8
