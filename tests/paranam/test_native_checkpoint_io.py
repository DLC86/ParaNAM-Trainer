"""Live Engine NPZ ABI, historical NumPy interoperability and corrupt-file tests."""
import io
import struct
import zipfile

import numpy as np
import pytest

from paranam import gpugrad_model as gm
from paranam.native_checkpoint_io import NativeCheckpoint, write_checkpoint


@pytest.fixture
def library():
    if not gm.cpu_available():
        pytest.skip("PNAM-Engine CPU library unavailable")
    return gm._library(gm.cpu_library_path())


def fixture_state():
    rng = np.random.default_rng(42)
    return dict(epoch=11, step=333, schedule_step=340, best=float("inf"),
                normalization=.1234, history='[{"epoch":1,"name":"Carmelò 🎸"}]',
                frontier='{"full":[],"lite":[]}',
                w0=rng.normal(size=(8,8,6)).astype(np.float32),
                m0=rng.normal(size=(8,8,6)).astype(np.float32),
                v0=np.abs(rng.normal(size=(8,8,6))).astype(np.float32),
                average_w0=np.ones((8,8,6),np.float32), average_count=23,
                guard_typical=np.array([.1,.2],np.float64), guard_seen=np.array([3,5],np.uintp),
                inactive_adam_steps=np.array([-1,11],np.int64), empty=np.empty(0,np.float64),
                boolean=np.bool_(True), bytes=np.bytes_(b"xyz"),
                f_order=np.asfortranarray(np.arange(12,dtype=np.float32).reshape(3,4)),
                strided=np.arange(50,dtype=np.float32)[::2], big=np.arange(12,dtype=">i4"))


def assert_state(reader, expected):
    assert set(reader.files) == set(expected)
    for name,value in expected.items():
        value = np.asarray(value)
        actual = reader[name]
        assert actual.dtype == value.dtype
        assert actual.shape == value.shape
        np.testing.assert_array_equal(actual,value)
        assert actual.tobytes() == value.tobytes()


def test_native_npz_cross_compatibility(library,tmp_path):
    old,new=tmp_path/"vecchio.謎.ckpt",tmp_path/"nuovo.🎸.ckpt"
    state=fixture_state()
    with old.open("wb") as stream:
        np.savez(stream,**state)
    with NativeCheckpoint(old,library=library) as reader:
        assert_state(reader,state)
    write_checkpoint(new,state,library=library)
    with np.load(new,allow_pickle=False) as reader:
        assert_state(reader,state)
    with NativeCheckpoint(new,library=library) as reader:
        assert_state(reader,state)
        restored=dict(reader)
    # Returned arrays remain valid after closing the engine handle.
    restored["history"]='[{"epoch":12}]'
    write_checkpoint(old,restored,library=library)
    with np.load(old,allow_pickle=False) as reader:
        assert_state(reader,restored)
    with zipfile.ZipFile(old) as archive:
        assert archive.testzip() is None


@pytest.mark.parametrize("version", [(1,0),(2,0),(3,0)])
def test_numpy_header_versions(library,tmp_path,version):
    path=tmp_path/"version.ckpt"
    expected=np.arange(12,dtype=np.float32).reshape(3,4)
    data=io.BytesIO()
    np.lib.format.write_array(data,expected,version=version,allow_pickle=False)
    with zipfile.ZipFile(path,"w",compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("w0.npy",data.getvalue())
    with NativeCheckpoint(path,library=library) as reader:
        np.testing.assert_array_equal(reader["w0"],expected)


def test_native_checkpoint_rejects_bad_archive_and_preserves_previous(library,tmp_path):
    path=tmp_path/"resume-0.ckpt"
    expected=fixture_state()
    write_checkpoint(path,expected,library=library)
    before=path.read_bytes()
    for bad in ({"bad/key":np.zeros(1)}, {"object":np.array([{}],object)},
                {"complex":np.ones(1,np.complex64)}):
        with pytest.raises((ValueError,RuntimeError)):
            write_checkpoint(path,bad,library=library)
        assert path.read_bytes()==before

    # Corrupt a single float byte without changing the ZIP CRC.
    raw=bytearray(before)
    with zipfile.ZipFile(path) as archive:
        info=archive.getinfo("w0.npy")
    offset=info.header_offset
    nl,el=struct.unpack_from("<HH",raw,offset+26)
    offset+=30+nl+el
    header=struct.unpack_from("<H",raw,offset+8)[0]
    raw[offset+10+header]^=1
    bad=tmp_path/"bad.ckpt"
    bad.write_bytes(raw)
    with NativeCheckpoint(bad,library=library) as reader:
        with pytest.raises(RuntimeError,match="CRC"):
            reader["w0"]
    for raw in (before[:-20],b"",b"not an archive"):
        bad.write_bytes(raw)
        with pytest.raises(RuntimeError):
            NativeCheckpoint(bad,library=library)
    with bad.open("wb") as stream:
        np.savez_compressed(stream,**expected)
    with pytest.raises(RuntimeError,match="Unsupported"):
        NativeCheckpoint(bad,library=library)
    with NativeCheckpoint(path,library=library) as reader:
        assert_state(reader,expected)
