"""Live typed training checkpoint ABI and transactional restore coverage."""
import numpy as np
import pytest

from paranam import gpugrad_model as gm
from paranam.native_checkpoint_io import (
    NativeCheckpoint, write_training_checkpoint, read_training_clocks,
    restore_training_tensors, restore_inactive_clocks, restore_gradient_guard,
    replace_checkpoint_field,
)
from paranam.training_strategies import GradientGuard


@pytest.fixture
def library():
    if not gm.cpu_available():
        pytest.skip("PNAM-Engine CPU library unavailable")
    return gm._library(gm.cpu_library_path())


def test_native_training_checkpoint_transaction(library,tmp_path):
    rng=np.random.default_rng(42)
    params=[rng.normal(size=s).astype(np.float32) for s in ((8,8,6),(16,3),(6,))]
    moments=[(rng.normal(size=p.shape).astype(np.float32),rng.random(p.shape).astype(np.float32)) for p in params]
    averages=[p*2 for p in params]
    meta=dict(history='{"name":"Carmelò 🎸"}',frontier='{"full":[],"lite":[]}',normalization=.123,
              inactive_adam_steps=np.array([-1,11],np.int64),guard_typical=np.array([.1,.2]),
              guard_seen=np.array([3,5],np.uint64),unknown=np.array([7,9],np.uint16))
    expected=dict(meta,epoch=12,step=34,schedule_step=37,best=.02,lite_best=.03,average_count=11)
    for i,(p,(m,v),a) in enumerate(zip(params,moments,averages)):
        expected.update({f"w{i}":p,f"m{i}":m,f"v{i}":v,f"average_w{i}":a})
    path=tmp_path/"checkpoint.🎸.ckpt"
    old=tmp_path/"old.ckpt"
    write_training_checkpoint(path,meta,params,moments,epoch=12,step=34,schedule_step=37,
                              best=.02,lite_best=.03,average_count=11,averages=averages,library=library)

    def verify_archive(file,values):
        with np.load(file,allow_pickle=False) as reader:
            assert set(reader.files)==set(values)
            for key,source in values.items():
                np.testing.assert_array_equal(reader[key],np.asarray(source))
                assert reader[key].dtype==np.asarray(source).dtype

    def verify_restore(file,values):
        dst=[np.zeros_like(p) for p in params]
        mm=[(p.copy(),p.copy()) for p in dst]
        aa=[p.copy() for p in dst]
        with NativeCheckpoint(file,library=library) as state:
            c=read_training_clocks(state)
            assert (c.epoch,c.step,c.schedule_step,c.average_count)==(12,34,37,11)
            restore_training_tensors(state,dst,mm,aa)
            np.testing.assert_array_equal(restore_inactive_clocks(state,34,2),meta["inactive_adam_steps"])
            guard=GradientGuard(True)
            restore_gradient_guard(state,guard)
            np.testing.assert_array_equal(guard.typical,meta["guard_typical"])
            np.testing.assert_array_equal(guard.seen,meta["guard_seen"])
        for i,(p,(m,v),a) in enumerate(zip(dst,mm,aa)):
            for key,value in zip(("w","m","v","average_w"),(p,m,v,a)):
                np.testing.assert_array_equal(value,np.asarray(values[key+str(i)],np.float32))

    verify_archive(path,expected)
    verify_restore(path,expected)
    with old.open("wb") as stream:
        np.savez(stream,**expected)
    verify_restore(old,expected)
    legacy=dict(expected,w0=np.asfortranarray(params[0].astype(">f8")),
                m1=moments[1][0].astype(np.float16))
    with old.open("wb") as stream:
        np.savez(stream,**legacy)
    verify_restore(old,legacy)
    replace_checkpoint_field(path,"history","[]",library=library)
    expected["history"]="[]"
    verify_archive(path,expected)
    before=path.read_bytes()
    with pytest.raises(RuntimeError):
        write_training_checkpoint(path,meta,params,[(m,-v) for m,v in moments],epoch=12,
                                  step=34,schedule_step=37,best=.02,lite_best=.03,library=library)
    assert path.read_bytes()==before
    with old.open("wb") as stream:
        np.savez(stream,**dict(expected,v2=np.zeros((1,6),np.float32)))
    dst=[np.full_like(p,77) for p in params]
    mm=[(p.copy(),p.copy()) for p in dst]
    with NativeCheckpoint(old,library=library) as state:
        with pytest.raises(RuntimeError):
            restore_training_tensors(state,dst,mm)
    for p,(m,v) in zip(dst,mm):
        assert np.all(p==77) and np.all(m==77) and np.all(v==77)
    write_training_checkpoint(path,{"history":"[]"},params,(),epoch=0,step=0,schedule_step=0,
                              best=np.inf,lite_best=np.inf,initial=True,library=library)
    with np.load(path,allow_pickle=False) as reader:
        for i,p in enumerate(params):
            np.testing.assert_array_equal(reader[f"w{i}"],p)
            assert not np.any(reader[f"m{i}"]) and not np.any(reader[f"v{i}"])
    assert not list(tmp_path.glob(".pnam-checkpoint-*"))
