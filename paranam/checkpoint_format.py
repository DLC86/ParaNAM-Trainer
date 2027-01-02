"""Torch-free recognition of resume checkpoint formats.

Three formats share the ``resume-*.ckpt`` name:

* cpugrad/native: a NumPy ``savez`` archive (``w0.npy``, ``epoch.npy``, ...),
  written by the native worker and by checkpoint conversion;
* safe PyTorch: ParaNAM's JSON + safetensors ZIP (see ``safe_checkpoint``),
  written by the legacy Lightning worker;
* legacy PyTorch: a ``torch.save`` ZIP containing ``data.pkl``, written by
  older Lightning versions.  It is only ever read through the restricted
  ``weights_only`` loader in ``safe_checkpoint``.

Recognition is by archive contents, never by the job's selected device:
every device runs cpugrad now, but a checkpoint restored from a cloud
archive or left by a pre-cpugrad job may still be in a PyTorch format.
"""
import zipfile

from .safe_checkpoint import MAGIC, TENSORS


def native_file(path):
    """True for a cpugrad/native checkpoint, False for a PyTorch one.

    Raises ValueError for an archive that is neither, so a corrupt or
    foreign file is never silently treated as resumable state.
    """
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if "w0.npy" in names and "epoch.npy" in names:
            return True
        if sorted(names) == sorted([MAGIC, TENSORS]):
            return False
        if any(name == "data.pkl" or name.endswith("/data.pkl") for name in names):
            return False
    raise ValueError(f"Unrecognized checkpoint format: {path.name}")
