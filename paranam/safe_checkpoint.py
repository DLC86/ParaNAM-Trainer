"""Non-executable training checkpoints: JSON + safetensors inside ZIP."""
import base64
import collections
import json
import math
from pathlib import Path, PurePath
import re
import zipfile

MAGIC = "paranam-checkpoint-v1.json"
TENSORS = "tensors.safetensors"


def save_checkpoint(state, path):
    import numpy as np
    import torch
    from safetensors.torch import save

    tensors = {}

    def encode(value):
        if isinstance(value, torch.Tensor):
            key = str(len(tensors))
            tensors[key] = value.detach().cpu().contiguous().clone()
            return ["tensor", key]
        if isinstance(value, np.ndarray):
            if value.dtype.hasobject or value.dtype.fields or value.dtype.kind not in "biufc":
                raise ValueError("Unsupported checkpoint NumPy dtype")
            return ["array", value.dtype.str, list(value.shape),
                    base64.b64encode(value.tobytes(order="C")).decode("ascii")]
        if isinstance(value, np.generic):
            return encode(value.item())
        if value is None or type(value) in (str, bool, int):
            return value
        if isinstance(value, float):
            return value if math.isfinite(value) else ["float", str(value)]
        if isinstance(value, torch.dtype):
            return ["dtype", str(value).removeprefix("torch.")]
        if isinstance(value, torch.device):
            return ["device", str(value)]
        if isinstance(value, PurePath):
            return ["path", str(value)]
        if isinstance(value, dict):
            pairs = [[encode(k), encode(v)] for k, v in value.items()]
            if isinstance(value, collections.OrderedDict):
                return ["ordered", pairs, encode(getattr(value, "_metadata", None))]
            return ["dict", pairs]
        if isinstance(value, tuple):
            return ["tuple", [encode(v) for v in value]]
        if isinstance(value, list):
            return ["list", [encode(v) for v in value]]
        if isinstance(value, set):
            return ["set", [encode(v) for v in value]]
        raise ValueError(f"Unsupported checkpoint value type: {type(value).__name__}")

    metadata = json.dumps(encode(state), allow_nan=False, separators=(",", ":")).encode()
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr(MAGIC, metadata)
        archive.writestr(TENSORS, save(tensors))


def load_checkpoint(path, map_location="cpu", *, weights_only=True):
    import torch
    import numpy as np
    from safetensors.torch import load

    if weights_only is not True:
        raise ValueError("Unrestricted checkpoint loading is disabled")
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if MAGIC not in names:
            version = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)(?:\+[^ ]+)?", str(torch.__version__))
            if version is None or tuple(map(int, version.groups())) < (2, 10, 0):
                raise ValueError("Legacy checkpoint requires PyTorch 2.10+; migrate on a supported runtime")
            if not any(n.endswith("/data.pkl") for n in names):
                raise ValueError("Unknown checkpoint format")
            return torch.load(path, map_location=map_location, weights_only=True)
        if sorted(names) != sorted([MAGIC, TENSORS]):
            raise ValueError("Invalid safe checkpoint archive")
        metadata = json.loads(archive.read(MAGIC))
        tensors = load(archive.read(TENSORS))

    def decode(value):
        if value is None or type(value) in (str, bool, int, float):
            return value
        if not isinstance(value, list) or not value:
            raise ValueError("Invalid checkpoint metadata")
        tag, *args = value
        if tag == "tensor" and len(args) == 1:
            tensor = tensors[args[0]]
            return tensor if map_location is None else tensor.to(map_location)
        if tag == "float" and args in (["inf"], ["-inf"], ["nan"]):
            return float(args[0])
        if tag == "dtype" and len(args) == 1:
            dtype = getattr(torch, args[0], None)
            if isinstance(dtype, torch.dtype):
                return dtype
        if tag == "device" and len(args) == 1:
            return torch.device(args[0])
        if tag == "path" and len(args) == 1:
            return Path(args[0])
        if tag == "array" and len(args) == 3:
            dtype = np.dtype(args[0])
            if dtype.hasobject or dtype.fields or dtype.kind not in "biufc":
                raise ValueError("Unsupported NumPy dtype")
            return np.frombuffer(base64.b64decode(args[2], validate=True), dtype=dtype).copy().reshape(args[1])
        if tag in ("dict", "ordered") and len(args) == (2 if tag == "ordered" else 1):
            pairs = [(decode(k), decode(v)) for k, v in args[0]]
            result = collections.OrderedDict(pairs) if tag == "ordered" else dict(pairs)
            if tag == "ordered" and args[1] is not None:
                result._metadata = decode(args[1])
            return result
        if tag in ("list", "tuple", "set") and len(args) == 1:
            return {"list": list, "tuple": tuple, "set": set}[tag](decode(v) for v in args[0])
        raise ValueError("Unknown checkpoint metadata tag")

    state = decode(metadata)
    if not isinstance(state, dict):
        raise ValueError("Checkpoint root must be a mapping")
    return state


def checkpoint_io():
    from pytorch_lightning.plugins.io import CheckpointIO
    class SafeCheckpointIO(CheckpointIO):
        def save_checkpoint(self, checkpoint, path, storage_options=None):
            if storage_options is not None:
                raise ValueError("Only local checkpoint storage is supported")
            save_checkpoint(checkpoint, path)

        def load_checkpoint(self, path, map_location=None, **kwargs):
            # Lightning versions differ in the weights_only argument; the
            # storage backend always enforces the restricted loader.
            return load_checkpoint(path, map_location="cpu")

        def remove_checkpoint(self, path):
            Path(path).unlink(missing_ok=True)
    return SafeCheckpointIO()


def load_model(cls, path, config):
    checkpoint = load_checkpoint(path)
    model = cls(**cls.parse_config(config))
    model.on_load_checkpoint(checkpoint)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model
