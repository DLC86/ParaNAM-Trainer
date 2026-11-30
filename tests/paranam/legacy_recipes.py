"""Historical saved preferences, not selectable training presets."""
import json
from pathlib import Path

def legacy_hyperwavenet_preset():
    return json.loads((Path(__file__).parent / "fixtures/legacy-hyperwavenet-preset.json").read_text())
