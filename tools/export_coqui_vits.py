"""Export a Coqui TTS VITS checkpoint (characters, no phonemes) to a sherpa-onnx pack.

Usage: python export_coqui_vits.py <checkpoint dir with config.json + model_file.pth> <out dir>
"""
import sys

import onnx
import torch

_torch_load = torch.load
# Only tensors and plain containers: never run code from the checkpoint file.
torch.load = lambda *a, **k: _torch_load(*a, **{**k, "weights_only": True})

from TTS.tts.configs.vits_config import VitsConfig  # noqa: E402
from TTS.tts.models.vits import Vits  # noqa: E402


def main(src: str, out: str) -> None:
    config = VitsConfig()
    config.load_json(f"{src}/config.json")
    vits = Vits.init_from_config(config)
    assert vits.config.use_phonemes is False
    vits.load_checkpoint(config, f"{src}/model_file.pth")
    vits.export_onnx(output_path=f"{out}/model.onnx", verbose=False)
    c = vits.tokenizer.characters
    meta = {
        "model_type": "vits", "comment": "coqui", "language": "Bangla", "frontend": "characters",
        "add_blank": int(vits.config.add_blank), "blank_id": c.blank_id, "n_speakers": 0,
        "use_eos_bos": int(vits.tokenizer.use_eos_bos), "bos_id": c.bos_id, "eos_id": c.eos_id,
        "pad_id": c.pad_id, "sample_rate": int(vits.ap.sample_rate),
    }
    model = onnx.load(f"{out}/model.onnx")
    for k, v in meta.items():
        p = model.metadata_props.add()
        p.key, p.value = k, str(v)
    onnx.save(model, f"{out}/model.onnx")
    with open(f"{out}/tokens.txt", "w", encoding="utf-8") as f:
        for token, idx in c._char_to_id.items():
            f.write(f"{token} {idx}\n")
    print(meta)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
