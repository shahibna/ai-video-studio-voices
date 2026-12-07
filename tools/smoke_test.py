"""Speak one Bangla sentence with each exported pack through sherpa-onnx.

Usage: python smoke_test.py <pack dir>:<speaker id> ...
"""
import sys

import numpy as np
import sherpa_onnx

for arg in sys.argv[1:]:
    folder, sid = arg.rsplit(":", 1)
    cfg = sherpa_onnx.OfflineTtsConfig(model=sherpa_onnx.OfflineTtsModelConfig(
        vits=sherpa_onnx.OfflineTtsVitsModelConfig(model=f"{folder}/model.onnx", tokens=f"{folder}/tokens.txt"),
        num_threads=2))
    audio = sherpa_onnx.OfflineTts(cfg).generate("ছোট্ট এক গ্রামে থাকত রায়হান।", sid=int(sid), speed=1.0)
    samples = np.array(audio.samples)
    seconds = len(samples) / audio.sample_rate
    print(folder, sid, f"{seconds:.2f}s", float(np.abs(samples).max()))
    assert 1.0 < seconds < 6.0 and np.abs(samples).max() > 0.05
