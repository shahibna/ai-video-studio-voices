# AI Video Studio – voice packs

Offline text-to-speech model packs that the AI Video Studio app downloads on
first use. Each archive is pinned by SHA-256 in the app
(`apps/studio/lib/engines/tts/voice_catalog.dart`).

| Pack | Voices | Source | Licence |
|---|---|---|---|
| `vits-ai4bharat-bn.tar.bz2` | Bangla female (sid 1), Bangla male (sid 2) | AI4Bharat Indic-TTS v1 Bengali FastPitch + HiFi-GAN (github.com/AI4Bharat/Indic-TTS, release v1-checkpoints-release) | MIT (AI4Bharat). Data: Indic TTS database, IIT Madras / TDIL, MeitY |
| `vits-coqui-bn-custom_male.tar.bz2` | Bangla male (sid 0) | Coqui TTS `tts_models/bn/custom/vits_male` by Mobassir Hossen (comprehensive-bangla-tts) | Apache-2.0 (model), MIT (code). Data: Indic TTS, IIT Madras |

## How the packs were made

The original PyTorch checkpoints were loaded with `torch.load(weights_only=True)`
and exported to ONNX with the same input/output layout as Coqui VITS models
(`input`, `input_lengths`, `scales`, `sid` → `output`), so that
sherpa-onnx can run them with its Coqui VITS front end. The AI4Bharat model's
acoustic model (FastPitch) and vocoder (HiFi-GAN) are joined in one graph.
ONNX output matches PyTorch to within 2e-4.
