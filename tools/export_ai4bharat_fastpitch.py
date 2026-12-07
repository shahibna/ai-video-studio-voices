"""Export AI4Bharat Indic-TTS Bengali FastPitch + HiFi-GAN to one ONNX graph
that sherpa-onnx runs as a Coqui VITS model (input, input_lengths, scales, sid -> output).

Usage: python export_ai4bharat_fastpitch.py <unzipped bn dir> <out dir>
The script writes fastpitch/config_fixed.json (speakers_file path) next to the checkpoint.
It checks that ONNX output matches PyTorch.
"""
import torch, onnx, json, sys, numpy as np
B0 = sys.argv[1].rstrip("/") + "/"
_c = json.load(open(B0 + "fastpitch/config.json"))
_c["speakers_file"] = _c["model_args"]["speakers_file"] = B0 + "fastpitch/speakers.pth"
json.dump(_c, open(B0 + "fastpitch/config_fixed.json", "w"), ensure_ascii=False)
_orig = torch.load
torch.load = lambda *a, **k: _orig(*a, **{**k, "weights_only": True})
from TTS.utils.synthesizer import Synthesizer
out = sys.argv[2]
B = sys.argv[1].rstrip("/") + "/"
syn = Synthesizer(tts_checkpoint=B+"fastpitch/best_model.pth", tts_config_path=B+"fastpitch/config_fixed.json",
    tts_speakers_file=B+"fastpitch/speakers.pth", vocoder_checkpoint=B+"hifigan/best_model.pth",
    vocoder_config=B+"hifigan/config.json", use_cuda=False)
tts, voc = syn.tts_model.eval(), syn.vocoder_model.eval()
print("tts ap signal_norm", tts.ap.signal_norm, "voc signal_norm", syn.vocoder_config.audio.signal_norm)
print("speakers", tts.speaker_manager.name_to_id)
voc.remove_weight_norm() if hasattr(voc, "remove_weight_norm") else None

class SimpleMHA(torch.nn.Module):
    """Same maths as nn.MultiheadAttention (eval, no dropout), written so ONNX keeps shapes dynamic."""
    def __init__(s, m):
        super().__init__()
        s.h = m.num_heads; s.w = m.in_proj_weight; s.b = m.in_proj_bias; s.out = m.out_proj
    def forward(s, q, k, v, attn_mask=None, key_padding_mask=None):
        T, B, C = q.shape
        d = C // s.h
        qkv = torch.nn.functional.linear(q, s.w, s.b)
        qq, kk, vv = qkv.chunk(3, dim=-1)
        qq = qq.reshape(T, B * s.h, d).transpose(0, 1) / (d ** 0.5)
        kk = kk.reshape(T, B * s.h, d).transpose(0, 1)
        vv = vv.reshape(T, B * s.h, d).transpose(0, 1)
        a = torch.bmm(qq, kk.transpose(1, 2))
        if key_padding_mask is not None:
            a = a.reshape(B, s.h, T, T).masked_fill(key_padding_mask[:, None, None, :].bool(), float("-inf")).reshape(B * s.h, T, T)
        a = torch.softmax(a, dim=-1)
        o = torch.bmm(a, vv).transpose(0, 1).reshape(T, B, C)
        return s.out(o), a.reshape(B, s.h, T, T).mean(1)

def swap(mod):
    for name, ch in mod.named_children():
        if isinstance(ch, torch.nn.MultiheadAttention):
            assert ch._qkv_same_embed_dim and ch.bias_k is None
            setattr(mod, name, SimpleMHA(ch))
        else:
            swap(ch)

import TTS.tts.utils.helpers as H
def sequence_mask(sequence_length, max_len=None):
    if max_len is None:
        max_len = sequence_length.max().long()
    seq_range = torch.arange(max_len, device=sequence_length.device)
    return seq_range.unsqueeze(0) < sequence_length.unsqueeze(1)
H.sequence_mask = sequence_mask
def fastpitch_infer(m, x, x_lengths, sid):
    # ForwardTTS.inference, but with x_lengths as a real input (the original
    # builds it from x.shape, which ONNX tracing freezes to a constant).
    g = m._get_speaker_conditioning({"d_vectors": None, "speaker_ids": sid}, "emb_g", normalize_d_vector=False, normalize_embedding=False)
    x_mask = torch.unsqueeze(sequence_mask(x_lengths, x.shape[1]), 1).to(x.dtype).float()
    o_en, x_mask, g, _ = m._forward_encoder(x, x_mask, g)
    o_dr = m.format_durations(m.duration_predictor(o_en.squeeze(), x_mask), x_mask).squeeze(1)
    y_lengths = o_dr.sum(1)
    if m.args.use_pitch:
        o_pitch_emb, _, _ = m._forward_pitch_predictor(o_en, x_mask)
        o_en = o_en + o_pitch_emb
    assert not m.args.use_energy
    o_de, _ = m._forward_decoder(o_en, o_dr, x_mask, y_lengths, g=None)
    return o_de

class Wrap(torch.nn.Module):
    def __init__(s, tts, voc):
        super().__init__(); s.tts, s.voc = tts, voc
    def forward(s, input, input_lengths, scales, sid):
        s.tts.length_scale = scales[1]
        input = input[:, : input_lengths[0]]
        o = fastpitch_infer(s.tts, input, input_lengths, sid)  # [B,T,C]
        return s.voc.inference(o.transpose(1, 2))  # [B,1,T]
swap(tts)
w = Wrap(tts, voc).eval()
tok = tts.tokenizer
text = "রাত প্রায় বারোটা রেলস্টেশনে একা বসে রায়হান।"
ids = torch.LongTensor([tok.text_to_ids(text)])
sid = torch.LongTensor([tts.speaker_manager.name_to_id["female"]])
with torch.no_grad():
    ref = np.array(syn.tts(text, speaker_name="female"))
    ref = ref[:len(ref)-10000] if len(ref) > 10000 else ref
    mine = w(ids, torch.LongTensor([ids.shape[1]]), torch.FloatTensor([0.667, 1.0, 0.8]), sid).squeeze().numpy()
print("len ref", len(ref), "mine", len(mine), "maxdiff", float(np.abs(ref[:len(mine)] - mine[:len(ref)]).max()) if abs(len(ref)-len(mine))<300 else "len differ")
torch.onnx.export(w, (ids, torch.LongTensor([ids.shape[1]]), torch.FloatTensor([0.667, 1.0, 0.8]), sid),
    out + "/model.onnx", opset_version=18, input_names=["input", "input_lengths", "scales", "sid"], output_names=["output"],
    dynamic_axes={"input": {0: "batch_size", 1: "phonemes"}, "input_lengths": {0: "batch_size"}, "output": {0: "batch_size", 1: "time1", 2: "time2"}}, dynamo=False)
c = tok.characters
meta = {"model_type": "vits", "comment": "coqui", "language": "Bangla", "frontend": "characters",
  "add_blank": int(tok.add_blank), "blank_id": c.blank_id, "n_speakers": tts.num_speakers,
  "use_eos_bos": int(tok.use_eos_bos), "bos_id": c.bos_id, "eos_id": c.eos_id, "pad_id": c.pad_id,
  "sample_rate": int(syn.output_sample_rate)}
print(meta)
m = onnx.load(out + "/model.onnx")
for k, v in meta.items():
    p = m.metadata_props.add(); p.key = k; p.value = str(v)
onnx.save(m, out + "/model.onnx")
with open(out + "/tokens.txt", "w", encoding="utf-8") as f:
    for t, i in c._char_to_id.items(): f.write(f"{t} {i}\n")
print("cleaner", tts.config.text_cleaner, repr(tok.text_to_ids("আমি")), tok.use_eos_bos, tok.add_blank)
import onnxruntime as ort
sess = ort.InferenceSession(out + "/model.onnx")
for t in [text, "চাকরি নেই, টাকা নেই, ফেরার মুখও নেই।", "ছোট্ট এক গ্রামে থাকত রায়হান। সাধারণ ছেলে, কিন্তু স্বপ্ন অনেক বড়, বাবা মায়ের মুখে হাসি ফোটানো।"]:
    ii = torch.LongTensor([tok.text_to_ids(t)])
    with torch.no_grad():
        a = w(ii, torch.LongTensor([ii.shape[1]]), torch.FloatTensor([0.667, 1.0, 0.8]), sid).squeeze().numpy()
    b = sess.run(None, {"input": ii.numpy(), "input_lengths": np.array([ii.shape[1]]), "scales": np.array([0.667, 1, 0.8], np.float32), "sid": sid.numpy()})[0].squeeze()
    assert len(a) == len(b), (len(a), len(b))
    diff = float(np.abs(a - b).max())
    print("torch", len(a), "onnx", len(b), "diff", diff)
    assert diff < 1e-2, diff
