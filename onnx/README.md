# onnx

`onnx` contains the FP16 ONNX runtime, the export code, and the FP16 weights for TamilTTS-Tiny and the 12 Hz TamilTTS-Tiny Codec. Inference runs on `CPUExecutionProvider`.

## Package layout

- `codec/` contains the standalone audio codec runtime and exporter. It uses NumPy and ONNX Runtime. Its weights are `codec/models/codec_encoder_fp16.onnx`, `codec/models/codec_decoder_fp16.onnx`, and `codec/models/codec_config.json`. You can copy the `codec/` directory alone into another project.
- `tts/` contains the text-to-speech runtime and exporter. Inference uses NumPy and ONNX Runtime and does not import PyTorch. Its files are `tts/models/tts_encoder_fp16.onnx`, `tts/models/tts_decoder_step_fp16.onnx`, `tts/models/tts_config.json`, and `tts/models/tokenizer.json`.

## Standalone audio codec

The codec operates at 24000 Hz with a 2000-sample hop, 8 codebooks, and 2048 entries per codebook.

```python
from onnx.codec import OnnxAudioCodec, load_mono_audio, save_mono_audio

codec = OnnxAudioCodec.from_pretrained()
wav, sr = load_mono_audio("input.wav", target_sr=codec.sample_rate)
codes = codec.encode(wav)
wav_hat = codec.decode(codes)
save_mono_audio("reconstructed.wav", wav_hat, sr)
```

## Text-to-speech

`OnnxIndicTTS.synthesize` handles long text by default. It uses a limit of 50 seconds per chunk. It splits text longer than 500 characters on punctuation and spaces. It caps each chunk at 600 frames at 12 Hz. It runs batches of 8 chunks on the CPU. It joins the chunk waveforms with a pause at each boundary.

```python
from onnx import OnnxIndicTTS
from onnx.codec import save_mono_audio

tts = OnnxIndicTTS.from_pretrained()
wav, tokens = tts.synthesize(
    "Your short sentence or long multi-sentence paragraph here.",
    speaker="female",
    speed=1.0,
    chunk_max_secs=50.0,
    batch_size=8,
)
save_mono_audio("tts_out.wav", wav, tts.codec.sample_rate)
```

## Model export

Export requires PyTorch, ONNX, `onnxruntime`, and the IndicVocoder repository.

```python
from onnx import export_codec_onnx, export_tts_onnx

export_codec_onnx(verify=True)
export_tts_onnx("checkpoints_v2/step_122000_bf16.pt", verify=True)
```
