# TamilTTS-Tiny

TamilTTS-Tiny is a 7.27M-parameter encoder-decoder transformer (10.25M total parameters including the 2.99M-parameter TamilTTS-Tiny Codec) for English and Tamil text to speech. It predicts discrete tokens for an 8-codebook, 12 Hz audio codec and generates 24 kHz mono audio on CPU through ONNX Runtime without PyTorch.

- **Live Demo (Hugging Face Spaces):** https://huggingface.co/spaces/harshitv804/TamilTTS-Tiny

## Architecture

### TamilTTS-Tiny

![TamilTTS-Tiny architecture](assets/tts_arch.png)

### TamilTTS-Tiny Codec

![TamilTTS-Tiny Codec architecture](assets/codec_arch.png)

## Specifications

| Property | Value |
|---|---|
| TTS parameters | 7.27M total (1.75M encoder, 5.51M decoder) |
| Codec parameters | 2.99M total (1.15M encoder, 0.30M quantizer, 1.54M decoder) |
| Combined parameters (TTS + Codec) | 10.25M total |
| Encoder | 3 layers, width 192, 6 attention heads, feed-forward width 544, depthwise conv kernel 5 |
| Decoder | 6 causal layers, width 192, 6 attention heads, SwiGLU, RoPE, QK norm |
| Audio tokens | 8 codebooks, 2048 entries per codebook, MusicGen delay pattern |
| Audio codec | 12 Hz TamilTTS-Tiny Codec at 24000 Hz sample rate and 2000-sample hop |
| Tokenizer | Grapheme tokenizer with 595 tokens |
| ONNX weights (TTS + Codec) | 20.77 MB for inference (4.86 MB TTS encoder + 12.21 MB TTS decoder step + 3.70 MB codec decoder); 24.22 MB total with 3.46 MB codec encoder |
| Trained languages | English, Tamil |
| Speakers | Female, male |
| Prosody controls | Speed multiplier, pitch shift in semitones, pitch range in semitones |

## Evaluation summary

Evaluation ran on 50 held-out utterances per language. Transcription used `openai-whisper/medium.en` for English and `vasista22/whisper-tamil-medium` for Tamil.

| Language | Speed | Corpus WER | Corpus CER |
|---|---|---|---|
| English | 0.9 | 0.157 | 0.098 |
| English | 1.0 | 0.180 | 0.105 |
| Tamil | 1.0 | 0.375 | 0.141 |
| Tamil | 1.2 | 0.399 | 0.140 |

## Run locally

Install the inference dependencies, then start the Gradio app from the repository root:

```bash
pip install -r requirements.txt
python app.py
```

You can also run ONNX inference directly in Python:

```python
from onnx import OnnxTamilTTSTiny
from onnx.codec import save_mono_audio

tts = OnnxTamilTTSTiny.from_pretrained()
wav, tokens = tts.synthesize(
    "Hello, this is a test of TamilTTS-Tiny.",
    speaker="female",
    speed=1.0,
)
save_mono_audio("out.wav", wav, tts.codec.sample_rate)
```

Inputs over 500 characters or with line breaks split on sentence, clause, or word boundaries. The runtime joins those chunks with short pauses.

## Limitations

- Training covered English and Tamil speech only. Other languages and scripts are out of domain.
- The tokenizer normalizes and lowercases inputs before splitting into graphemes.
- Voice identity is limited to the two trained speaker embeddings, female and male.
