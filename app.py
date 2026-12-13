"""Gradio web demo for TamilTTS-Tiny FP16 ONNX inference on CPU."""

from __future__ import annotations

import os
import time

import gradio as gr
import numpy as np

try:  # Preinstalled on Hugging Face ZeroGPU runtimes.
    import spaces
except ImportError:
    spaces = None

from onnx import OnnxTamilTTSTiny, split_text_chunks

MAX_INPUT_CHARS = 2500
DEFAULT_SPEAKER = "female"
DEFAULT_SPEED = 1.0
DEFAULT_PITCH_SHIFT = 0.0
DEFAULT_PITCH_RANGE = 6.0
DEFAULT_DO_SAMPLE = True
DEFAULT_TEMPERATURE = 0.8
DEFAULT_TOP_K = 50
DEFAULT_TOP_P = 1.0
DEFAULT_SEED = -1


def _env_int(name: str, default: int | None = None) -> int | None:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    val = int(raw)
    return val if val > 0 else default


# Cap CPU threads on shared containers so small matrix ops do not stall in thread handoff.
DEFAULT_INTRA_THREADS = min(2, os.cpu_count() or 1)
TTS = OnnxTamilTTSTiny.from_pretrained(
    intra_threads=_env_int("ORT_INTRA_THREADS", DEFAULT_INTRA_THREADS),
    inter_threads=_env_int("ORT_INTER_THREADS", 1),
)
SAMPLE_RATE = TTS.codec.sample_rate
FRAME_RATE = TTS.frame_rate

APP_CSS = """
.gradio-container {
    max-width: 1080px !important;
    margin: 0 auto !important;
}
"""

EXAMPLES = [
    [
        "Most people talk too much, so it is a relief to find one who talks too little.",
        "female",
        0.9,
        0.0,
        6.0,
        True,
        0.8,
        50,
        1.0,
        0,
    ],
    [
        "Technology works best when it feels simple, natural, and effortless in everyday life.",
        "male",
        0.9,
        0.0,
        6.0,
        True,
        0.8,
        50,
        1.0,
        12,
    ],
    [
        "இன்று மாலை வானம் மிகவும் அழகாகவும் அமைதியாகவும் காணப்படுகிறது.",
        "female",
        1.2,
        0.0,
        6.0,
        True,
        0.8,
        50,
        1.0,
        42,
    ],
    [
        "இன்றைய நவீன தொழில்நுட்பம் நம் அன்றாட வாழ்க்கையை மிகவும் எளிதாகவும் விரைவாகவும் மாற்றுகிறது.",
        "male",
        1.2,
        0.0,
        6.0,
        True,
        0.8,
        50,
        1.0,
        12,
    ],
    [
        "Good morning! Welcome to the TamilTTS-Tiny demo running on CPU.",
        "female",
        1.0,
        -2.0,
        8.5,
        True,
        0.8,
        50,
        1.0,
        42,
    ],
    [
        "அடடா! இன்று மாலை வானம் எவ்வளவு அழகாகப் பளிச்சென்று இருக்கிறது! சற்று நேரத்திற்கு முன்பு பெய்த மழையால் காற்று குளுகுளுவென்று வீசுகிறது.",
        "male",
        1.2,
        0.0,
        6.0,
        True,
        0.8,
        50,
        1.0,
        42,
    ],
]


def _reset_controls() -> tuple[str, float, float, float, bool, float, int, float, int]:
    return (
        DEFAULT_SPEAKER,
        DEFAULT_SPEED,
        DEFAULT_PITCH_SHIFT,
        DEFAULT_PITCH_RANGE,
        DEFAULT_DO_SAMPLE,
        DEFAULT_TEMPERATURE,
        DEFAULT_TOP_K,
        DEFAULT_TOP_P,
        DEFAULT_SEED,
    )


def _format_status(
    *,
    duration_s: float,
    elapsed_s: float,
    n_frames: int,
    n_chunks: int,
    unk_count: int,
) -> str:
    rtf = elapsed_s / duration_s if duration_s > 0.0 else 0.0
    lines = [
        "| Metric | Value |",
        "|---|---|",
        f"| Audio duration | {duration_s:.2f} seconds, {n_frames} frames at {FRAME_RATE:.0f} Hz |",
        f"| Generation time | {elapsed_s:.2f} seconds, {rtf:.3f}x real-time factor |",
        f"| Sample rate | {SAMPLE_RATE} Hz mono |",
        f"| Text chunks | {n_chunks} |",
    ]
    if unk_count > 0:
        noun = "character" if unk_count == 1 else "characters"
        lines.append(
            f"\n{unk_count} {noun} outside the tokenizer vocabulary mapped to unknown tokens."
        )
    return "\n".join(lines)


def synthesize_speech(
    text: str,
    speaker: str = DEFAULT_SPEAKER,
    speed: float = DEFAULT_SPEED,
    pitch_shift: float = DEFAULT_PITCH_SHIFT,
    pitch_range: float = DEFAULT_PITCH_RANGE,
    do_sample: bool = DEFAULT_DO_SAMPLE,
    temperature: float = DEFAULT_TEMPERATURE,
    top_k: int = DEFAULT_TOP_K,
    top_p: float = DEFAULT_TOP_P,
    seed: int = DEFAULT_SEED,
) -> tuple[tuple[int, np.ndarray], str]:
    """Synthesize speech from English or Tamil text using TamilTTS-Tiny ONNX."""
    clean_text = (text or "").strip()
    if not clean_text:
        raise gr.Error("Enter English or Tamil text before generating speech.")
    if len(clean_text) > MAX_INPUT_CHARS:
        raise gr.Error(
            f"Input has {len(clean_text)} characters, which exceeds the {MAX_INPUT_CHARS}-character limit."
        )

    token_ids = TTS.tokenizer.encode(clean_text, add_bos=False, add_eos=False)
    unk_count = sum(1 for tid in token_ids if tid == TTS.tokenizer.unk_id)
    if not token_ids or unk_count == len(token_ids):
        raise gr.Error(
            "No supported English or Tamil characters were found in the input."
        )

    top_k_int = 0 if top_k is None else max(0, min(100, int(top_k)))
    top_k_val = top_k_int if top_k_int > 0 else None
    top_p_val = (
        float(top_p)
        if top_p is not None and 0.0 < float(top_p) < 1.0
        else None
    )
    seed_val = None if seed is None or int(seed) < 0 else int(seed)

    if len(clean_text) > 500 or "\n" in clean_text:
        n_chunks = len(split_text_chunks(clean_text, max_chars=500))
    else:
        n_chunks = 1

    t0 = time.perf_counter()
    wav, tokens = TTS.synthesize(
        clean_text,
        speaker=speaker,
        speed=float(speed),
        pitch_shift=float(pitch_shift),
        pitch_range=float(pitch_range),
        do_sample=bool(do_sample),
        temperature=float(temperature),
        top_k=top_k_val,
        top_p=top_p_val,
        seed=seed_val,
    )
    elapsed_s = time.perf_counter() - t0

    if wav.size == 0:
        raise gr.Error("No audio frames were generated. Try editing the input text.")

    wav_clipped = np.clip(wav, -1.0, 1.0)
    wav_int16 = np.round(wav_clipped * 32767.0).astype(np.int16)
    duration_s = len(wav_int16) / float(SAMPLE_RATE)
    n_frames = int(tokens.shape[-1])

    status = _format_status(
        duration_s=duration_s,
        elapsed_s=elapsed_s,
        n_frames=n_frames,
        n_chunks=n_chunks,
        unk_count=unk_count,
    )
    return (SAMPLE_RATE, wav_int16), status


if spaces is not None:

    @spaces.GPU
    def zerogpu_startup_probe() -> str:
        """Placeholder required by Hugging Face ZeroGPU runtimes.

        TamilTTS-Tiny runs ONNX Runtime on CPU, so this function is never
        called and does not reserve GPU time.
        """
        return "cpu-only"


def build_demo() -> gr.Blocks:
    """Build the Gradio Blocks application."""
    with gr.Blocks(title="TamilTTS-Tiny") as demo:
        gr.Markdown(
            "# TamilTTS-Tiny\n"
            "TamilTTS-Tiny generates English and Tamil speech from FP16 ONNX weights on CPU. "
            "It predicts 24 kHz audio using a 7.27M-parameter encoder-decoder transformer and a 12 Hz audio codec."
        )

        with gr.Row(equal_height=False):
            with gr.Column(scale=6):
                text_input = gr.Textbox(
                    label="Text",
                    lines=5,
                    max_lines=14,
                    placeholder="Enter English or Tamil text...",
                    autofocus=True,
                )
                speaker_input = gr.Radio(
                    choices=[("Female", "female"), ("Male", "male")],
                    value=DEFAULT_SPEAKER,
                    label="Speaker",
                )
                with gr.Row():
                    speed_input = gr.Slider(
                        minimum=0.5,
                        maximum=2.0,
                        value=DEFAULT_SPEED,
                        step=0.05,
                        label="Speed",
                        info="Scales speaking rate relative to normal speed.",
                    )
                    pitch_shift_input = gr.Slider(
                        minimum=-12.0,
                        maximum=12.0,
                        value=DEFAULT_PITCH_SHIFT,
                        step=0.5,
                        label="Pitch shift in semitones",
                        info="Shifts voice pitch relative to the speaker baseline.",
                    )
                    pitch_range_input = gr.Slider(
                        minimum=0.0,
                        maximum=12.0,
                        value=DEFAULT_PITCH_RANGE,
                        step=0.5,
                        label="Pitch range in semitones",
                        info="Controls pitch variation across the utterance.",
                    )

                with gr.Accordion("Decoding options", open=False):
                    with gr.Row():
                        do_sample_input = gr.Checkbox(
                            value=DEFAULT_DO_SAMPLE,
                            label="Use sampling",
                            info="Uncheck for greedy decoding.",
                        )
                        seed_input = gr.Number(
                            value=DEFAULT_SEED,
                            precision=0,
                            label="Seed",
                            info="Set to -1 for a random seed.",
                        )
                    with gr.Row():
                        temperature_input = gr.Slider(
                            minimum=0.1,
                            maximum=1.5,
                            value=DEFAULT_TEMPERATURE,
                            step=0.05,
                            label="Temperature",
                        )
                        top_k_input = gr.Slider(
                            minimum=0,
                            maximum=100,
                            value=DEFAULT_TOP_K,
                            step=5,
                            label="Top-k",
                            info="Set to 0 to disable top-k filtering.",
                        )
                        top_p_input = gr.Slider(
                            minimum=0.0,
                            maximum=1.0,
                            value=DEFAULT_TOP_P,
                            step=0.05,
                            label="Top-p",
                            info="Set to 1.0 to disable top-p filtering.",
                        )

                with gr.Row():
                    generate_btn = gr.Button(
                        "Generate speech",
                        variant="primary",
                        scale=3,
                    )
                    reset_btn = gr.Button(
                        "Reset controls",
                        variant="secondary",
                        scale=1,
                    )

            with gr.Column(scale=5):
                audio_output = gr.Audio(
                    label="Generated speech",
                    type="numpy",
                    format="wav",
                    interactive=False,
                    buttons=["download"],
                )
                status_output = gr.Markdown(
                    "Enter text and click Generate speech."
                )

        gr.Examples(
            examples=EXAMPLES,
            inputs=[
                text_input,
                speaker_input,
                speed_input,
                pitch_shift_input,
                pitch_range_input,
                do_sample_input,
                temperature_input,
                top_k_input,
                top_p_input,
                seed_input,
            ],
            outputs=[audio_output, status_output],
            fn=synthesize_speech,
            run_on_click=True,
            cache_examples=False,
            label="Examples",
        )

        synth_inputs = [
            text_input,
            speaker_input,
            speed_input,
            pitch_shift_input,
            pitch_range_input,
            do_sample_input,
            temperature_input,
            top_k_input,
            top_p_input,
            seed_input,
        ]
        synth_outputs = [audio_output, status_output]

        generate_btn.click(
            fn=synthesize_speech,
            inputs=synth_inputs,
            outputs=synth_outputs,
            api_name="synthesize",
        )
        text_input.submit(
            fn=synthesize_speech,
            inputs=synth_inputs,
            outputs=synth_outputs,
        )
        reset_btn.click(
            fn=_reset_controls,
            inputs=None,
            outputs=[
                speaker_input,
                speed_input,
                pitch_shift_input,
                pitch_range_input,
                do_sample_input,
                temperature_input,
                top_k_input,
                top_p_input,
                seed_input,
            ],
            queue=False,
        )

    return demo


demo = build_demo()
demo.queue(default_concurrency_limit=1)

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft(), css=APP_CSS)
