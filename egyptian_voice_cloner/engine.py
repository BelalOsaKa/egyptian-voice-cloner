"""The cloning engine: VoiceTut-TTS with a reusable voice prompt and long-script handling."""
import os
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import numpy as np

from .text import chunk_script
from .voices import Voice

DEFAULT_MODEL = os.environ.get("EVC_MODEL", "mohammedaly22/VoiceTut-TTS")


@dataclass
class Settings:
    speed: float = 1.0            # >1 faster, <1 slower
    steps: int = 32               # diffusion steps: 16 = fast draft, 32 = default, 48 = best
    guidance: float = 2.0         # how strongly the output follows the text
    sentence_pause: float = 0.28  # silence between sentences (s)
    paragraph_pause: float = 0.7  # silence at blank lines (s)
    max_words: int = 25           # words per generated chunk
    normalize: bool = True        # read numbers, dates, times and prices the Egyptian way


def _fade(wav: np.ndarray, sr: int, ms: float = 12) -> np.ndarray:
    n = min(len(wav) // 2, int(sr * ms / 1000))
    if n > 0:
        ramp = np.linspace(0, 1, n, dtype=np.float32)
        wav = wav.copy()
        wav[:n] *= ramp
        wav[-n:] *= ramp[::-1]
    return wav


class Cloner:
    """Load once, then call speak() as often as you like.

        cloner = Cloner()
        sr, wav = cloner.speak("ازيكم يا جماعة", voice)
    """

    def __init__(self, model_path: str = DEFAULT_MODEL, device: Optional[str] = None,
                 dtype: Optional[str] = None, tokenizer_on_cpu: Optional[bool] = None):
        """dtype: float16 | bfloat16 | float32, or None to pick the fastest for this GPU.
        tokenizer_on_cpu: run the audio codec on the CPU to save ~0.8 GB of VRAM
        (default: on for GPUs with less than 6 GB)."""
        self.model_path = model_path
        self.device = device
        self.dtype = dtype or os.environ.get("EVC_DTYPE") or None
        self.tokenizer_on_cpu = tokenizer_on_cpu
        self.tts = None
        self._prompts: Dict[Tuple, object] = {}

    # ------------------------------------------------------------------ loading
    @staticmethod
    def _pick_dtype() -> str:
        """GTX 16xx cards (and other GPUs without fast half precision) run fp16 several times
        SLOWER than fp32. Time a matmul in both and use the faster one that fits in memory."""
        import time
        import torch

        def tflops(dt):
            a = torch.randn(2048, 2048, device="cuda", dtype=dt)
            a @ a
            torch.cuda.synchronize()
            t = time.time()
            for _ in range(8):
                a @ a
            torch.cuda.synchronize()
            return 8 * 2 * 2048 ** 3 / (time.time() - t) / 1e12

        f16, f32 = tflops(torch.float16), tflops(torch.float32)
        torch.cuda.empty_cache()
        if f16 >= 1.3 * f32:
            return "float16"
        free, _ = torch.cuda.mem_get_info()
        return "float32" if free > 3.4e9 else "bfloat16"  # fp32 weights need ~2.8 GB

    def load(self) -> "Cloner":
        if self.tts is None:
            import torch
            from voicetut_tts import VoiceTutTTS

            try:
                import omnivoice  # noqa: F401  (VoiceTut needs it, but it is not on PyPI)
            except ImportError:
                raise RuntimeError(
                    "OmniVoice is not installed. It is not on PyPI, so install it from GitHub:\n"
                    "    pip install -c wheels/constraints.txt -r requirements.txt\n"
                    "or: pip install git+https://github.com/k2-fsa/OmniVoice.git") from None

            dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            cuda = dev.startswith("cuda")
            if self.dtype is None:
                self.dtype = self._pick_dtype() if cuda else "float32"
            self.tts = VoiceTutTTS.from_pretrained(self.model_path, device=dev, dtype=self.dtype)
            self.device = dev
            if cuda:
                small = torch.cuda.get_device_properties(0).total_memory < 6e9
                if self.tokenizer_on_cpu if self.tokenizer_on_cpu is not None else small:
                    self.tts.model.audio_tokenizer.to("cpu")
                    self.tokenizer_on_cpu = True
                torch.cuda.empty_cache()
        return self

    def describe(self) -> str:
        if self.tts is None:
            return "not loaded"
        where = self.device
        if self.device.startswith("cuda"):
            import torch
            where = torch.cuda.get_device_name(0)
        codec = ", audio codec on CPU" if self.tokenizer_on_cpu else ""
        return f"{where}, {self.dtype}{codec}"

    @property
    def sampling_rate(self) -> int:
        return self.load().tts.sampling_rate

    # ------------------------------------------------------------------ voice prompt
    def prompt_for(self, voice: Voice):
        """Encode the reference clip once per voice. With no transcript, OmniVoice transcribes
        the clip with Whisper (downloaded on first use); the result is kept on the voice."""
        self.load()
        key = (voice.wav, os.path.getmtime(voice.wav), voice.text)
        if key not in self._prompts:
            prompt = self.tts.model.create_voice_clone_prompt(voice.wav, ref_text=voice.text)
            if voice.text is None:
                voice.text = prompt.ref_text
                self._free_asr()
            self._prompts[key] = prompt
        return self._prompts[key]

    def _free_asr(self) -> None:
        """The Whisper model is only needed once per voice; free its memory for small GPUs."""
        if getattr(self.tts.model, "_asr_pipe", None) is not None:
            self.tts.model._asr_pipe = None
            if self.device and self.device.startswith("cuda"):
                import torch
                torch.cuda.empty_cache()

    # ------------------------------------------------------------------ speaking
    def speak(self, text: str, voice: Voice, settings: Optional[Settings] = None,
              on_progress: Optional[Callable[[int, int, str], None]] = None) -> Tuple[int, np.ndarray]:
        """Read `text` (any length) in `voice`. Returns (sampling_rate, float32 waveform)."""
        from voicetut_tts.engine import GenerationParams, resolve_language

        s = settings or Settings()
        chunks = chunk_script(text, s.max_words, s.sentence_pause, s.paragraph_pause)
        if not chunks:
            raise ValueError("The text is empty.")
        prompt = self.prompt_for(voice)
        sr = self.sampling_rate
        lang = resolve_language(self.tts.language)
        params = GenerationParams(num_step=s.steps, guidance_scale=s.guidance, speed=s.speed)
        pieces = []
        for i, ch in enumerate(chunks):
            if on_progress:
                on_progress(i, len(chunks), ch.text)
            line = self.tts.normalizer.normalize(ch.text) if s.normalize else ch.text
            wav = self.tts.model.generate(text=line, language=lang, voice_clone_prompt=prompt,
                                          **params.as_kwargs())[0]
            pieces.append(_fade(np.asarray(wav, dtype=np.float32).reshape(-1), sr))
            if ch.pause_after > 0:
                pieces.append(np.zeros(int(sr * ch.pause_after), dtype=np.float32))
        if on_progress:
            on_progress(len(chunks), len(chunks), "")
        return sr, np.concatenate(pieces)

    def speak_to_file(self, text: str, voice: Voice, output: str, settings: Optional[Settings] = None,
                      on_progress=None) -> str:
        import soundfile as sf

        sr, wav = self.speak(text, voice, settings, on_progress)
        os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
        sf.write(output, wav, sr)
        return output
