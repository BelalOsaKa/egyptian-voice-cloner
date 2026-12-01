"""Saved voice profiles: a short reference clip plus what is said in it.

Each voice lives in <library>/<name>/ as voice.wav (24 kHz mono) and voice.json. The library
defaults to ./voices next to where you run the app (override with EVC_VOICES). It is
git-ignored: a reference clip is enough for anyone to clone that voice, so keep it private.
"""
import json
import os
import re
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional

SR = 24000
MAX_REF_SECONDS = 20.0


def default_library() -> Path:
    return Path(os.environ.get("EVC_VOICES", "voices")).resolve()


@dataclass
class Voice:
    name: str
    wav: str
    text: Optional[str] = None  # transcript of the clip; None = transcribe automatically
    seconds: float = 0.0

    @property
    def folder(self) -> Path:
        return Path(self.wav).parent


def _safe(name: str) -> str:
    name = re.sub(r"[^\w\- ]", "", name, flags=re.UNICODE).strip().replace(" ", "_")
    if not name:
        raise ValueError("Voice name is empty.")
    return name


def load_clip(path: str):
    """Read any audio file as 24 kHz mono float32 (uses librosa, which ships with OmniVoice)."""
    import librosa
    import numpy as np

    wav, _ = librosa.load(path, sr=SR, mono=True)
    if wav.size == 0:
        raise ValueError(f"No audio in {path}")
    peak = float(np.abs(wav).max())
    if peak > 0:
        wav = wav * (0.95 / peak) if peak > 0.95 else wav
    return wav.astype("float32")


class VoiceLibrary:
    def __init__(self, root: Optional[Path] = None):
        self.root = Path(root) if root else default_library()

    def list(self) -> List[Voice]:
        if not self.root.exists():
            return []
        out = []
        for meta in sorted(self.root.glob("*/voice.json")):
            d = json.loads(meta.read_text(encoding="utf-8"))
            d["wav"] = str(meta.parent / "voice.wav")
            out.append(Voice(**d))
        return out

    def names(self) -> List[str]:
        return [v.name for v in self.list()]

    def get(self, name: str) -> Voice:
        for v in self.list():
            if v.name == name:
                return v
        raise KeyError(f"No saved voice called '{name}'. Saved: {', '.join(self.names()) or 'none'}")

    def add(self, name: str, clip_path: str, text: Optional[str] = None, overwrite: bool = False) -> Voice:
        import soundfile as sf

        name = _safe(name)
        folder = self.root / name
        if folder.exists() and not overwrite:
            raise FileExistsError(f"Voice '{name}' already exists. Pick another name, or replace it "
                                  "(--overwrite on the command line, the 'Replace' box in the app).")
        wav = load_clip(clip_path)
        seconds = len(wav) / SR
        text = (text or "").strip() or None
        if seconds < 2.0:
            raise ValueError(f"The clip is {seconds:.1f}s; give at least 3 s of clear speech (5-15 s is best).")
        if seconds > MAX_REF_SECONDS and text:
            raise ValueError(f"The clip is {seconds:.0f}s. Cut it to 5-15 s, with the transcript of just that part.")
        folder.mkdir(parents=True, exist_ok=True)
        sf.write(folder / "voice.wav", wav, SR)
        v = Voice(name=name, wav=str(folder / "voice.wav"), text=text, seconds=round(seconds, 2))
        self._save_meta(v)
        return v

    def set_text(self, v: Voice, text: str) -> None:
        v.text = text
        self._save_meta(v)

    def remove(self, name: str) -> None:
        shutil.rmtree(self.get(name).folder)

    @staticmethod
    def _save_meta(v: Voice) -> None:
        d = asdict(v)
        d.pop("wav")
        (Path(v.wav).parent / "voice.json").write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
