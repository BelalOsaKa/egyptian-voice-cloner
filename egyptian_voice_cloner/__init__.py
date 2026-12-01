"""Egyptian Voice Cloner: speak any Egyptian-Arabic text in your own voice.

Built on VoiceTut-TTS (https://github.com/MohammedAly22/VoiceTuT-TTS), an Egyptian-Arabic
fine-tune of OmniVoice. This package adds saved voice profiles, long-script handling with
natural pauses, a command line and a web UI.
"""
from .engine import Cloner, Settings
from .text import chunk_script
from .voices import Voice, VoiceLibrary

__version__ = "0.1.0"
__all__ = ["Cloner", "Settings", "chunk_script", "Voice", "VoiceLibrary", "__version__"]
