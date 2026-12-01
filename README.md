# 🎙️ Egyptian Voice Cloner · استنساخ الصوت المصري

**Type any Egyptian-Arabic text and hear it in your own voice.** Record 5–15 seconds of yourself once,
then turn whole scripts into voice-overs for YouTube videos, reels, courses or podcasts.
It runs on your own PC, so it works offline once installed, and it fits a 4 GB GPU.

> اكتب أي كلام بالعامية المصرية واسمعه بصوتك. سجّل ١٠ ثواني بصوتك مرة واحدة، وبعدها حوّل أي سكريبت لفويس أوفر.

![The web app: type Egyptian-Arabic text, pick your saved voice, press Generate](docs/screenshot-speak.png)

🔊 **Hear it:** [docs/demo.mp4](docs/demo.mp4). This is the sentence above, generated in the author's own
cloned voice from an 11-second reference clip.

Built on **[VoiceTut-TTS](https://github.com/MohammedAly22/VoiceTuT-TTS)** by Mohammed Aly, an
Egyptian-Arabic fine-tune of [OmniVoice](https://github.com/k2-fsa/OmniVoice). The speech model is
theirs. This app adds what you need to use it day to day:

| | |
|---|---|
| 💾 **Saved voices** | Save a voice once with its transcript, then reuse it by name. |
| 📜 **Long scripts** | Paste a whole script. It is split into chunks the model reads well, with natural pauses between sentences and longer pauses at blank lines, and `...` becomes a pause instead of being read out. |
| ⚡ **Encodes your voice once** | Your reference clip is processed once per voice, not once per sentence. |
| 🔢 **Egyptian number reading** | Numbers, dates, times and prices are read the Egyptian way (`3:30` → تلاتة ونص), courtesy of VoiceTut's normalizer. |
| 🖥️ **Web app + command line** | A simple Arabic/English web UI, and an `evc` command for scripts and automation. |
| 🧮 **Fast on small GPUs** | At start-up it measures your GPU and picks the fastest precision. That makes it 5–6× faster on GTX 16xx cards, where fp16 is slower than fp32. |
| 🐢 **Install on bad internet** | `scripts/get_torch.py` downloads the 2.6 GB PyTorch with resume and checksum checks. |

## Install

You need **Python 3.10–3.12**, and preferably an **NVIDIA GPU with 4 GB or more** (tested on a GTX 1650).
It also runs on the CPU, but much more slowly.

```bash
git clone https://github.com/BelalOsaKa/egyptian-voice-cloner.git
cd egyptian-voice-cloner
python -m venv .venv
# Windows:  .venv\Scripts\activate      macOS/Linux:  source .venv/bin/activate
python -m pip install --upgrade pip      # new venvs ship an old pip that can't resume downloads

# 1. PyTorch for your GPU (resumable download; use --cuda cpu without an NVIDIA GPU)
python scripts/get_torch.py

# 2. Everything else, including OmniVoice from GitHub (the constraints file keeps the GPU build of torch)
pip install -c wheels/constraints.txt -r requirements.txt
pip install -e .                         # adds the `evc` command
```

On a fast, stable connection you can skip step 1's helper and run
`pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126` instead.

The model (~2 GB) downloads from Hugging Face the first time you generate. To keep it off your
C: drive, set `HF_HOME`, for example `set HF_HOME=D:\hf` on Windows.

## Use it

### Web app

```bash
python app.py        # or: evc ui
```

Then open http://localhost:7860:
1. **صوت جديد · New voice**: give it a name, upload or record 5–15 s of clear speech, and type exactly what you said.
2. **اتكلم · Speak**: pick the voice, paste your script, and press Generate. Then play or download the WAV.

<img src="docs/screenshot-new-voice.png" alt="Saving a new voice from a short clip" width="720">

### Command line

```bash
evc add me my_clip.wav --text "اللي بقوله في الكليب بالظبط"
evc say "أهلاً يا جماعة، النهارده هنتكلم عن حاجة جديدة" -v me -o hello.wav
evc say --file examples/script.txt -v me -o voiceover.wav --speed 1.05
evc voices
```

| Option | What it does |
|---|---|
| `--speed 1.1` | Talk faster (0.7–1.4) |
| `--steps 48` | Higher quality but slower (16 = quick draft, 32 = default) |
| `--pause 0.4` | Longer silence between sentences |
| `--no-normalize` | Read numbers exactly as written |

### Python

```python
from egyptian_voice_cloner import Cloner, Settings, VoiceLibrary

voice = VoiceLibrary().get("me")
cloner = Cloner().load()
cloner.speak_to_file(open("script.txt", encoding="utf-8").read(), voice, "out.wav", Settings(speed=1.05))
```

## Tips for a voice that sounds like you

- **Clip:** 5–15 seconds of one person, close to the mic, with no music, echo or background noise.
- **Transcript:** write exactly what is said, as said, in Egyptian spelling. If you leave it empty, the clip
  is transcribed automatically with Whisper (an extra ~1.6 GB download), but an accurate transcript clones better.
- **Style is copied:** a calm clip gives calm speech, an energetic clip gives energetic speech. Keep a different saved voice for each mood.
- **Long videos:** put a blank line between paragraphs to get a breath-length pause.
- If one sentence comes out wrong, generate it again or rephrase it. The output changes slightly each time.

## Speed and small GPUs

At start-up the app times fp16 against fp32 on your GPU and uses the faster one. On GPUs with less than
6 GB it also runs the audio codec on the CPU. This matters on cards like the **GTX 16xx series**, where
fp16 is about 5× *slower* than fp32. With these settings a GTX 1650 runs 5–6× faster than with plain fp16
and stays within its 4 GB: one long sentence went from 150 s to 25 s, and a 20 s script from 683 s to 125 s.

Measured on a GTX 1650 4 GB laptop: about **5–7 s of compute per second of speech** at 32 steps, plus ~25 s
to load the model. Use `--steps 16` for quick drafts. Cards with fast fp16 (RTX series) are much faster.
The `running on ...` line tells you what was chosen. You can force a setting with `--dtype` or `EVC_DTYPE`.

## Responsible use

Clone **your own voice**, or a voice whose owner has clearly agreed. Do not use this to impersonate
anyone, deceive people, or produce fake statements. Say that audio is AI-generated where that matters.
Keep your reference clips private: the `voices/` folder is git-ignored for that reason, because anyone
who has a clip can clone the voice.

## Credits & license

- Speech model and Egyptian text normalization: **[VoiceTut-TTS](https://github.com/MohammedAly22/VoiceTuT-TTS)**
  by Mohammed Aly ([model on Hugging Face](https://huggingface.co/mohammedaly22/VoiceTut-TTS)), Apache-2.0.
- Base model: **[OmniVoice](https://github.com/k2-fsa/OmniVoice)** by k2-fsa, Apache-2.0.
- This app: Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
