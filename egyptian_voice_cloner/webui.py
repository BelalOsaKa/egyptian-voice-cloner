"""Web app (Gradio): save a voice, then type or paste a script and download the audio."""
import time
from pathlib import Path

import gradio as gr
import soundfile as sf

from .engine import Cloner, Settings
from .voices import VoiceLibrary

CSS = """
.rtl textarea, .rtl input { direction: rtl; text-align: right; font-size: 1.1rem; line-height: 1.8; }
#title { text-align: center; }
#title h1 { margin-bottom: 0; }
footer { display: none !important; }
"""

INTRO = """
<div id="title">

# 🎙️ Egyptian Voice Cloner · استنساخ الصوت المصري

اكتب أي كلام بالمصري واسمعه بصوتك. Type any Egyptian-Arabic text and hear it in your own voice.

</div>
"""

TIPS = """
**عشان أحسن نتيجة · For the best clone**
- 5 to 15 seconds of **one person** speaking naturally, with no music or echo.
- Write **exactly** what is said in the clip. If you leave it empty it is transcribed automatically,
  but a correct transcript gives a closer voice.
- The clip sets the style: a calm clip gives calm speech, an excited clip gives excited speech.
"""

RESPONSIBLE = """
<small>Only clone your own voice, or a voice you have clear permission to use.
Don't use it to impersonate, deceive or harm anyone. Say that the audio is AI-generated where it matters.</small>
"""


def build(lib: VoiceLibrary, cloner: Cloner) -> gr.Blocks:
    out_dir = Path("outputs")

    def voice_choices():
        return gr.update(choices=lib.names(), value=(lib.names() or [None])[0])

    def voices_table():
        return [[v.name, f"{v.seconds:.1f}", v.text or "(transcribed on first use)"] for v in lib.list()]

    def generate(voice_name, text, txt_file, speed, steps, pause, normalize, progress=gr.Progress()):
        if txt_file:
            text = Path(txt_file).read_text(encoding="utf-8")
        if not text or not text.strip():
            raise gr.Error("اكتب الكلام الأول · Type some text first.")
        if not voice_name:
            raise gr.Error("Save a voice first, in the 'صوت جديد · New voice' tab.")
        voice = lib.get(voice_name)
        had_text = bool(voice.text)
        progress(0, desc="Loading the model (first time only)...")
        cloner.load()
        t0 = time.time()

        def cb(i, n, line):
            progress(i / max(n, 1), desc=f"{i}/{n}  {line[:40]}")

        st = Settings(speed=speed, steps=int(steps), sentence_pause=pause, normalize=normalize)
        out = out_dir / f"{voice.name}-{time.strftime('%Y%m%d-%H%M%S')}.wav"
        cloner.speak_to_file(text, voice, str(out), st, cb)
        if not had_text and voice.text:
            lib.set_text(voice, voice.text)
        secs = sf.info(str(out)).duration
        return str(out), (f"✅ {secs:.1f} s of audio in {time.time() - t0:.0f} s  ·  `{out}`  \n"
                          f"<small>{cloner.describe()}</small>")

    def save_voice(name, clip, text, overwrite):
        if not clip:
            raise gr.Error("Upload or record a clip first.")
        try:
            v = lib.add(name, clip, text, overwrite)
        except (ValueError, FileExistsError) as e:
            raise gr.Error(str(e))
        msg = f"✅ Saved **{v.name}** ({v.seconds:.1f} s)."
        if not v.text:
            msg += " It will be transcribed the first time you use it."
        return msg, voice_choices(), voices_table()

    def delete_voice(name):
        if name:
            lib.remove(name)
        return voice_choices(), voices_table(), gr.update(choices=lib.names(), value=None)

    with gr.Blocks(title="Egyptian Voice Cloner") as demo:
        gr.Markdown(INTRO)
        with gr.Tab("اتكلم · Speak"):
            with gr.Row():
                with gr.Column(scale=3):
                    text = gr.Textbox(label="الكلام · Text", lines=10, elem_classes="rtl",
                                      placeholder="أهلاً يا جماعة، النهارده هنتكلم عن...")
                    txt_file = gr.File(label="Or a .txt script file", file_types=[".txt"], type="filepath")
                with gr.Column(scale=2):
                    voice = gr.Dropdown(label="الصوت · Voice", choices=lib.names(),
                                        value=(lib.names() or [None])[0])
                    with gr.Accordion("Settings", open=False):
                        speed = gr.Slider(0.7, 1.4, 1.0, step=0.05, label="Speed")
                        steps = gr.Slider(16, 64, 32, step=8, label="Quality steps (16 fast, 32 default, 48 best)")
                        pause = gr.Slider(0.0, 1.0, 0.28, step=0.02, label="Pause between sentences (s)")
                        normalize = gr.Checkbox(True, label="Read numbers, dates and prices the Egyptian way")
                    go = gr.Button("🎙️ اتكلم · Generate", variant="primary", size="lg")
                    audio = gr.Audio(label="Result", type="filepath", interactive=False)
                    status = gr.Markdown()
            go.click(generate, [voice, text, txt_file, speed, steps, pause, normalize], [audio, status])

        with gr.Tab("صوت جديد · New voice"):
            with gr.Row():
                with gr.Column():
                    name = gr.Textbox(label="Name", placeholder="my-voice")
                    clip = gr.Audio(label="Reference clip (5-15 s)", sources=["upload", "microphone"], type="filepath")
                    ref_text = gr.Textbox(label="What is said in the clip (recommended)", lines=3, elem_classes="rtl")
                    overwrite = gr.Checkbox(False, label="Replace a voice with the same name")
                    save = gr.Button("💾 Save voice", variant="primary")
                    saved = gr.Markdown()
                with gr.Column():
                    gr.Markdown(TIPS)

        with gr.Tab("الأصوات · Voices"):
            table = gr.Dataframe(headers=["Name", "Seconds", "Transcript"], value=voices_table(),
                                 interactive=False, wrap=True)
            with gr.Row():
                to_delete = gr.Dropdown(label="Delete a voice", choices=lib.names(), value=None)
                delete = gr.Button("🗑️ Delete", variant="stop")
            delete.click(delete_voice, [to_delete], [voice, table, to_delete])

        save.click(save_voice, [name, clip, ref_text, overwrite], [saved, voice, table])
        gr.Markdown(RESPONSIBLE)
    return demo


def launch(lib: VoiceLibrary = None, port: int = 7860, share: bool = False, cloner: Cloner = None,
           open_browser: bool = True):
    demo = build(lib or VoiceLibrary(), cloner or Cloner())
    demo.queue(default_concurrency_limit=1).launch(
        server_port=port, share=share, inbrowser=open_browser, css=CSS, show_error=True,
        # Cairo covers Arabic and Latin, so mixed labels like "الكلام · Text" shape correctly
        theme=gr.themes.Soft(primary_hue="amber", secondary_hue="cyan",
                             font=[gr.themes.GoogleFont("Cairo"), "Segoe UI", "Tahoma", "sans-serif"]),
    )
