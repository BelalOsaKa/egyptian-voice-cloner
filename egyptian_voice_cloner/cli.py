"""Command line:

    evc add me my_clip.wav --text "اللي بقوله في الكليب"   save a voice (5-15 s of clear speech)
    evc voices                                               list saved voices
    evc say "ازيكم يا جماعة" -v me -o hello.wav              speak a line
    evc say --file script.txt -v me -o voiceover.wav         speak a whole script
    evc remove me                                            delete a saved voice
    evc ui                                                   open the web app
"""
import argparse
import sys
import time
from pathlib import Path


def _progress(i, n, text):
    if i < n:
        print(f"  [{i + 1}/{n}] {text[:70]}", flush=True)


def main(argv=None):
    try:
        _main(argv)
    except (FileExistsError, FileNotFoundError, KeyError, ValueError, RuntimeError) as e:
        # user-facing mistakes (missing voice, clip too short, OmniVoice not installed...): no traceback
        msg = e.args[0] if isinstance(e, KeyError) and e.args else e
        print(f"error: {msg}", file=sys.stderr)
        sys.exit(1)


def _main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="evc", description="Egyptian Voice Cloner: speak Egyptian Arabic in a cloned voice.")
    ap.add_argument("--voices-dir", help="where voices are saved (default ./voices or $EVC_VOICES)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("add", help="save a voice from a short clip")
    a.add_argument("name")
    a.add_argument("clip", help="audio file with 5-15 s of one person speaking clearly")
    a.add_argument("--text", help="exactly what is said in the clip (recommended; otherwise it is transcribed)")
    a.add_argument("--overwrite", action="store_true")

    sub.add_parser("voices", help="list saved voices")

    r = sub.add_parser("remove", help="delete a saved voice")
    r.add_argument("name")

    s = sub.add_parser("say", help="speak text in a saved voice")
    s.add_argument("text", nargs="?")
    s.add_argument("--file", help="read the text from a UTF-8 file")
    s.add_argument("-v", "--voice", required=True)
    s.add_argument("-o", "--output", default=None, help="output .wav (default outputs/<time>.wav)")
    s.add_argument("--speed", type=float, default=1.0)
    s.add_argument("--steps", type=int, default=32, help="16 fast, 32 default, 48 best")
    s.add_argument("--pause", type=float, default=0.28, help="silence between sentences (s)")
    s.add_argument("--no-normalize", action="store_true", help="read numbers etc. exactly as written")
    s.add_argument("--device", help="cuda or cpu (default: cuda if available)")
    s.add_argument("--dtype", choices=["float16", "bfloat16", "float32"],
                   help="default: the fastest for your GPU (measured at start-up)")

    u = sub.add_parser("ui", help="open the web app")
    u.add_argument("--port", type=int, default=7860)
    u.add_argument("--share", action="store_true", help="also create a public gradio.live link")

    args = ap.parse_args(argv)
    from .voices import VoiceLibrary
    lib = VoiceLibrary(Path(args.voices_dir) if args.voices_dir else None)

    if args.cmd == "add":
        v = lib.add(args.name, args.clip, args.text, args.overwrite)
        print(f"saved voice '{v.name}' ({v.seconds:.1f} s) in {v.folder}")
        if not v.text:
            print("no transcript given: it will be transcribed the first time you use the voice")
    elif args.cmd == "voices":
        vs = lib.list()
        if not vs:
            print(f"no voices yet in {lib.root}; add one with: evc add NAME clip.wav --text \"...\"")
        for v in vs:
            print(f"{v.name:<20} {v.seconds:5.1f} s   {v.text or '(not transcribed yet)'}")
    elif args.cmd == "remove":
        lib.remove(args.name)
        print(f"removed '{args.name}'")
    elif args.cmd == "say":
        text = Path(args.file).read_text(encoding="utf-8") if args.file else args.text
        if not text or not text.strip():
            ap.error("give the text, or --file")
        from .engine import Cloner, Settings
        voice = lib.get(args.voice)
        had_text = bool(voice.text)
        out = args.output or f"outputs/{time.strftime('%Y%m%d-%H%M%S')}.wav"
        st = Settings(speed=args.speed, steps=args.steps, sentence_pause=args.pause, normalize=not args.no_normalize)
        t0 = time.time()
        print("loading the model...", flush=True)
        cloner = Cloner(device=args.device, dtype=args.dtype).load()
        print(f"running on {cloner.describe()}", flush=True)
        cloner.speak_to_file(text, voice, out, st, _progress)
        if not had_text and voice.text:
            lib.set_text(voice, voice.text)
            print(f"transcribed the reference clip: {voice.text}")
        print(f"wrote {out} in {time.time() - t0:.0f} s")
    elif args.cmd == "ui":
        from .webui import launch
        launch(lib, port=args.port, share=args.share)


if __name__ == "__main__":
    main()
