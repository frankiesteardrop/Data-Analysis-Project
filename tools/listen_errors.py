"""Listen to the CNN's errors on the clean test set one by one and record what YOU hear.

    python tools/listen_errors.py                 # plays each clip (Windows: winsound, macOS: afplay, Linux: aplay)
    python tools/listen_errors.py --no-audio      # only print the file paths (play them yourself)
    python tools/listen_errors.py --model SVM     # errors of another model (default: CNN)

For every clip you are shown the dataset label (the folder it comes from) and what the model predicted, then you type ONE letter:

    A  you clearly hear the PREDICTED word  -> the label looks wrong
    B  unintelligible: very quiet, noisy, cut off, or not a clean word
    C  you clearly hear the TRUE word       -> a genuine model error (accent, similar sound)
    D  ambiguous: it could be either word
    r  replay      s  skip      q  save and quit

Your answers are saved to reports/phase3/tables/listening_notes.csv (re-running continues where you stopped).
Only you can judge what you hear: this file is YOUR evidence for the 'error listening' paragraph of the report.
"""
from __future__ import annotations

import argparse
import csv
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ERR = ROOT / "reports/phase3/tables/worst_errors_clean.csv"
OUT = ROOT / "reports/phase3/tables/listening_notes.csv"
DATA = ROOT / "data/mini_speech_commands"
CHOICES = {"A": "hear the PREDICTED word (label looks wrong)", "B": "unintelligible / quiet / noisy / cut off",
           "C": "hear the TRUE word (genuine model error)", "D": "ambiguous"}


def play(path: Path) -> None:
    system = platform.system()
    if system == "Windows":
        import winsound
        winsound.PlaySound(str(path), winsound.SND_FILENAME)
    elif system == "Darwin":
        subprocess.run(["afplay", str(path)], check=False)
    else:
        subprocess.run(["aplay", "-q", str(path)], check=False)


def load_done() -> dict:
    if not OUT.exists():
        return {}
    with OUT.open(encoding="utf-8", newline="") as f:
        return {(r["Filename"], r["true"]): r for r in csv.DictReader(f)}


def save(rows: list[dict]) -> None:
    cols = ["n", "Filename", "true", "predicted", "confidence", "judgement", "note"]
    with OUT.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="CNN", help="substring of the model name in worst_errors_clean.csv")
    ap.add_argument("--no-audio", action="store_true")
    a = ap.parse_args()
    if not ERR.exists():
        sys.exit("run `python main_phase3.py --stage analyze` first (worst_errors_clean.csv is missing)")
    with ERR.open(encoding="utf-8", newline="") as f:
        errs = [r for r in csv.DictReader(f) if a.model.lower() in r["model"].lower()]
    done = load_done()
    rows = list(done.values())
    todo = [r for r in errs if (r["Filename"], r["true"]) not in done]
    print(f"{len(errs)} errors for '{a.model}'; {len(done)} already judged; {len(todo)} to go.\n")
    print("Letters: " + " | ".join(f"{k} = {v}" for k, v in CHOICES.items()) + " | r = replay | s = skip | q = save & quit\n")
    for i, r in enumerate(todo, start=len(done) + 1):
        path = DATA / r["true"] / r["Filename"]            # the folder is the TRUE class; the same file name can exist in two folders
        if not path.exists():
            print(f"[{i}] missing file {path} - skipped")
            continue
        print(f"[{i}/{len(errs)}] dataset label = {r['true']!r}   model said = {r['predicted']!r}   confidence = {float(r['confidence']):.2f}")
        print(f"       {path}")
        while True:
            if not a.no_audio:
                play(path)
            ans = input("   your judgement (A/B/C/D, r=replay, s=skip, q=quit): ").strip().upper()
            if ans == "R":
                continue
            if ans in CHOICES or ans in ("S", "Q"):
                break
            print("   please type A, B, C, D, r, s or q")
        if ans == "Q":
            break
        if ans == "S":
            continue
        note = input("   optional note (Enter to skip): ").strip()
        rows.append({"n": i, "Filename": r["Filename"], "true": r["true"], "predicted": r["predicted"],
                     "confidence": f"{float(r['confidence']):.3f}", "judgement": ans, "note": note})
        save(rows)                                          # save after every clip: nothing is lost if you stop
    save(rows)
    counts = {k: sum(1 for r in rows if r["judgement"] == k) for k in CHOICES}
    print(f"\nSaved {len(rows)} judgements to {OUT}")
    print("Counts: " + ", ".join(f"{k}={v}" for k, v in counts.items()))


if __name__ == "__main__":
    main()
