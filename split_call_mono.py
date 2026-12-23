#!/usr/bin/env python3
"""
split_call_mono.py - Separate a MONO 1-1 call into two non-overlapping mono tracks.

A mono file has no channel cue telling the two voices apart, so this uses speaker
diarization (pyannote.audio) to work out *who* spoke *when*, then writes one track per
speaker. By default both tracks keep the original timing, with silence while the other
person talks. With --delay, turns are laid out one after another with a gap after each.

Quality note: this works well when the two people mostly take turns (a normal call).
It is NOT perfect - similar-sounding voices, background noise, or long overlaps can be
mislabeled, and overlapping speech is not truly un-mixed (a turn may contain a little
of the other person). If you can record one speaker per channel, do that instead.

Setup:
  pip install "pyannote.audio>=4.0" pydub torch     # ffmpeg also required
  pip install audioop-lts                           # only on Python 3.13+
  1. Make a free account at https://huggingface.co
  2. Open https://huggingface.co/pyannote/speaker-diarization-community-1 and accept the conditions
     (older fallback model: https://huggingface.co/pyannote/speaker-diarization-3.1)
  3. Create a token at https://huggingface.co/settings/tokens
  4. export HF_TOKEN=hf_xxx          (or pass --hf-token hf_xxx)

Usage:
  python split_call_mono.py call.wav --speakers 2              # original timing, split by speaker
  python split_call_mono.py call.wav --speakers 2 --delay 1    # turns laid out sequentially with 1s gaps
"""

import argparse
import os
from pydub import AudioSegment


def merge_same_speaker(segs, merge_gap_ms):
    """segs: sorted [(start_ms, end_ms, label)]. Join adjacent same-speaker pieces
    that are closer than merge_gap_ms, so one turn doesn't fragment into many gaps."""
    out = []
    for s, e, label in segs:
        if out and out[-1][2] == label and s - out[-1][1] <= merge_gap_ms:
            out[-1] = (out[-1][0], max(out[-1][1], e), label)
        else:
            out.append((s, e, label))
    return out


def build_tracks(audio, segs, delay_ms, pad_ms):
    """Lay segments out sequentially: active speaker plays, other is silent, gap after
    each. Returns (speaker1_track, speaker2_track), equal length and time-aligned."""
    fr, sw = audio.frame_rate, audio.sample_width

    def silence(ms):
        return AudioSegment.silent(duration=ms, frame_rate=fr).set_sample_width(sw)

    other = {"speaker1": "speaker2", "speaker2": "speaker1"}
    track = {"speaker1": silence(0), "speaker2": silence(0)}
    gap = silence(delay_ms)
    for s, e, key in segs:
        s = max(0, s - pad_ms)
        e = min(len(audio), e + pad_ms)
        seg = audio[s:e]
        track[key] += seg
        track[other[key]] += silence(len(seg))   # other speaker stays silent
        track["speaker1"] += gap                  # gap on both keeps them aligned
        track["speaker2"] += gap
    return track["speaker1"], track["speaker2"]


def build_tracks_aligned(audio, segs, pad_ms):
    """Keep the original timeline: each speaker's track is the full length of the input,
    with their speech at its original position and silence everywhere else."""
    fr, sw = audio.frame_rate, audio.sample_width
    base = AudioSegment.silent(duration=len(audio), frame_rate=fr).set_sample_width(sw)
    track = {"speaker1": base, "speaker2": base}
    for s, e, key in segs:
        s = max(0, s - pad_ms)
        e = min(len(audio), e + pad_ms)
        track[key] = track[key].overlay(audio[s:e], position=s)
    return track["speaker1"], track["speaker2"]


def diarize(input_path, n_speakers, hf_token):
    """Return [(start_ms, end_ms, label)] using pyannote.audio."""
    from pyannote.audio import Pipeline
    try:
        model = "pyannote/speaker-diarization-community-1"
        pipeline = Pipeline.from_pretrained(model, token=hf_token)
    except Exception:
        model = "pyannote/speaker-diarization-3.1"   # fallback for older installs
        pipeline = Pipeline.from_pretrained(model, token=hf_token)
    print(f"Using {model} ...")

    try:  # use GPU if available
        import torch
        if torch.cuda.is_available():
            pipeline.to(torch.device("cuda"))
    except Exception:
        pass

    output = pipeline(input_path, num_speakers=n_speakers)

    # community-1 returns an object with .exclusive_speaker_diarization (non-overlapping,
    # ideal here); 3.1 returns an Annotation directly.
    if hasattr(output, "exclusive_speaker_diarization"):
        annotation = output.exclusive_speaker_diarization
    elif hasattr(output, "speaker_diarization"):
        annotation = output.speaker_diarization
    else:
        annotation = output

    segs = []
    for seg, _, label in annotation.itertracks(yield_label=True):
        segs.append((int(seg.start * 1000), int(seg.end * 1000), label))
    return segs


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("input", help="mono input file (wav, mp3, m4a, ...)")
    ap.add_argument("-o", "--outdir", default=".", help="output folder (default: current)")
    ap.add_argument("--delay", type=float, default=None,
                    help="OPTIONAL: lay turns out one after another with this gap (seconds) after each. "
                         "Omit to keep the original timing (each track = full length of the input).")
    ap.add_argument("--speakers", type=int, default=2, help="number of speakers; 2 for a 1-1 call (default 2)")
    ap.add_argument("--merge-gap", type=int, default=800,
                    help="join same-speaker pieces closer than this (ms) into one turn (default 800)")
    ap.add_argument("--pad", type=int, default=150, help="keep this much audio (ms) around each turn (default 150)")
    ap.add_argument("--hf-token", default=os.environ.get("HF_TOKEN"), help="Hugging Face token (or set HF_TOKEN)")
    args = ap.parse_args()

    if not args.hf_token:
        raise SystemExit("No Hugging Face token. Pass --hf-token or set HF_TOKEN (see setup notes at top of file).")

    # 1) who spoke when
    segs = diarize(args.input, args.speakers, args.hf_token)
    if not segs:
        raise SystemExit("Diarization found no speech.")

    # 2) keep the two most-talkative speakers, map to speaker1 / speaker2
    from collections import defaultdict
    talk = defaultdict(int)
    for s, e, label in segs:
        talk[label] += e - s
    top = [label for label, _ in sorted(talk.items(), key=lambda x: -x[1])[:2]]
    label_map = {top[0]: "speaker1"}
    if len(top) > 1:
        label_map[top[1]] = "speaker2"
    segs = [(s, e, label_map[label]) for s, e, label in segs if label in label_map]
    segs.sort(key=lambda x: x[0])
    segs = merge_same_speaker(segs, args.merge_gap)

    # 3) build the two tracks
    audio = AudioSegment.from_file(args.input).set_channels(1)
    if args.delay is None:
        t1, t2 = build_tracks_aligned(audio, segs, args.pad)   # original timeline
    else:
        t1, t2 = build_tracks(audio, segs, int(args.delay * 1000), args.pad)  # sequential + gaps

    # 4) write two mono WAVs
    os.makedirs(args.outdir, exist_ok=True)
    base = os.path.splitext(os.path.basename(args.input))[0]
    out1 = os.path.join(args.outdir, f"{base}_speaker1.wav")
    out2 = os.path.join(args.outdir, f"{base}_speaker2.wav")
    t1.export(out1, format="wav")
    t2.export(out2, format="wav")

    print(f"{len(segs)} turns detected.")
    print(f"Wrote:\n  {out1}\n  {out2}")
    print(f"  ({len(t1) / 1000:.1f}s each, already time-aligned)")


if __name__ == "__main__":
    main()
