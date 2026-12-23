# audio-separation

Splits a recording of a two-person call into two audio files, one per speaker.

It works on mono recordings, where both voices are mixed into one channel. The script uses
[pyannote.audio](https://github.com/pyannote/pyannote-audio) to detect who spoke when, then
writes a separate WAV file for each person.

## Setup

You need Python 3.10 or newer and [ffmpeg](https://ffmpeg.org/) (on macOS: `brew install ffmpeg`).

1. Install the packages in a virtual environment:

   ```bash
   python3 -m venv .venv
   .venv/bin/pip install "pyannote.audio>=4.0" pydub torch
   ```

   On Python 3.13 or newer, also run:

   ```bash
   .venv/bin/pip install audioop-lts
   ```

2. Get access to the speaker detection model:
   - Sign in at [huggingface.co](https://huggingface.co).
   - Accept the terms of [speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1).
   - Create a Read token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).

3. Set the token in your terminal:

   ```bash
   export HF_TOKEN=hf_xxx
   ```

Don't commit your token to the repo.

## Usage

```bash
.venv/bin/python split_call_mono.py call.wav
```

This writes two files to the current folder:

- `call_speaker1.wav`: the person who talks more
- `call_speaker2.wav`: the other person

Both files are as long as the original. Each person is heard at the same moment as in the
original call, and the track is silent the rest of the time.

The input can be WAV or MP4 (the video is ignored). Other formats that ffmpeg can read, such as
MP3 and M4A, should also work but haven't been tested.

### Turns one after another

Add `--delay` to drop the pauses and play the turns back to back, with a gap in seconds after each:

```bash
.venv/bin/python split_call_mono.py call.wav --delay 1
```

### Options

| Option | Default | What it does |
| --- | --- | --- |
| `-o`, `--outdir` | current folder | Where to save the two files |
| `--delay` | off | Plays turns back to back with this gap, in seconds, after each |
| `--speakers` | `2` | Number of speakers to detect; only the two who talk most are saved |
| `--merge-gap` | `800` | Joins pieces from the same speaker that are closer than this, in ms |
| `--pad` | `150` | Extra audio to keep around each turn, in ms |
| `--hf-token` | `HF_TOKEN` | Hugging Face token, if you don't set the variable |

## Limitations

- When both people talk at once, their voices are not separated.
- Similar voices or background noise can put a turn in the wrong file, so listen to the result.
