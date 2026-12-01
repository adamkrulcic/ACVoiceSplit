# ACVoiceSplit

**Hear only the voice of any song, live. No AI, no training, no cloud: one rule from physics.**

Drop a song on the window and the voice comes forward from the band while it plays.
Click once to hear the whole song again and compare.

This program is the working proof for the article
*How Human Hearing Really Works – The Physics of Sound* by Adam Krulčić
([doi.org/10.5281/zenodo.24704428](https://doi.org/10.5281/zenodo.24704428)).

## The rule

Every small piece of a song (one pitch at one moment) lands at one point between the two channels,
the **Claude Collision**:

- low pitches (below 1400 Hz): which side comes first
- high pitches: which side is louder

A singer stands near the middle. Keep only the pieces that land on the singer's point, and the voice comes forward.
Studio mixes rarely put the singer exactly at 0, so the program has one slider: the listening point.
Slide it until the voice is cleanest. That is the whole program: about 20 lines do the work
(`point_mask` in `acvoicesplit.py`).

## What to expect (measured, not promised)

Measured on a studio recording (Deep Purple, "Fireball", 1971, 60 seconds), using the official split
tracks as the answer key:

| | Voice share of what you hear | Voice that survives |
|---|---|---|
| The song as it is | 16% | 100% |
| ACVoiceSplit, point at 0 | 49% | 12% |
| ACVoiceSplit, point slid to the singer (-0.13) | 65% | 21% |

The voice clearly comes forward. It is not as clean as trained AI splitters, and it is not meant to compete
with them. What it shows is something they do not: no training on millions of songs, no model, nothing
learned. Only the physics of two channels, running live on any laptop
(a 3-minute song is processed in about 4 seconds).

Works best on recordings where the singer is in the middle and the band is spread to the sides.
Instruments mixed dead centre (bass, kick drum, snare) stay partly audible.

**In a real room it gets much better.** A studio mix is not a room: the engineer puts bass, kick drum and the
singer's reverb into the middle too. So we also rebuilt a band the way it stands in reality, from its separate
tracks: each player at their own place around a listener, with the true time and loudness differences of a
head. In that simulated room:

| Simulated room (no echo) | Result |
|---|---|
| Voice, listening at the singer's point | 92% of what you hear is voice, 91% of the voice survives |
| Listening aimed at one player at a time | voice 99%, guitar 96% |

In reality every player lands at their own place, so every player can be picked out, not only the voice.
These are computer simulations; recordings of real rooms with microphones in the ears are the next proof.

## Install

1. Python 3.9 or newer
2. [ffmpeg](https://ffmpeg.org/download.html) on your PATH (to open mp3, m4a, ...) — or `pip install soundfile` for wav/flac only
3. `pip install -r requirements.txt`

## Use

```
python acvoicesplit.py                        # a window opens: drop a song on it
python acvoicesplit.py song.mp3               # play the voice in the terminal (Ctrl+C stops)
python acvoicesplit.py song.mp3 --save v.wav  # write the voice to a file
python acvoicesplit.py song.mp3 --point -0.13  # listen at another point
```

Headphones recommended.

## Credits

Idea, model and direction: **Adam Krulčić**, independent researcher, Buzet, Croatia.
Program, measurements and text built and tested with Claude (Anthropic), at his direction.

License: MIT.
