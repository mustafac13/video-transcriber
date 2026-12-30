# Video transcriber

Paste a TikTok or YouTube link and get the words as a Markdown note. The speech recognition runs on your own computer, so there's no account, no fee and no minute limit.

Reading a page is quicker than watching a video again, and notes can be searched. I built it because I knew I'd use it myself. The code was written with Claude Code; I decided what it should do and tested it by using it.

## How it works

```
YouTube link ──> has captions? ──yes──> clean them up ─────────────> note
                      │ no
TikTok link ──────────┴──> download the audio ──> Whisper, on your laptop ──> note
       └── slideshow or silent video ──> save the pictures ────────> note
```

- **Captions first.** If YouTube already has captions, there's no download and no speech recognition, so even a long video takes seconds.
- **Long audio is cut into 5 minute slices.** Speech recognition loads a whole clip into memory at once. On a laptop with under 1 GB free, long videos ran out of memory. Slices keep the memory use steady, however long the video is.
- **One bad link doesn't stop the rest.** It's marked as failed and the batch carries on.

## Run

Needs Python 3.10 or newer.

```
pip install -r requirements.txt
python transcribe.py https://www.youtube.com/watch?v=VIDEO_ID
python transcribe.py --queue links.txt --out notes
```

The first video without captions downloads the Whisper `small.en` model once. Set `WHISPER_MODEL=tiny.en` for a faster, less accurate one.

If downloads start failing, run `pip install -U yt-dlp gallery-dl`. TikTok and YouTube change often.

## Tests

```
python -m unittest discover -s tests
```

These run offline with no speech model. Set `RUN_WHISPER=1` to also transcribe a short computer-voice clip with the real model.

## Limits

- English only.
- Slices don't overlap, so a word can be cut in half at a 5 minute boundary.
- Videos over 90 minutes with no captions are skipped, because they'd take too long on a laptop.
- It doesn't read the words inside slideshow pictures. It saves the pictures for you to look at.
- It's for personal notes. The videos belong to the people who made them, so don't repost their words as yours.
