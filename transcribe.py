"""Turn a TikTok or YouTube link into a Markdown transcript, on your own computer.

YouTube: uses the video's own captions, so even a long video takes seconds.
TikTok, or YouTube with no captions: downloads the audio and runs Whisper locally.
Slideshows and silent videos: saves the pictures next to the note.

Run:  python transcribe.py <url> [<url> ...] [--out notes]
      python transcribe.py --queue links.txt      # one url per line
"""

from __future__ import annotations

import argparse
import datetime as _dt
import os
import re
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np

TIMEOUT = 180  # seconds per download; a stuck fetch must not stall the batch
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "small.en")
WHISPER_CEILING_S = 90 * 60  # no captions: refuse longer audio
CHUNK_S = 5 * 60  # audio slice handed to Whisper at once
SAMPLE_RATE = 16000  # what Whisper expects
_model = None


def _slug(url: str) -> str:
    """A filesystem-safe id from the url (native video id when present)."""
    m = re.search(r"(?:youtu\.be/|[?&]v=)([\w-]{6,})", url)
    if m:
        return m.group(1)
    m = re.search(r"/(?:video|photo)/(\d+)", url)
    if m:
        return m.group(1)
    return re.sub(r"\W+", "-", url.split("://")[-1]).strip("-")[:60]


def _is_youtube(url: str) -> bool:
    return bool(re.search(r"(?:youtube\.com|youtu\.be)/", url))


def _is_playlist(url: str) -> bool:
    """A playlist url, or a watch url carrying a list= param (which yt-dlp
    treats as the playlist). Strip list= from the url to save one video."""
    return _is_youtube(url) and ("list=" in url or "/playlist" in url)


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT)


def _list_files(d: Path) -> list[Path]:
    """os.scandir, not iterdir+is_file: DirEntry.is_file() answers from the
    directory listing itself, so it survives Windows MAX_PATH overruns that
    make Path.stat() fail on gallery-dl's caption-length filenames (which
    silently turned successful slideshow downloads into FAILED notes)."""
    with os.scandir(d) as it:
        return sorted((Path(e.path) for e in it if e.is_file()), key=lambda p: p.name)


def _write_note(slug: str, url: str, body: str, out: Path, kind: str) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    note = out / f"{slug}.md"
    note.write_text(
        f"# {kind} {slug}\n\nSource: {url}\nSaved: {_dt.date.today().isoformat()}\n\n{body}\n",
        encoding="utf-8",
    )
    return note


def _vtt_to_text(vtt: str) -> str:
    """Flatten a WEBVTT caption file to plain prose. Auto-captions repeat the
    previous cue's line as context, so consecutive duplicate lines drop."""
    lines: list[str] = []
    for raw in vtt.splitlines():
        line = raw.strip()
        if (not line or "-->" in line or line.isdigit()
                or line.startswith(("WEBVTT", "Kind:", "Language:", "NOTE", "STYLE"))):
            continue
        line = re.sub(r"<[^>]+>", "", line).strip()
        if not line or (lines and line == lines[-1]):
            continue
        lines.append(line)
    return " ".join(lines)


def fetch_youtube_captions(url: str, dest_dir: Path) -> str | None:
    """Captions without downloading the video. None when the video has none."""
    proc = _run([sys.executable, "-m", "yt_dlp", "--skip-download", "--no-playlist",
                 "--write-subs", "--write-auto-subs", "--sub-langs", "en.*,en",
                 "-o", str(dest_dir / "cap"), url])
    vtts = sorted(dest_dir.glob("*.vtt"))
    if proc.returncode != 0 and not vtts:
        return None
    if not vtts:
        return None
    text = _vtt_to_text(vtts[0].read_text(encoding="utf-8", errors="replace"))
    return text or None


def _yt_duration_s(url: str) -> int | None:
    proc = _run([sys.executable, "-m", "yt_dlp", "--skip-download", "--no-playlist",
                 "--print", "duration", url])
    try:
        return int(float(proc.stdout.strip().splitlines()[-1]))
    except (ValueError, IndexError):
        return None


def expand_playlist(url: str) -> list[str]:
    """Playlist url -> its watch urls (flat, no per-video metadata fetch)."""
    proc = _run([sys.executable, "-m", "yt_dlp", "--flat-playlist", "--print", "id", url])
    ids = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    return [f"https://www.youtube.com/watch?v={vid}" for vid in ids]


def process_youtube(url: str, out: Path) -> Path:
    """One YouTube url -> one note. Captions first;
    Whisper fallback only for caption-less videos under the ceiling."""
    slug = _slug(url)
    with tempfile.TemporaryDirectory() as tmp:
        text = fetch_youtube_captions(url, Path(tmp))
        if text:
            return _write_note(slug, url, f"## Transcript (YouTube captions)\n\n{text}",
                               out=out, kind="YouTube")
        dur = _yt_duration_s(url)
        if dur and dur > WHISPER_CEILING_S:
            return _write_note(
                slug, url,
                f"## SKIPPED - no captions and too long for local transcription\n\n"
                f"Duration {dur // 60} min exceeds the {WHISPER_CEILING_S // 60} min "
                f"Whisper ceiling (small.en runs near real time on this machine). "
                f"Raise WHISPER_CEILING_S in transcribe.py to force it.",
                out=out, kind="YouTube")
        media = fetch_video_audio(url, Path(tmp))
        if media is not None and _has_audio(media):
            words = transcribe_long(media) or "(no speech detected)"
            return _write_note(slug, url, f"## Transcript (local Whisper)\n\n{words}",
                               out=out, kind="YouTube")
        return _write_note(slug, url, "## FAILED\n\nNo captions and the audio "
                           "download failed. Try upgrading yt-dlp.",
                           out=out, kind="YouTube")


def fetch_video_audio(url: str, dest_dir: Path) -> Path | None:
    """Download the media file with yt-dlp. None if this isn't a video post.
    No -x extraction (that needs ffmpeg): faster-whisper reads the audio
    track straight out of the mp4 via PyAV.
    -S vcodec:h264 because TikTok's bytevc1 (h265) renditions advertise an aac
    track but download with no audio stream at all, so `best` silently produced
    audio-less files that got misfiled as "silent video". Harmless on YouTube,
    where a real audio-only format wins the selector before sorting applies."""
    out = dest_dir / "%(id)s.%(ext)s"
    proc = _run([sys.executable, "-m", "yt_dlp", "-f", "bestaudio/best",
                 "-S", "vcodec:h264", "--no-playlist", "-o", str(out), url])
    if proc.returncode != 0:
        return None
    files = _list_files(dest_dir)
    return files[0] if files else None


def _has_audio(path: Path) -> bool:
    """Some TikToks are silent text-on-screen videos; whisper crashes on them."""
    import av

    with av.open(str(path)) as container:
        return len(container.streams.audio) > 0


def _decode_to_pcm(path) -> np.ndarray:
    """Any audio or video file -> mono 16 kHz samples, using PyAV (no ffmpeg needed)."""
    import av
    resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
    chunks = []
    with av.open(str(path)) as container:
        stream = next((s for s in container.streams if s.type == "audio"), None)
        if stream is not None:
            for frame in container.decode(stream):
                for out in resampler.resample(frame):
                    chunks.append(out.to_ndarray().reshape(-1))
            for out in resampler.resample(None):  # flush
                chunks.append(out.to_ndarray().reshape(-1))
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32) / 32768.0


def _whisper(pcm: np.ndarray) -> str:
    global _model
    if _model is None:
        from faster_whisper import WhisperModel
        _model = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8",
                              cpu_threads=os.cpu_count() or 4)
    # beam_size=1: about twice as fast. No prompt: when a slice ends mid-sentence
    # Whisper can write the prompt into the transcript in place of the speech.
    segments, _ = _model.transcribe(pcm, language="en", vad_filter=True, beam_size=1, best_of=1)
    return " ".join(seg.text.strip() for seg in segments).strip()


def transcribe_long(path: Path, chunk_s: float | None = None) -> str:
    """Transcribe in slices, so memory use doesn't grow with the length of the video.

    Whisper prepares the whole clip in memory at once, so long videos ran
    a laptop with under 1 GB free out of memory. Slices don't overlap,
    so a word can be cut at a boundary.
    """
    pcm = _decode_to_pcm(path)
    step = int((chunk_s or CHUNK_S) * SAMPLE_RATE)
    parts = [_whisper(pcm[i:i + step]) for i in range(0, pcm.size, step)]
    return " ".join(p for p in parts if p)


def _png(frame) -> bytes:
    import av

    png = av.CodecContext.create("png", "w")
    png.width, png.height, png.pix_fmt, png.time_base = frame.width, frame.height, "rgb24", Fraction(1, 25)
    packets = png.encode(frame.reformat(format="rgb24")) + png.encode(None)
    return b"".join(bytes(p) for p in packets)


def _save_frames(video: Path, dest: Path, count: int = 8) -> list[Path]:
    """Silent video: save evenly spaced frames to look at instead."""
    import av

    dest.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        step = max(1, stream.frames // count) if stream.frames else 30
        for i, frame in enumerate(container.decode(stream)):
            if i % step:
                continue
            path = dest / f"frame_{i:05d}.png"
            path.write_bytes(_png(frame))
            saved.append(path)
            if len(saved) >= count:
                break
    return saved


def fetch_slideshow(url: str, dest: Path) -> list[Path]:
    """Photo posts: gallery-dl saves the slides and the soundtrack."""
    dest.mkdir(parents=True, exist_ok=True)
    _run([sys.executable, "-m", "gallery_dl", "-D", str(dest), url])
    return _list_files(dest)


def process_tiktok(url: str, out: Path) -> Path:
    slug = _slug(url)
    note = lambda body: _write_note(slug, url, body, out=out, kind="TikTok")  # noqa: E731
    with tempfile.TemporaryDirectory() as tmp:
        media = fetch_video_audio(url, Path(tmp))
        if media is not None:
            if _has_audio(media):
                return note(f"## Transcript\n\n{transcribe_long(media) or '(no speech detected)'}")
            frames = _save_frames(media, out / slug)
            return note("## Silent video: frames saved\n\n" + "\n".join(f"- {slug}/{p.name}" for p in frames))
    files = fetch_slideshow(url, out / slug)
    if not files:
        return note("## FAILED\n\nNo video or slideshow could be downloaded. Try upgrading yt-dlp and gallery-dl.")
    # gallery-dl sometimes returns the video itself when yt-dlp failed
    videos = [p for p in files if p.suffix.lower() in {".mp4", ".webm", ".mov"}]
    if videos and _has_audio(videos[0]):
        return note(f"## Transcript\n\n{transcribe_long(videos[0]) or '(no speech detected)'}")
    audio = [p for p in files if p.suffix.lower() in {".mp3", ".m4a", ".aac", ".wav", ".opus"}]
    body = "## Slideshow: images saved\n\n" + "\n".join(f"- {slug}/{p.name}" for p in files if p not in audio)
    if audio:
        body += f"\n\n## Soundtrack (often song lyrics)\n\n{transcribe_long(audio[0]) or '(no speech detected)'}"
    return note(body)


def process(url: str, out: Path) -> Path:
    return (process_youtube if _is_youtube(url) else process_tiktok)(url, out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("urls", nargs="*")
    ap.add_argument("--queue", help="file with one url per line (# comments ok)")
    ap.add_argument("--out", type=Path, default=Path("notes"), help="folder for the notes (default: notes)")
    args = ap.parse_args(argv)
    urls = list(args.urls)
    if args.queue:
        lines = Path(args.queue).read_text(encoding="utf-8").splitlines()
        urls += [ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("#")]
    if not urls:
        ap.error("no urls given")
    todo: list[str] = []
    for url in urls:
        todo += expand_playlist(url) if _is_playlist(url) else [url]
    failed = 0
    for i, url in enumerate(todo, 1):
        try:
            note = process(url, args.out)
            ok = "## FAILED" not in note.read_text(encoding="utf-8")
            print(f"[{i}/{len(todo)}] {'saved' if ok else 'FAILED'} {note}")
        except Exception as e:  # one bad url must not kill the batch
            ok = False
            print(f"[{i}/{len(todo)}] FAILED {url}: {e}")
        failed += not ok
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
