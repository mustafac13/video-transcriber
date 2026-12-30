"""python -m unittest discover -s tests        quick, offline
RUN_WHISPER=1 python -m unittest discover -s tests   also runs the real speech model"""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import transcribe as t  # noqa: E402

CLIP = Path(__file__).parent / "clip.wav"  # computer voice: "the shop needs a new returns desk before christmas"
TT = "https://www.tiktok.com/@u/video/7300000000000000001"
YT = "https://youtu.be/abcdefghijk"


def silent_mp4(path):
    import av
    with av.open(str(path), "w") as c:
        s = c.add_stream("mpeg4", rate=10)
        s.width = s.height = 64
        for shade in range(10):
            for p in s.encode(av.VideoFrame.from_ndarray(np.full((64, 64, 3), shade * 25, np.uint8), format="rgb24")):
                c.mux(p)
        for p in s.encode():
            c.mux(p)


class Links(unittest.TestCase):
    def test_slug(self):
        self.assertEqual(t._slug(TT), "7300000000000000001")
        self.assertEqual(t._slug("https://www.youtube.com/watch?v=abcdefghijk&list=PL1"), "abcdefghijk")
        self.assertRegex(t._slug("https://vm.tiktok.com/ZGdhQxYzk/"), r"^[\w-]+$")

    def test_playlist(self):
        self.assertTrue(t._is_playlist("https://www.youtube.com/playlist?list=PL1"))
        self.assertFalse(t._is_playlist(YT))
        self.assertFalse(t._is_playlist("https://example.com/?list=PL1"))


class Captions(unittest.TestCase):
    def test_headers_tags_and_repeats_removed(self):
        vtt = ("WEBVTT\nKind: captions\nLanguage: en\n\n00:00:00.000 --> 00:00:02.000\nthe returns desk\n\n"
               "00:00:02.000 --> 00:00:04.000\nthe returns desk\n<c>cut the queue</c>\n")
        self.assertEqual(t._vtt_to_text(vtt), "the returns desk cut the queue")


class Routes(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.out = Path(d.name) / "notes"

    def read(self, url):
        return t.process(url, self.out).read_text(encoding="utf-8")

    def test_captions_mean_no_whisper(self):
        with mock.patch.object(t, "fetch_youtube_captions", return_value="hello there"), \
             mock.patch.object(t, "_whisper", side_effect=AssertionError("Whisper should not run")):
            self.assertIn("hello there", self.read(YT))

    def test_long_video_without_captions_is_skipped(self):
        with mock.patch.object(t, "fetch_youtube_captions", return_value=None), \
             mock.patch.object(t, "_yt_duration_s", return_value=t.WHISPER_CEILING_S + 60), \
             mock.patch.object(t, "fetch_video_audio", side_effect=AssertionError("should not download")):
            self.assertIn("SKIPPED", self.read(YT))

    def test_tiktok_speech(self):
        with mock.patch.object(t, "fetch_video_audio", return_value=CLIP), \
             mock.patch.object(t, "_whisper", return_value="spoken words"):
            self.assertIn("spoken words", self.read(TT))

    def test_silent_video_saves_frames(self):
        mp4 = self.out.parent / "s.mp4"
        silent_mp4(mp4)
        with mock.patch.object(t, "fetch_video_audio", return_value=mp4):
            self.assertIn("frame_00000.png", self.read(TT))
        frames = sorted((self.out / t._slug(TT)).glob("*.png"))
        self.assertGreater(len(frames), 1)
        self.assertTrue(all(p.read_bytes().startswith(b"\x89PNG") for p in frames))

    def test_slideshow_lists_images_and_soundtrack(self):
        def fake(url, dest):
            dest.mkdir(parents=True)
            (dest / "1.jpg").write_bytes(b"x")
            (dest / "2.mp3").write_bytes(b"x")
            return t._list_files(dest)
        with mock.patch.object(t, "fetch_video_audio", return_value=None), \
             mock.patch.object(t, "fetch_slideshow", side_effect=fake), \
             mock.patch.object(t, "transcribe_long", return_value="la la"):
            text = self.read(TT)
        self.assertIn("1.jpg", text)
        self.assertNotIn("- 7300000000000000001/2.mp3", text)
        self.assertIn("la la", text)

    def test_one_bad_link_does_not_stop_the_batch(self):
        def fake(url, out):
            if "bad" in url:
                raise RuntimeError("boom")
            return t._write_note("ok", url, "fine", out=out, kind="TikTok")
        with mock.patch.object(t, "process", side_effect=fake), mock.patch("builtins.print"):
            self.assertEqual(t.main(["http://bad", TT, "--out", str(self.out)]), 1)
        self.assertTrue((self.out / "ok.md").exists())


class Slices(unittest.TestCase):
    def test_every_sample_is_transcribed_once(self):
        pcm = np.arange(2.5 * t.SAMPLE_RATE, dtype=np.float32)
        seen = []
        with mock.patch.object(t, "_decode_to_pcm", return_value=pcm), \
             mock.patch.object(t, "_whisper", side_effect=lambda x: seen.append(x) or "w"):
            self.assertEqual(t.transcribe_long(CLIP, chunk_s=1), "w w w")
        self.assertTrue(np.array_equal(np.concatenate(seen), pcm))

    @unittest.skipUnless(os.environ.get("RUN_WHISPER"), "set RUN_WHISPER=1 to run the real model")
    def test_real_speech(self):
        self.assertIn("returns desk", t.transcribe_long(CLIP).lower())


if __name__ == "__main__":
    unittest.main()
