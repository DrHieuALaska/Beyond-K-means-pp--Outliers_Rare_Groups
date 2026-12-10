"""Synthesize and condition English narration locally with Kokoro."""

from functools import cache
from hashlib import file_digest, sha256
from pathlib import Path
import re
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
from scipy.signal import butter, sosfilt

from video_data import HERE


SAMPLE_RATE = 24000
DEFAULT_VOICE = "af_heart"
DEFAULT_SPEED = 1.07
MODEL_DIR = HERE.parent / "data/cache/narration"
RELEASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
MODEL = ("kokoro-v1.0.int8.onnx", "6e742170d309016e5891a994e1ce1559c702a2ccd0075e67ef7157974f6406cb")
VOICES = ("voices-v1.0.bin", "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d")
HIGHPASS = butter(2, 60, btype="highpass", fs=SAMPLE_RATE, output="sos")


def asset(name, digest):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    path = MODEL_DIR / name
    if path.is_file():
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() == digest:
                return path
    print(f"Downloading local narration asset {name}", flush=True)
    with NamedTemporaryFile(dir=MODEL_DIR, delete=False) as file:
        temporary = Path(file.name)
        try:
            with urlopen(f"{RELEASE}/{name}", timeout=60) as response:
                shutil.copyfileobj(response, file)
            file.close()
            with temporary.open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != digest:
                    raise ValueError(f"Unexpected checksum for narration asset {name}.")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return path


@cache
def synthesizer():
    from kokoro_onnx import Kokoro
    from onnxruntime import InferenceSession, SessionOptions

    options = SessionOptions()
    options.intra_op_num_threads = 3
    options.inter_op_num_threads = 1
    session = InferenceSession(str(asset(*MODEL)), sess_options=options, providers=["CPUExecutionProvider"])
    return Kokoro.from_session(session, str(asset(*VOICES)))


def speech_text(sentence):
    for original, spoken in (
        (r"\bk-means\+\+", "kay means plus plus"),
        (r"\bk-means\b(?!\+)", "kay means"),
        (r"\bNorm25\b", "Norm twenty-five"),
        (r"\bSSE\b", "S S E"),
        (r"\bARI\b", "A R I"),
        (r"\bF1\b", "F one"),
        (r"\bVassilvitskii\b", "Vassilvitsky"),
    ):
        sentence = re.sub(original, spoken, sentence, flags=re.IGNORECASE)
    return sentence


def polish(samples):
    """Trim quiet edges, level the voice, and taper cuts back to digital silence."""
    filtered = sosfilt(HIGHPASS, np.asarray(samples).reshape(-1))
    peak = np.abs(filtered).max()
    if peak <= 0:
        raise ValueError("Narration synthesis returned silence.")
    active = np.flatnonzero(np.abs(filtered) >= peak * 0.008)
    left = max(0, int(active[0]) - round(0.018 * SAMPLE_RATE))
    right = min(len(filtered), int(active[-1]) + round(0.030 * SAMPLE_RATE))
    voice = filtered[left:right]
    rms = np.sqrt(np.mean(np.square(voice)))
    voice *= min(0.12 / rms, 0.79 / peak)
    for seconds, reverse in ((0.012, False), (0.028, True)):
        count = min(round(seconds * SAMPLE_RATE), len(voice) // 2)
        if count:
            edge = voice[::-1] if reverse else voice
            edge[:count] *= np.sin(np.linspace(0, np.pi / 2, count)) ** 2
    return np.rint(voice * 32767).astype("<i2").tobytes()


def sentence_audio(selected, voice, speed):
    pcm_cache = MODEL_DIR / "pcm"
    pcm_cache.mkdir(parents=True, exist_ok=True)
    clips = {}
    for chapter in selected:
        print(f"Narration  {chapter.name}", flush=True)
        for index, sentence in enumerate(chapter.sentences):
            text = speech_text(sentence)
            key = sha256(f"kokoro-v1-edits1|{voice}|{speed}|{text}".encode()).hexdigest()
            path = pcm_cache / f"{key}.pcm"
            if not path.is_file():
                samples, rate = synthesizer().create(text, voice=voice, speed=speed, lang="en-us", trim=False)
                if rate != SAMPLE_RATE:
                    raise ValueError(f"Unexpected narration sample rate {rate}.")
                with NamedTemporaryFile(dir=pcm_cache, delete=False) as file:
                    temporary = Path(file.name)
                    try:
                        file.write(polish(samples))
                        file.close()
                        temporary.replace(path)
                    finally:
                        temporary.unlink(missing_ok=True)
            clips[f"{chapter.name}-{index}"] = path.read_bytes()
    return clips
