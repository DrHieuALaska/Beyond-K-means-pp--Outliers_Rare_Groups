"""Render the storyboard with Manim, then assemble a captioned MP4 with FFmpeg."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from textwrap import wrap
import wave

import srt

from narration import DEFAULT_SPEED, DEFAULT_VOICE, SAMPLE_RATE, sentence_audio
from video_data import HERE, SCENE_NAMES, chapters, cue_times, estimated_lengths


FPS = 30
CAPTION_STYLE = (
    "FontName=Arial,FontSize=14,Alignment=2,MarginV=13,"
    "BorderStyle=3,Outline=1,Shadow=0,OutlineColour=&H90101B26"
)


def add_captions(subtitles, text, start, length):
    text = text.replace("S S E", "SSE")
    blocks = wrap(text, width=94, break_long_words=False, break_on_hyphens=False)
    total_chars = sum(map(len, blocks))
    for block in blocks:
        duration = length * len(block) / total_chars
        if len(block) > 48:
            breaks = [i for i, char in enumerate(block) if char == " "]
            if breaks:
                split = min(breaks, key=lambda i: abs(2 * i - len(block)))
                block = block[:split] + "\n" + block[split + 1:]
        subtitles.append(srt.Subtitle(
            index=len(subtitles) + 1, start=timedelta(seconds=start),
            end=timedelta(seconds=start + duration), content=block,
        ))
        start += duration


def schedule(selected, clips, work):
    length = sum(chapter.duration for chapter in selected)
    samples = bytearray(2 * SAMPLE_RATE * length) if clips else None
    captions, scene_cues = [], {}
    offset = 0
    for chapter in selected:
        audio = [clips[f"{chapter.name}-{i}"] for i in range(len(chapter.sentences))] if clips else []
        lengths = [len(chunk) / (2 * SAMPLE_RATE) for chunk in audio] if audio else estimated_lengths(chapter)
        starts = cue_times(chapter, lengths)
        scene_cues[chapter.name] = starts
        for i, (text, start, duration) in enumerate(zip(chapter.sentences, starts, lengths, strict=True)):
            add_captions(captions, text, offset + start, duration)
            if samples is not None:
                byte = 2 * round((offset + start) * SAMPLE_RATE)
                samples[byte:byte + len(audio[i])] = audio[i]
        offset += chapter.duration

    if samples is not None:
        with wave.open(str(work / "narration.wav"), "wb") as result:
            result.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
            result.writeframes(samples)
    (work / "captions.srt").write_text(srt.compose(captions), encoding="utf-8")
    (work / "scene_cues.json").write_text(json.dumps(scene_cues), encoding="utf-8")
    return length


def render_scenes(selected, work, resolution, team, jobs):
    env = os.environ.copy()
    env["KMEANS_VIDEO_CUES"] = str(work / "scene_cues.json")
    env["KMEANS_VIDEO_TEAM"] = team
    batches = [[] for _ in range(min(jobs, len(selected)))]
    for chapter in sorted(selected, key=lambda item: item.duration, reverse=True):
        min(batches, key=lambda group: sum(item.duration for item in group)).append(chapter)

    def render_batch(index, batch):
        media = work / f"media-{index}"
        subprocess.run(
            [sys.executable, "-m", "manim", "render", "--media_dir", str(media),
             "--resolution", resolution, "--fps", str(FPS), "--renderer", "cairo",
             "--progress_bar", "none", "--verbosity", "WARNING", "--disable_caching",
             "scenes.py", *(chapter.name for chapter in batch)],
            cwd=HERE, env=env, check=True,
        )

    with ThreadPoolExecutor(max_workers=len(batches)) as pool:
        renders = [pool.submit(render_batch, i, batch) for i, batch in enumerate(batches)]
        for task in renders:
            task.result()

    manifest = []
    for chapter in selected:
        video, = sorted(work.glob(f"media-*/videos/**/{chapter.name}.mp4"))
        manifest += [f"file '{video.relative_to(work).as_posix()}'", f"duration {chapter.duration}"]
    (work / "scenes.ffconcat").write_text("\n".join(manifest) + "\n", encoding="utf-8")


def assemble(work, ffmpeg, length, narrated):
    inputs = ["-f", "concat", "-safe", "0", "-i", "scenes.ffconcat"]
    if narrated:
        inputs += ["-i", "narration.wav", "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "128k"]
    else:
        inputs += ["-an"]
    filters = f"fps={FPS},tpad=stop_mode=clone:stop_duration=1,subtitles=captions.srt:force_style='{CAPTION_STYLE}'"
    subprocess.run(
        [ffmpeg, "-hide_banner", "-loglevel", "warning", "-filter_threads", "3", *inputs, "-vf", filters,
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", "-t", str(length), "video.mp4"],
        cwd=work, check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=SCENE_NAMES, action="append",
                        help="Render only the named scene. Repeat for multiple scenes.")
    parser.add_argument("--preview", action="store_true", help="Render at 720p instead of 1080p.")
    parser.add_argument("--silent", action="store_true", help="Render with captions and without narration.")
    parser.add_argument("--voice", default=DEFAULT_VOICE, help="Name of a Kokoro voice.")
    parser.add_argument("--speed", type=float, default=DEFAULT_SPEED, help="Kokoro speaking speed.")
    parser.add_argument("--jobs", type=int, default=3, help="Maximum number of parallel Manim renders.")
    parser.add_argument("--team", default="", help="Team credit to display on the final card.")
    parser.add_argument("--output", type=Path, help="Output MP4 path. The .srt goes alongside it.")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive.")
    if not 0.5 <= args.speed <= 2.0:
        parser.error("--speed must be between 0.5 and 2.0.")

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit("Install FFmpeg with the subtitles filter and add it to PATH.")
    suffix = ""
    if args.scene:
        suffix = "_" + "_".join(args.scene)
    elif args.preview:
        suffix = "_preview"
    output = (args.output or (HERE.parent / "output/video" / f"kmeans_pp{suffix}.mp4")).resolve()
    if output.suffix.lower() != ".mp4":
        parser.error("--output must have an .mp4 extension.")
    selected = [chapter for chapter in chapters().values() if not args.scene or chapter.name in args.scene]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".build-") as directory:
        work = Path(directory)
        clips = {} if args.silent else sentence_audio(selected, args.voice, args.speed)
        length = schedule(selected, clips, work)
        print(f"Rendering {len(selected)} scene(s), {length} seconds.", flush=True)
        render_scenes(selected, work, "1280,720" if args.preview else "1920,1080", args.team, args.jobs)
        assemble(work, ffmpeg, length, narrated=bool(clips))
        (work / "video.mp4").replace(output)
        (work / "captions.srt").replace(output.with_suffix(".srt"))
    print(f"Video saved to {output}")


if __name__ == "__main__":
    main()
