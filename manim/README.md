# Render the k-means++ video

Run these commands from the repository root. The renderer was built with Manim Community 0.22.1 on Python 3.14. FFmpeg must be available on PATH with the `subtitles` filter and `libx264` encoder. The scenes draw their text and formulas with Manim's text engine.

```powershell
python -m venv .venv/manim
.venv/manim/Scripts/python.exe -m pip install -r manim/requirements.txt
.venv/manim/Scripts/python.exe manim/render.py
```

The full render produces `output/video/kmeans_pp.mp4` and its companion `.srt`. The storyboard targets 8 minutes and 33 seconds at 1920 × 1080 and 30 frames per second. It uses local Kokoro narration, on-screen captions, and three parallel Manim workers by default. Kokoro's model and voice files are downloaded on the first narrated render and cached under `data/cache/narration/`. Their checksums are verified before use. [Kokoro model release](https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0)

Use `--voice af_heart` to select the default English voice explicitly, `--speed 1.07` to set the speaking rate, or `--team "Name One, Name Two"` to supply your team's credit. Use `--jobs 1` for a sequential render.

To preview a single scene at 720p, use its class name from [scenes.py](scenes.py).

```powershell
.venv/manim/Scripts/python.exe manim/render.py --preview --scene WeightedDraw
```

Use `--silent` for a captioned export without narration or model downloads. Use `--output path/to/video.mp4` to select the MP4 and subtitle destination. Generated media is ignored by Git.

## Edit the video

- [VIDEO_PLAN.md](VIDEO_PLAN.md) supplies the timestamps and voice script. [scenes.py](scenes.py) controls the visuals. The `self.cue(n)` calls use zero-based sentence numbers within each narration row.
- [narration.py](narration.py) caches sentence audio, sets playback levels, and tapers clip edges before assembly. The renderer builds the subtitles from the same audio timings.
- [video_data.py](video_data.py) reconstructs the teaching example with the repo's initializers and Lloyd optimizer. The measured scenes read the saved [milestone CSVs](../results/milestone/README.md).
- Check the caption and credit placement in the final export. For the public description, include the paper and project links and the required tags `#fithcmus #machinelearning #ai #ml`.
