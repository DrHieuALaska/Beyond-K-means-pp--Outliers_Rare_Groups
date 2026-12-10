"""Shared visual styling and narration cues for the Manim scenes."""

import json
import os
from pathlib import Path

from manim import Line, Scene, Text, config
import numpy as np

from video_data import chapters, cue_times, estimated_lengths


BG = "#101B26"
GRID = "#2B4050"
WHITE = "#F4F8FC"
MUTED = "#ADC2D0"
CYAN = "#50D4EF"
FONT = "Segoe UI" if os.name == "nt" else "DejaVu Sans"


def loc(x, y):
    return np.array((x, y, 0.0))


def label(text, size=28, color=WHITE, weight="NORMAL", width=None):
    result = Text(text, font=FONT, font_size=size, color=color, weight=weight, line_spacing=0.95)
    if width is not None and result.width > width:
        result.scale_to_fit_width(width)
    return result


def left_label(text, x, y, size=28, color=WHITE, weight="NORMAL", width=None):
    result = label(text, size, color, weight, width)
    return result.move_to(loc(x + result.width / 2, y))


class StoryScene(Scene):
    def setup(self):
        self.camera.background_color = BG
        self.chapter = chapters()[type(self).__name__]
        print(f"  {self.chapter.name}", flush=True)
        cues_path = os.environ.get("KMEANS_VIDEO_CUES")
        if cues_path:
            self.cues = json.loads(Path(cues_path).read_text(encoding="utf-8"))[self.chapter.name]
        else:
            self.cues = cue_times(self.chapter, estimated_lengths(self.chapter))

    def header(self, title, source, kicker=""):
        heading = left_label(title, -6.28, 3.26, 43, WHITE, "BOLD", 12.56)
        separator = Line(loc(-6.28, 2.78), loc(6.28, 2.78), color=GRID, stroke_width=1.8)
        footnote = left_label(source, -6.28, -2.76, 18, MUTED, width=10.9)
        items = [heading, separator, footnote]
        if kicker:
            items.append(left_label(kicker, -6.28, 2.44, 21, CYAN, "BOLD", 12.56))
        self.add(*items)
        return items[-1] if kicker else None

    def hold_until(self, time):
        remaining = round((time - self.time) * config.frame_rate)
        if remaining > 0:
            self.wait(remaining / config.frame_rate, frozen_frame=True)

    def cue(self, sentence, offset=0):
        self.hold_until(self.cues[sentence] + offset)

    def finish(self):
        if self.time > self.chapter.duration + 1 / config.frame_rate:
            raise ValueError(f"{self.chapter.name} exceeded its {self.chapter.duration}-second storyboard slot.")
        self.hold_until(self.chapter.duration)
