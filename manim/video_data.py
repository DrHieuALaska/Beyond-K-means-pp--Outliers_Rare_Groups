"""The storyboard, teaching fixture, and measured values used by the video."""

import csv
from dataclasses import dataclass
from functools import cache
from itertools import product
from pathlib import Path
import re

import numpy as np

from kmeans_bench.initialization.kmeans_pp import KMeansPlusPlusInitializer
from kmeans_bench.initialization.uniform import UniformInitializer
from kmeans_bench.optimization.lloyd import assign, lloyd


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results" / "milestone"
SCENE_NAMES = (
    "Introduction", "Opening", "Objective", "LloydFailure", "FirstSeed",
    "WeightedDraw", "RepeatAndFit", "Guarantee", "Reproduction", "CloudGap",
    "Norm25", "Limitations", "GreedyCapped", "BaselineResults", "Pooling",
    "Enriched", "NewResults", "Rulebook", "Credits",
)
DATASETS = ("cloud", "norm25", "intrusion", "spam")
# Printed trial means from the authors' logs, transcribed in the milestone notes.
CLOUD_ARCHIVE_MEANS = {10: (7920.89, 6152.33), 50: (1866.88, 1138.61)}


@dataclass(frozen=True)
class Chapter:
    name: str
    title: str
    duration: int
    sentences: tuple[str, ...]


def seconds(timestamp):
    minutes, seconds = map(int, timestamp.split(":"))
    return 60 * minutes + seconds


@cache
def chapters():
    storyboard = (HERE / "VIDEO_PLAN.md").read_text(encoding="utf-8")
    rows = re.findall(
        r"^\| (\d+:\d\d)–(\d+:\d\d) \| \*\*(.*?)\*\* \| .*? \| “(.*?)” \|$",
        storyboard.split("## Manim production notes", 1)[0],
        re.MULTILINE,
    )
    previous_end = 0
    result = {}
    for name, (start, end, title, script) in zip(SCENE_NAMES, rows, strict=True):
        start, end = seconds(start), seconds(end)
        if start != previous_end or end <= start:
            raise ValueError("The storyboard timestamps must be contiguous and increasing.")
        sentences = tuple(re.split(r"(?<=[.!?])\s+(?=[A-Z])", script))
        result[name] = Chapter(name, title, end - start, sentences)
        previous_end = end
    if not 300 <= previous_end <= 600:
        raise ValueError("The full storyboard must run between five and ten minutes.")
    return result


def cue_times(chapter, lengths):
    """Keep speech pauses brief and give the last visual a quiet hold."""
    lead = 0.24
    room = (chapter.duration - sum(lengths) - lead) / len(lengths)
    if room < 0:
        raise ValueError(f"Narration for {chapter.name} is longer than its storyboard slot.")
    pause = min(0.65, room)
    starts = np.r_[lead, lead + np.cumsum(np.asarray(lengths[:-1]) + pause)]
    return starts.tolist()


def estimated_lengths(chapter):
    word_counts = [len(sentence.split()) for sentence in chapter.sentences]
    total = min(sum(word_counts) / 2.5, chapter.duration * 0.84)
    return [total * count / sum(word_counts) for count in word_counts]


@dataclass(frozen=True)
class FitFrame:
    centers: np.ndarray
    labels: np.ndarray
    sse: float


@dataclass(frozen=True)
class Demo:
    points: np.ndarray
    uniform_indices: tuple[int, ...]
    plus_indices: tuple[int, ...]
    uniform_trace: tuple[FitFrame, ...]
    plus_trace: tuple[FitFrame, ...]


def fit_trace(points, seeds):
    labels, residuals = assign(points, seeds)
    frames = [FitFrame(seeds, labels, float(residuals.sum()))]
    fit = lloyd(points, seeds, 100)
    for iteration in range(1, fit.iterations + 1):
        update = lloyd(points, seeds, iteration)
        frames.append(FitFrame(update.centers, update.labels, float(update.squared_distances.sum())))
    return tuple(frames)


@cache
def demo():
    small = np.array(list(product((-0.25, 0, 0.25), repeat=2)))
    large = np.array(list(product((-0.8, -0.4, 0, 0.4, 0.8), repeat=2)))
    points = np.vstack((small + (-4, -1.25), small + (-4, 1.25), large + (3, 0)))
    uniform = UniformInitializer().seed(points, 3, np.random.default_rng(23)).indices
    plus = KMeansPlusPlusInitializer().seed(points, 3, np.random.default_rng(23)).indices
    return Demo(points, uniform, plus, fit_trace(points, points[list(uniform)]),
                fit_trace(points, points[list(plus)]))


@cache
def rows(path):
    with (RESULTS / path).open(encoding="utf-8", newline="") as stream:
        return tuple(csv.DictReader(stream))


def reproduction():
    return {
        (dataset, int(row["k"])): (
            float(row["paper_kmeans_pp_improvement_pct"]),
            float(row["observed_kmeans_pp_improvement_pct"]),
            float(row["improvement_gap_percentage_points"]),
        )
        for dataset in DATASETS
        for row in rows(f"{dataset}/paper_comparison.csv")
        if row["metric"] == "mean_final_sse_per_point"
    }


def cloud_gaps():
    for row in rows("cloud/paper_comparison.csv"):
        k = int(row["k"])
        if k not in CLOUD_ARCHIVE_MEANS or row["metric"] != "mean_final_sse_per_point":
            continue
        archive = CLOUD_ARCHIVE_MEANS[k]
        observed = (float(row["observed_uniform"]), float(row["observed_kmeans_pp"]))
        change = tuple(100 * (new / old - 1) for old, new in zip(archive, observed, strict=True))
        yield k, float(row["paper_kmeans_pp_improvement_pct"]), float(row["observed_kmeans_pp_improvement_pct"]), change


def norm25_trials():
    return sorted(
        (row for row in rows("norm25/runs.csv") if row["k"] == "25" and row["method"] == "kmeans_pp"),
        key=lambda row: int(row["trial"]),
    )


def robustness(dataset, scenario, method, metric):
    return next(
        (float(row["mean"]), int(row["run_count"]))
        for row in rows(f"{dataset}/summary.csv")
        if (row["scenario_id"], row["method"], row["metric"]) == (scenario, method, metric)
    )
