"""Manim scenes for the k-means++ storyboard."""

from math import log10
import os
from statistics import fmean

from manim import (
    Circle, Create, Dot, DOWN, FadeIn, FadeOut, GrowFromEdge, Indicate, LEFT,
    Line, MarkupText, Rectangle, RIGHT, RoundedRectangle, Transform, UP, VGroup,
)
import numpy as np

from scene_base import BG, CYAN, FONT, GRID, MUTED, WHITE, StoryScene, label, left_label, loc
from kmeans_bench.optimization.lloyd import assign
from video_data import DATASETS, cloud_gaps, demo, norm25_trials, reproduction, robustness


CARD = "#192936"
GOLD = "#FFC16C"
LILAC = "#ADA9FC"
GREEN = "#64E1AE"
CORAL = "#FF8F7D"
CLUSTER_COLORS = (CYAN, GOLD, LILAC)
PAPER = "Arthur & Vassilvitskii (2007)"
EXAMPLE = PAPER + "  ·  Teaching example drawn by the team"
RUNS = "Team reproduction  ·  results/milestone"
ROBUSTNESS = "Team robustness study  ·  80 fits per method per case"


def box(width, height, x, y, fill=CARD):
    return RoundedRectangle(width=width, height=height, corner_radius=0.19,
                            stroke_color=GRID, stroke_width=1.4,
                            fill_color=fill, fill_opacity=1).move_to(loc(x, y))


def marker(position, color, radius=0.111):
    ring = Circle(radius=radius, stroke_color=color, stroke_width=2.5,
                  fill_color=BG, fill_opacity=1).move_to(position)
    cross = VGroup(
        Line(position - RIGHT * radius * 0.53, position + RIGHT * radius * 0.53, color=color, stroke_width=2),
        Line(position - UP * radius * 0.53, position + UP * radius * 0.53, color=color, stroke_width=2),
    )
    return VGroup(ring, cross)


class PointPlot:
    def __init__(self, points, x=0, y=0, scale=0.84, radius=0.062):
        self.origin = loc(x, y)
        self.scale = scale
        self.points = points
        self.radius = radius
        self.dots = VGroup(*(Dot(self.xy(point), radius=radius, color=MUTED) for point in points))
        self.grid = VGroup(
            *(Line(self.xy((x, -2.25)), self.xy((x, 2.25)), color=GRID, stroke_width=1)
              for x in range(-5, 6)),
            *(Line(self.xy((-5.15, y)), self.xy((5.15, y)), color=GRID, stroke_width=1)
              for y in range(-2, 3)),
        )

    def xy(self, point):
        return self.origin + self.scale * loc(*point)

    def markers(self, centers):
        return VGroup(*(marker(self.xy(point), CLUSTER_COLORS[i]) for i, point in enumerate(centers)))

    def paint(self, labels):
        return [dot.animate.set_color(CLUSTER_COLORS[i]) for dot, i in zip(self.dots, labels, strict=True)]

    def set_colors(self, labels):
        for dot, i in zip(self.dots, labels, strict=True):
            dot.set_color(CLUSTER_COLORS[i])

    def links(self, centers, indices=None, color=CYAN, opacity=0.38):
        indices = range(len(self.points)) if indices is None else indices
        lines = []
        for i in indices:
            point = self.points[i]
            squared = ((centers - point) ** 2).sum(axis=1)
            nearest = int(squared.argmin())
            if squared[nearest] > 0:
                line = Line(self.xy(point), self.xy(centers[nearest]), color=color, stroke_width=1.7)
                lines.append(line.set_stroke(opacity=opacity))
        return VGroup(*lines)


def comparison_panel(fit, x, title, accent):
    panel = box(6.25, 3.86, x, -0.07)
    plot = PointPlot(demo().points, x, -0.05, scale=0.55, radius=0.047)
    plot.set_colors(fit.labels)
    centers = plot.markers(fit.centers)
    heading = left_label(title, x - 2.81, 1.43, 29, WHITE, "BOLD")
    score = left_label(f"SSE  {fit.sse:.2f}", x - 2.81, -1.60, 32, accent, "BOLD")
    return VGroup(panel, plot.grid, plot.dots, centers, heading, score)


def comparison():
    fixture = demo()
    return VGroup(
        comparison_panel(fixture.uniform_trace[-1], -3.21, "Uniform start", GOLD),
        comparison_panel(fixture.plus_trace[-1], 3.21, "k-means++ start", GREEN),
    )


class Introduction(StoryScene):
    def construct(self):
        self.header("What is clustering?", EXAMPLE, "Group observations using their features")
        plot = PointPlot(demo().points, 0.1, -0.04, scale=0.76)
        feature_1 = label("Feature 1", 21, MUTED).move_to(loc(0, -2.07))
        feature_2 = label("Feature 2", 21, MUTED).rotate(np.pi / 2).move_to(loc(-4.18, 0))
        graphic = VGroup(plot.grid, plot.dots, feature_1, feature_2)
        self.play(FadeIn(graphic), run_time=0.95)
        self.cue(2)
        self.play(Indicate(plot.dots[11], color=CYAN), run_time=0.65)
        self.cue(3)
        fit = demo().plus_trace[-1]
        centers = plot.markers(fit.centers)
        self.play(*plot.paint(fit.labels), FadeIn(centers), run_time=0.9)
        self.cue(4)
        card = VGroup(
            label("k-means++", 91, CYAN, "BOLD").move_to(loc(0, 0.86)),
            label("The Advantages of Careful Seeding", 39, WHITE).move_to(loc(0, -0.15)),
            label("David Arthur and Sergei Vassilvitskii  ·  SODA 2007", 26, MUTED).move_to(loc(0, -1.15)),
        )
        self.play(FadeOut(graphic), FadeOut(centers), FadeIn(card), run_time=0.8)
        self.finish()


class Opening(StoryScene):
    def construct(self):
        self.header("Same points, two answers", EXAMPLE, "43 points  ·  k = 3")
        plot = PointPlot(demo().points, 0, 0)
        initial = VGroup(plot.grid, plot.dots)
        self.play(FadeIn(initial), run_time=1)
        self.cue(2)
        panels = comparison()
        self.play(FadeOut(initial), FadeIn(panels), run_time=1)
        self.cue(3)
        merged = RoundedRectangle(width=0.92, height=2.08, corner_radius=0.15,
                                  stroke_color=GOLD, stroke_width=2.3).move_to(loc(-5.41, -0.05))
        split = RoundedRectangle(width=1.32, height=1.20, corner_radius=0.15,
                                 stroke_color=GOLD, stroke_width=2.3).move_to(loc(-1.56, -0.05))
        annotations = VGroup(merged, split, label("Merged", 20, GOLD).move_to(loc(-5.41, -1.30)),
                             label("Split", 20, GOLD).move_to(loc(-1.56, -0.89)))
        self.play(FadeIn(annotations), run_time=0.7)
        self.cue(4)
        self.play(Indicate(panels[1][4], color=GREEN), run_time=0.9)
        self.cue(6)
        title = label("k-means++", 104, CYAN, "BOLD").move_to(loc(0, 0.50))
        subtitle = label("The advantages of careful seeding", 37, WHITE).move_to(loc(0, -0.67))
        self.play(FadeOut(panels), FadeOut(annotations), FadeIn(title, shift=UP * 0.18), FadeIn(subtitle))
        self.finish()


class Objective(StoryScene):
    def construct(self):
        self.header("What k-means measures", EXAMPLE, "Total squared distance to the nearest center")
        fixture = demo()
        fit = fixture.uniform_trace[0]
        plot = PointPlot(fixture.points, -2.0, -0.05, scale=0.73)
        self.add(plot.grid, plot.dots)
        self.cue(1)
        self.play(FadeIn(plot.markers(fit.centers)), run_time=0.7)
        self.cue(2)
        self.play(*plot.paint(fit.labels), run_time=0.8)
        self.cue(3)
        sample = (0, 12)
        lines = plot.links(fit.centers, sample, GOLD, 1)
        self.play(Create(lines), run_time=1.2)
        self.cue(4)
        card = box(4.20, 2.95, 4.07, 0.05)
        formula = label("Σ [nearest distance]²", 31, CYAN, "BOLD", 3.80).move_to(loc(4.07, 1.00))
        value = label(f"SSE  {fit.sse:.2f}", 29, WHITE).move_to(loc(4.07, -1.00))
        self.play(FadeIn(card), FadeIn(formula), FadeIn(value))
        self.cue(5)
        areas = VGroup()
        for i, x in zip(sample, (3.35, 4.95), strict=True):
            distance = np.linalg.norm(fixture.points[i] - fit.centers[fit.labels[i]])
            side = 0.58 * distance
            square = Rectangle(width=side, height=side, color=GOLD, stroke_width=2,
                               fill_color=GOLD, fill_opacity=0.24).move_to(loc(x, -0.54 + side / 2))
            areas.add(square)
        self.play(Transform(lines.copy(), areas), run_time=1.3)
        self.finish()


class LloydFailure(StoryScene):
    def construct(self):
        self.header("How Lloyd gets stuck", EXAMPLE, "Uniform initialization  ·  one illustrated trial")
        fixture = demo()
        frames = fixture.uniform_trace
        plot = PointPlot(fixture.points, -1.30, -0.15, scale=0.83)
        self.add(plot.grid, plot.dots)
        centers = plot.markers(frames[0].centers)
        card = box(3.68, 3.21, 4.55, 0.0)
        step = left_label("Start", 3.03, 0.99, 27, CYAN, "BOLD")
        score = left_label(f"SSE  {frames[0].sse:.2f}", 3.03, -0.09, 36, GOLD, "BOLD")
        self.play(FadeIn(centers), FadeIn(card), FadeIn(step), FadeIn(score), run_time=0.8)
        self.cue(1)
        self.play(Transform(step, left_label("Assign", 3.03, 0.99, 27, CYAN, "BOLD")),
                  *plot.paint(frames[0].labels), run_time=1.05)
        self.cue(2)
        self.play(Transform(step, left_label("Move to means", 3.03, 0.99, 27, CYAN, "BOLD")),
                  Transform(centers, plot.markers(frames[1].centers)), run_time=1.55)
        self.play(*plot.paint(frames[1].labels),
                  Transform(score, left_label(f"SSE  {frames[1].sse:.2f}", 3.03, -0.09, 36, GOLD, "BOLD")))
        self.cue(3)
        for iteration, frame in enumerate(frames[2:], start=2):
            self.play(Transform(centers, plot.markers(frame.centers)),
                      Transform(step, left_label(f"Update {iteration}", 3.03, 0.99, 27, CYAN, "BOLD")),
                      Transform(score, left_label(f"SSE  {frame.sse:.2f}", 3.03, -0.09, 36, GOLD, "BOLD")),
                      *plot.paint(frame.labels), run_time=0.8)
        self.cue(5)
        merged = RoundedRectangle(width=1.2, height=3.12, corner_radius=0.17, stroke_color=CYAN,
                                  stroke_width=2.2).move_to(plot.xy((-4, 0)))
        split = RoundedRectangle(width=1.85, height=1.85, corner_radius=0.17, stroke_color=GOLD,
                                 stroke_width=2.2).move_to(plot.xy((3, 0)))
        self.play(Create(merged), Create(split), run_time=0.8)
        self.cue(6)
        self.play(Transform(step, left_label("Assignments stable", 3.03, 0.99, 27, GREEN, "BOLD", 3.0)))
        self.finish()


class FirstSeed(StoryScene):
    def construct(self):
        self.header("Choose the first seed", PAPER + "  ·  §2, step 1a", "Every point starts with equal odds")
        fixture = demo()
        plot = PointPlot(fixture.points, 0, -0.15)
        self.add(plot.grid, plot.dots)
        self.cue(1)
        indices = fixture.plus_indices
        first = plot.markers(fixture.points[list(indices[:1])])
        self.play(FadeIn(first, scale=1.4), run_time=0.8)
        self.cue(2)
        shared = label("Same first seed in both runs", 26, CYAN).move_to(loc(0, -2.34))
        self.play(FadeIn(shared), Indicate(first, color=CYAN), run_time=0.8)
        self.cue(4)
        lines = plot.links(fixture.points[list(indices[:1])], [4, 10, 21, 29, 35, 42])
        self.play(Create(lines), run_time=1.4)
        self.finish()


class WeightedDraw(StoryScene):
    def construct(self):
        self.header("See a D² draw", PAPER + "  ·  §2, step 1b", "D(x) is the distance to the nearest chosen seed")
        fixture = demo()
        first = fixture.points[list(fixture.plus_indices[:1])]
        plot = PointPlot(fixture.points, -2.46, -0.11, scale=0.69)
        self.add(plot.grid, plot.dots, plot.markers(first))
        card = box(4.36, 3.76, 4.14, -0.02)
        weights_title = left_label("Distance → weight", 2.28, 1.37, 29, WHITE, "BOLD")
        self.cue(1)
        self.play(FadeIn(card), FadeIn(weights_title), run_time=0.7)
        for sentence, index, y, color in ((2, 4, 0.69, CYAN), (3, 10, -0.37, GOLD)):
            self.cue(sentence)
            distance = np.linalg.norm(fixture.points[index] - first[0])
            line = plot.links(first, [index], color=color, opacity=1)
            caption = left_label(f"{distance:g}² = {distance**2:g}", 2.29, y, 29, color)
            bar = Rectangle(width=distance**2 / 6.25 * 3.60, height=0.12,
                            fill_color=color, fill_opacity=1, stroke_width=0)
            bar.move_to(loc(2.29 + bar.width / 2, y - 0.36))
            self.play(Create(line), FadeIn(caption), GrowFromEdge(bar, LEFT), run_time=1)
        self.cue(4)
        ratio = left_label("100× the weight", 2.28, -1.43, 27, GOLD, "BOLD")
        self.play(FadeIn(ratio), run_time=0.6)
        self.cue(5)
        probability = label("P(x) = D(x)² / Σ D(y)²", 28, CYAN, "BOLD", 4.08).move_to(loc(4.14, 1.39))
        self.play(Transform(weights_title, probability), run_time=1)
        self.cue(7)
        next_seed = marker(plot.xy(fixture.points[fixture.plus_indices[1]]), GOLD)
        selection = label("Second seed", 24, GOLD).move_to(loc(-0.31, 1.44))
        self.play(FadeIn(next_seed, scale=1.5), FadeIn(selection), run_time=1)
        self.finish()


class RepeatAndFit(StoryScene):
    def construct(self):
        self.header("Update, draw again, then fit", EXAMPLE, "k-means++ initialization followed by Lloyd")
        fixture = demo()
        seeds = fixture.points[list(fixture.plus_indices)]
        plot = PointPlot(fixture.points, 0, -0.17)
        links = plot.links(seeds[:1], (5, 10, 16, 22, 25, 29, 39, 41))
        graph = VGroup(plot.grid, plot.dots)
        centers = plot.markers(seeds[:2])
        self.add(graph, links, centers)
        self.cue(1)
        self.play(Transform(links, plot.links(seeds[:2], (5, 10, 16, 22, 25, 29, 39, 41))), run_time=1.2)
        self.cue(2)
        self.play(Indicate(plot.dots[10], color=LILAC), run_time=0.8)
        self.cue(3)
        self.play(Transform(centers, plot.markers(seeds)), FadeOut(links), run_time=0.9)
        self.cue(4)
        fitted = fixture.plus_trace[-1]
        self.play(Transform(centers, plot.markers(fitted.centers)), *plot.paint(fitted.labels), run_time=1.3)
        self.cue(5)
        self.play(FadeOut(graph), FadeOut(centers), FadeIn(comparison()), run_time=0.9)
        self.finish()


class Guarantee(StoryScene):
    def construct(self):
        self.header("What the paper guarantees", PAPER + "  ·  Theorem 3.1", "An expectation over random starts")
        fixture = demo()
        plot = PointPlot(fixture.points, 0, 0.02, scale=0.75)
        first = fixture.points[list(fixture.plus_indices[:1])]
        links = plot.links(first, [20, 22, 24, 29, 36, 39])
        ring = Circle(radius=0.94, stroke_color=GOLD, stroke_width=2, fill_color=GOLD,
                      fill_opacity=0.1).move_to(plot.xy((3, 0)))
        center = plot.markers(first)
        self.add(plot.grid, ring, links, plot.dots, center)
        second = fixture.points[list(fixture.plus_indices[:2])]
        self.play(Transform(center, plot.markers(second)),
                  Transform(links, plot.links(second, [20, 22, 24, 29, 36, 39])), run_time=1.5)
        self.cue(1)
        formula = MarkupText(
            'E[Φ<sub>seed</sub>]  ≤  <span foreground="#50D4EF">8(ln k + 2)</span>  Φ<sub>opt</sub>',
            font=FONT, font_size=62, color=WHITE,
        ).move_to(loc(0, 0.68))
        panel = box(11.5, 3.46, 0, -0.15)
        self.play(FadeOut(VGroup(plot.grid, ring, links, plot.dots, center)),
                  FadeIn(panel), FadeIn(formula), run_time=1.1)
        self.cue(2)
        terms = VGroup(
            label("Expected initial SSE", 28, CYAN).move_to(loc(-3.70, -0.37)),
            label("Best possible SSE", 28, MUTED).move_to(loc(3.73, -0.37)),
        )
        self.play(FadeIn(terms))
        self.cue(3)
        growth = label("Logarithmic in k", 26, CYAN).move_to(loc(0, -1.18))
        self.play(FadeIn(growth))
        self.cue(4)
        self.play(Transform(growth, label("Lloyd can only reduce SSE or leave it unchanged", 25, GREEN)
                            .move_to(loc(0, -1.18))))
        self.cue(5)
        self.play(Transform(growth, label("Individual starts can have different outcomes", 25, GOLD)
                            .move_to(loc(0, -1.18))))
        self.finish()


def horizontal_chart(title, unit, entries, maximum, decimals=3):
    frame = VGroup(
        box(12.52, 4.20, 0, -0.09),
        left_label(title, -5.93, 1.62, 29, WHITE, "BOLD", 11.65),
        left_label(unit, -5.93, 1.11, 22, MUTED, width=11.65),
    )
    stripes = []
    for i, (name, value, color) in enumerate(entries):
        y = 0.29 - 1.08 * i
        bar = Rectangle(width=6.0 * value / maximum, height=0.28, fill_color=color,
                        fill_opacity=1, stroke_width=0)
        bar.move_to(loc(-1.76 + bar.width / 2, y))
        track = Rectangle(width=6.0, height=0.28, fill_color=GRID, fill_opacity=1,
                          stroke_width=0).move_to(loc(1.24, y))
        frame.add(track, left_label(name, -5.93, y, 26, WHITE, width=3.80))
        score = label(f"{value:.{decimals}f}" + ("%" if maximum == 100 else ""),
                      31, color, "BOLD").move_to(loc(5.16, y))
        stripes.append((bar, score))
    frame.add(label("0", 20, MUTED).move_to(loc(-1.76, -1.57)),
              label(f"{maximum:g}" + ("%" if maximum == 100 else ""),
                    20, MUTED).move_to(loc(4.24, -1.57)))
    return frame, stripes


class Reproduction(StoryScene):
    def construct(self):
        stage = self.header("Did the result reproduce?", RUNS + "  ·  Paper Tables 1–4",
                            "20 paired starts per method and setting")
        evidence = reproduction()
        grid = VGroup(box(9.76, 4.27, 0, -0.10))
        headers = VGroup(*(label(f"k = {k}", 27, WHITE, "BOLD").move_to(loc(x, 1.50))
                           for x, k in zip((-0.9, 1.22, 3.34), (10, 25, 50), strict=True)))
        cells = []
        for row, dataset in enumerate(DATASETS):
            y = 0.73 - 0.79 * row
            name = {"norm25": "Norm25"}.get(dataset, dataset.capitalize())
            grid.add(left_label(name, -4.55, y, 26))
            for x, k in zip((-0.9, 1.22, 3.34), (10, 25, 50), strict=True):
                gap = evidence[dataset, k][2]
                color = GREEN if abs(gap) <= 1 else GOLD
                precision = 3 if 0 < abs(gap) < 0.01 else 2
                cell = label(f"{gap:+.{precision}f} pp", 25, color).move_to(loc(x, y))
                cells.append(cell)
        self.play(FadeIn(grid), run_time=0.8)
        self.cue(1)
        self.play(FadeIn(headers), run_time=0.8)
        self.cue(2)
        paper, python, _ = evidence["cloud", 25]
        chart, bars = horizontal_chart("Cloud  ·  k = 25", "Mean final SSE reduction versus uniform",
                                       (("Paper", paper, MUTED), ("Our runs", python, GREEN)), 100, 2)
        self.play(FadeOut(grid), FadeOut(headers), FadeIn(chart))
        for sentence, (bar, score) in zip((3, 4), bars, strict=True):
            self.cue(sentence)
            self.play(GrowFromEdge(bar, LEFT), FadeIn(score), run_time=0.9)
        self.cue(5)
        close = sum(abs(gap) <= 1 for _, _, gap in evidence.values())
        note = label(f"{close} of {len(evidence)} within one percentage point", 25, GREEN, "BOLD").move_to(loc(0, -2.43))
        gap_label = left_label("Gap in mean SSE reduction  ·  Python minus paper", -6.28, 2.44, 21, CYAN, "BOLD")
        self.play(FadeOut(chart), FadeOut(VGroup(*(item for pair in bars for item in pair))),
                  Transform(stage, gap_label), FadeIn(grid), FadeIn(headers),
                  FadeIn(VGroup(*cells)), FadeIn(note), run_time=0.9)
        self.finish()


class CloudGap(StoryScene):
    def construct(self):
        self.header("Why Cloud moved at k = 10 and 50", RUNS + "  ·  Archived Cloud trial logs",
                    "SSE changes versus the archive  ·  Reduction measured against uniform")
        table = VGroup(
            box(12.45, 3.70, 0, -0.02),
            left_label("Setting", -5.80, 1.16, 23, MUTED, "BOLD"),
            label("Uniform SSE", 23, CYAN, "BOLD").move_to(loc(-2.85, 1.16)),
            label("k-means++ SSE", 23, MUTED, "BOLD").move_to(loc(0.54, 1.16)),
            label("Reported reduction", 23, MUTED, "BOLD").move_to(loc(4.12, 1.16)),
            Line(loc(-5.86, 0.77), loc(5.86, 0.77), color=GRID),
        )
        self.cue(1)
        self.play(FadeIn(table), run_time=0.6)
        for sentence, y, (k, paper, ours, (uniform_change, plus_change)) in zip(
            (2, 3), (0.24, -0.69), cloud_gaps(), strict=True,
        ):
            self.cue(sentence)
            row = VGroup(
                left_label(f"k = {k}", -5.80, y, 28, WHITE, "BOLD"),
                label(f"{uniform_change:+.2f}%", 36, CYAN, "BOLD").move_to(loc(-2.85, y)),
                label(f"{plus_change:+.2f}%", 29, WHITE).move_to(loc(0.54, y)),
                label(f"{paper:.2f}% → {ours:.2f}%", 27, GOLD).move_to(loc(4.12, y)),
            )
            self.play(FadeIn(row, shift=UP * 0.10), run_time=0.65)
        self.cue(4)
        replay = label("Same starting centers → same final SSE to archived precision", 23, GREEN, "BOLD",
                       11.60).move_to(loc(0, -2.34))
        self.play(FadeIn(replay), run_time=0.6)
        self.finish()


class Norm25(StoryScene):
    def construct(self):
        self.header("One bad start changes the mean", RUNS + "  ·  Norm25 raw trial results",
                    "Norm25  ·  k = 25  ·  k-means++")
        trials = norm25_trials()
        values = [float(row["final_sse_per_point"]) for row in trials]
        peak = max(range(len(values)), key=values.__getitem__)
        x_start, x_end, y_floor, y_top = -5.16, 2.15, -1.67, 1.48
        point_x = lambda i: x_start + (i + 0.5) * (x_end - x_start) / len(trials)
        point_y = lambda log_value: y_floor + (log_value - 1) / 3 * (y_top - y_floor)
        grid = VGroup(box(8.90, 4.09, -1.68, -0.08),
                      left_label("Final SSE per point (log scale)", -5.87, 1.72, 22, MUTED),
                      label("Trial", 20, MUTED).move_to(loc(-1.48, -1.98)))
        for power in range(1, 5):
            y = point_y(power)
            grid.add(Line(loc(x_start, y), loc(x_end, y), color=GRID, stroke_width=1.3),
                     label(f"{10**power:,}", 18, MUTED).move_to(loc(-5.60, y)))
        for i in (0, 4, 9, 14, 19):
            grid.add(label(str(i + 1), 17, MUTED).move_to(loc(point_x(i), -1.79)))
        dots = VGroup(*(Dot(loc(point_x(i), point_y(log10(value))), radius=0.073, color=GREEN)
                        for i, value in enumerate(values) if i != peak))
        self.add(grid)
        self.cue(1)
        self.play(FadeIn(dots), run_time=1.1)
        self.cue(2)
        peak_point = loc(point_x(peak), point_y(log10(values[peak])))
        self.play(FadeIn(Dot(peak_point, color=CORAL, radius=0.11)),
                  FadeIn(label(f"Trial {peak + 1}  ·  {values[peak]:,.2f}", 21, CORAL, "BOLD")
                         .move_to(peak_point + LEFT * 1.55 + DOWN * 0.22)), run_time=0.8)
        self.cue(3)
        count = round(float(trials[peak]["inlier_seed_coverage"]) * 25)
        stats = VGroup(
            box(3.22, 4.09, 4.64, -0.08),
            left_label("Typical", 3.29, 1.38, 22, MUTED),
            left_label(f"{np.median(values):.3f}", 3.29, 0.88, 36, GREEN, "BOLD"),
            left_label("Mean", 3.29, 0.20, 22, MUTED),
            left_label(f"{fmean(values):.3f}", 3.29, -0.30, 36, CORAL, "BOLD"),
            left_label(f"{count} of 25 groups\nseeded in trial {peak + 1}", 3.29, -1.34, 20, MUTED, width=2.76),
        )
        self.play(FadeIn(stats), run_time=1)
        self.cue(4)
        self.play(FadeIn(label("Lower mean SSE at all 12 settings", 25, GREEN, "BOLD")
                         .move_to(loc(0, -2.45))))
        self.finish()


def small_groups(plot):
    offsets = ((0, 0), (0.19, 0.15), (-0.11, 0.20), (-0.18, -0.10))
    return VGroup(
        *(VGroup(*(Dot(plot.xy((x + dx, y + dy)), radius=0.065, color=LILAC) for dx, dy in offsets))
          for x, y in ((-1.8, 1.30), (1.0, -1.48)))
    )


class Limitations(StoryScene):
    def construct(self):
        self.header("Where distance weighting struggles", PAPER + "  ·  §2–3  ·  Team stress-test schematic",
                    "A fixed budget of centers to place")
        plot = PointPlot(demo().points, -1.63, -0.04, scale=0.77)
        first = plot.markers(demo().points[[1]])
        self.add(plot.grid, plot.dots, first)
        self.cue(1)
        noise = Dot(plot.xy((4.62, 1.85)), radius=0.092, color=CORAL)
        line = Line(first[0].get_center(), noise.get_center(), color=CORAL, stroke_width=2.2)
        noise_tag = left_label("Isolated outlier", 2.20, 1.44, 28, CORAL, "BOLD")
        self.play(FadeIn(noise), Create(line), FadeIn(noise_tag), run_time=0.9)
        self.cue(2)
        rares = small_groups(plot)[1]
        support = Circle(radius=0.30, color=LILAC, stroke_width=2).move_to(rares.get_center())
        rare_tag = left_label("Genuine rare group", 2.20, -0.91, 28, LILAC, "BOLD")
        self.play(FadeIn(rares), Create(support), FadeIn(rare_tag), run_time=0.9)
        self.cue(3)
        message = label("One unusually far point can compete with a small group", 24, GOLD,
                        width=11.75).move_to(loc(0, -2.31))
        self.play(FadeIn(message), run_time=0.65)
        self.finish()


class GreedyCapped(StoryScene):
    def construct(self):
        self.header("Greedy and Capped k-means++", "Team variants  ·  Capped D² sampling and full-data SSE scoring",
                    "Two ways to change how the next seed is selected")
        fixture = demo()
        first = fixture.points[list(fixture.plus_indices[:1])]
        plot = PointPlot(fixture.points, -2.22, -0.03, scale=0.72)
        self.add(plot.grid, plot.dots, plot.markers(first))
        card = box(4.44, 3.63, 4.06, -0.01)
        draws = (4, 10, 35)
        colors = (LILAC, GOLD, GREEN)
        candidates = VGroup(*(marker(plot.xy(fixture.points[index]), color)
                              for index, color in zip(draws, colors, strict=True)))
        self.play(FadeIn(card), FadeIn(candidates), run_time=0.8)
        self.cue(1)
        costs = [assign(fixture.points, np.vstack((first, fixture.points[index])))[1].sum() for index in draws]
        best = int(np.argmin(costs))
        scorecard = VGroup(left_label("Greedy · add one candidate", 2.12, 1.32, 24, WHITE, "BOLD", 3.90))
        for index, (score, color) in enumerate(zip(costs, colors, strict=True)):
            y = 0.66 - 0.57 * index
            scorecard.add(Dot(loc(2.28, y), radius=0.068, color=color),
                          left_label(f"Full SSE {score:.1f}", 2.52, y, 23, color))
        scorecard.add(left_label("Keep the lowest score", 2.12, -1.30, 23, GREEN, "BOLD"))
        self.play(FadeIn(scorecard), Indicate(candidates[best], color=GREEN), run_time=1)
        self.cue(2)
        weights = VGroup(left_label("Capped · sampling weights", 2.12, 1.32, 24, WHITE, "BOLD", 3.92))
        bars = VGroup()
        for index, width in enumerate((0.20, 0.55, 3.32)):
            y = 0.66 - index * 0.57
            bar = Rectangle(width=width, height=0.14, fill_color=colors[index], fill_opacity=1, stroke_width=0)
            bars.add(bar.move_to(loc(2.23 + width / 2, y)))
        ceiling = Line(loc(3.52, -0.83), loc(3.52, 0.88), color=CYAN, stroke_width=2.4)
        cap_label = left_label("Cap", 3.62, 0.87, 21, CYAN, "BOLD")
        self.play(FadeOut(scorecard), FadeIn(weights), FadeIn(bars), Create(ceiling), FadeIn(cap_label), run_time=0.8)
        self.cue(3)
        self.play(bars[-1].animate.stretch_to_fit_width(1.29).move_to(loc(2.875, -0.48)), run_time=0.7)
        self.cue(4)
        combined = label("Cap weights  →  Draw candidates  →  Score by full SSE", 27, CYAN, "BOLD",
                         width=11.85).move_to(loc(0, -2.28))
        self.play(FadeIn(combined), run_time=0.75)
        self.finish()


class BaselineResults(StoryScene):
    def construct(self):
        self.header("Better outlier recovery, weak rare F1", ROBUSTNESS, "Two synthetic settings")
        base, _ = robustness("remote_outliers", "zero_diffuse_5pct", "kmeans_pp", "inlier_ari")
        capped, _ = robustness("remote_outliers", "zero_diffuse_5pct", "capped_greedy_pp_1", "inlier_ari")
        chart, bars = horizontal_chart("5% diffuse contamination", "Mean inlier ARI  ·  higher is better",
                                       (("k-means++", base, MUTED), ("Capped-greedy · cap 1", capped, GREEN)), 1)
        self.add(chart)
        self.cue(1)
        for bar, score in bars:
            self.play(GrowFromEdge(bar, LEFT), FadeIn(score), run_time=0.66)
        self.cue(2)
        rare = [robustness("rare_clusters", "one_clean_1pct", method, "rare_f1_min")[0]
                for method in ("kmeans_pp", "capped_greedy_pp_1")]
        rare_chart, rare_bars = horizontal_chart("One genuine 1% rare group · clean data", "Mean rare-group F1",
                                                (("k-means++", rare[0], MUTED),
                                                 ("Capped-greedy · cap 1", rare[1], GOLD)), 1)
        self.play(FadeOut(VGroup(chart, *(part for bar in bars for part in bar))), FadeIn(rare_chart),
                  run_time=0.75)
        self.cue(3)
        for bar, score in rare_bars:
            self.play(GrowFromEdge(bar, LEFT), FadeIn(score), run_time=0.65)
        self.cue(4)
        definition = label("F1 balances finding group members and keeping unrelated points out", 23, CYAN,
                           width=11.7).move_to(loc(0, -2.39))
        self.play(FadeIn(definition), run_time=0.65)
        self.finish()


def pool_board():
    board = box(4.32, 4.06, 4.05, -0.06)
    title = label("Candidate pool", 29, WHITE, "BOLD").move_to(loc(4.05, 1.37))
    count = label("15 candidates", 25, MUTED).move_to(loc(4.05, -1.42))
    candidates = VGroup(*(Dot(loc(2.78 + 0.63 * (i % 5), 0.70 - 0.49 * (i // 5)),
                              radius=0.081, color=MUTED) for i in range(15)))
    return VGroup(board, title, count), candidates


class Pooling(StoryScene):
    def construct(self):
        self.header("Pooling: start with more options", "Team initialization  ·  Mixed pool plus backward SSE pruning",
                    "k = 5  ·  schematic")
        steps = VGroup(
            left_label("1  Draw extra candidates", -5.9, 1.27, 33, WHITE, "BOLD"),
            left_label("2  Prune to five", -5.9, -0.15, 33, WHITE, "BOLD"),
            left_label("3  Start Lloyd", -5.9, -1.27, 33, WHITE, "BOLD"),
        )
        board, candidates = pool_board()
        self.add(steps[0])
        self.cue(1)
        self.play(FadeIn(board), FadeIn(candidates, shift=RIGHT * 0.10), run_time=0.8)
        self.cue(2)
        mix = left_label("Uniform → capped 1 → capped 2 → capped 8", -5.9, 0.67, 25, CYAN,
                         width=7.30)
        self.play(FadeIn(mix), run_time=0.7)
        self.cue(3)
        prune = left_label("Remove the candidate with the smallest SSE increase", -5.9, -0.69, 23, MUTED,
                           width=7.42)
        self.play(FadeIn(steps[1]), FadeIn(prune), FadeOut(candidates[5:]), run_time=0.9)
        self.cue(4)
        self.play(FadeIn(steps[2]), Transform(board[2], label("5 seeds → Lloyd", 27, GREEN, "BOLD")
                                             .move_to(loc(4.05, -1.42))), run_time=0.85)
        self.finish()


class Enriched(StoryScene):
    def construct(self):
        self.header("Enriched: look for small groups", "Team initialization  ·  Known rare count supplies the draw budget",
                    "k = 5  ·  schematic with two genuine rare groups")
        plot = PointPlot(demo().points, -2.07, -0.03, scale=0.67)
        rares = small_groups(plot)
        board, candidates = pool_board()
        self.add(plot.grid, plot.dots, rares, board, candidates)
        self.cue(1)
        prior = label("Known rare groups: 2", 25, LILAC, "BOLD").move_to(loc(-2.09, 1.81))
        self.play(FadeIn(prior), run_time=0.65)
        self.cue(2)
        supports = VGroup(*(Circle(radius=0.24, stroke_color=LILAC, stroke_width=2.3).move_to(group.get_center())
                            for group in rares))
        self.play(Create(supports), Indicate(rares[0], color=LILAC), Indicate(rares[1], color=LILAC), run_time=0.85)
        self.cue(3)
        self.play(candidates[-2].animate.set_color(LILAC), candidates[-1].animate.set_color(LILAC),
                  Transform(board[2], label("2 draws use local support", 23, LILAC, "BOLD")
                            .move_to(loc(4.05, -1.42))), run_time=0.8)
        self.cue(4)
        self.play(FadeOut(candidates[3:13]), Transform(board[2], label("SSE pruning → 5 seeds", 23, GREEN, "BOLD")
                                                     .move_to(loc(4.05, -1.42))), run_time=0.8)
        self.finish()


class NewResults(StoryScene):
    def construct(self):
        self.header("Enriched SSE helps selected cases", ROBUSTNESS, "Rare-group recovery after ordinary Lloyd")
        evidence = (
            ("rare_clusters", "one_clean_1pct", "One genuine 1% rare group · clean data", "Mean rare-group F1"),
            ("remote_outliers", "two_equal_diffuse_2pct", "Two equal rare groups + 2% diffuse noise",
             "Mean weaker-group F1"),
        )
        previous = None
        for sentence, (dataset, scenario, title, metric) in enumerate(evidence):
            self.cue(sentence)
            direct, enriched = [robustness(dataset, scenario, method, "rare_f1_min")[0]
                                for method in ("capped_greedy_pp_1", "enriched_sse")]
            chart, bars = horizontal_chart(title, metric,
                                           (("Capped-greedy · cap 1", direct, GOLD), ("Enriched SSE", enriched, GREEN)), 1)
            if previous is None:
                self.add(chart)
            else:
                self.play(FadeOut(previous), FadeIn(chart), run_time=0.65)
            self.play(*(GrowFromEdge(bar, LEFT) for bar, _ in bars),
                      *(FadeIn(score) for _, score in bars), run_time=0.90)
            previous = VGroup(chart, *(item for pair in bars for item in pair))
        self.cue(2)
        pipeline = VGroup(label("Two unequal rare groups  ·  clean data", 32, WHITE, "BOLD").move_to(loc(0, 1.35)))
        for x, metric, title, color in (
            (-3.68, "all_rare_in_pool", "Both groups in pool", CYAN),
            (3.68, "all_rare_seeded", "Both groups kept as seeds", CORAL),
        ):
            rate, count = robustness("rare_clusters", "two_unequal_clean", "enriched_sse", metric)
            pipeline.add(box(4.87, 2.30, x, -0.37),
                         label(title, 25, MUTED, width=4.45).move_to(loc(x, 0.30)),
                         label(f"{round(rate * count)} / {count}", 53, color, "BOLD").move_to(loc(x, -0.60)))
        pipeline.add(label("→", 52, MUTED).move_to(loc(0, -0.42)))
        self.play(FadeOut(previous), FadeIn(pipeline), run_time=0.9)
        self.finish()


class Rulebook(StoryScene):
    def construct(self):
        self.header("Which initializer should we use?", "Project rulebook  ·  Milestone results and multi-rare ablations",
                    "The choice depends on what you know about the data")
        self.add(box(12.50, 4.18, 0, -0.08))
        mixed, _ = robustness("remote_outliers", "zero_diffuse_5pct", "mixed_cap", "inlier_ari")
        cases = (
            ("Little side information", "Capped-greedy by default", GREEN),
            ("One small group or two similar-sized groups", "Enriched SSE · one draw per known rare group", LILAC),
            ("No expected rare groups + broad diffuse noise", f"Consider Mixed Cap · {mixed:.3f} ARI in the test", CYAN),
            ("Very unequal groups or similar compact noise", "Flag recovery as uncertain", GOLD),
        )
        for sentence, (condition, decision, color) in enumerate(cases):
            self.cue(sentence)
            y = 1.37 - 0.99 * sentence
            row = VGroup(
                Dot(loc(-5.84, y), color=color, radius=0.061),
                left_label(condition, -5.60, y, 22, MUTED, width=5.92),
                left_label(decision, 0.67, y, 22, color, "BOLD", width=5.23),
            )
            self.play(FadeIn(row, shift=UP * 0.07), run_time=0.65)
        self.cue(4)
        self.play(FadeIn(label("Evidence from the tested scenarios with up to two rare groups", 21, MUTED,
                               width=11.90).move_to(loc(0, -2.39))), run_time=0.65)
        self.finish()


class Credits(StoryScene):
    def construct(self):
        self.header("References and credits", "CSC14005  ·  Introductory Machine Learning")
        authors = label(PAPER + "  ·  SODA", 29, MUTED).move_to(loc(0, 1.65))
        title = label("k-means++: The Advantages of Careful Seeding", 36, WHITE, "BOLD",
                      11.70).move_to(loc(0, 0.95))
        paper = label("theory.stanford.edu/~sergei/papers/kMeansPP-soda.pdf", 23, CYAN,
                      width=11.70).move_to(loc(0, 0.40))
        reports = label("Reproduction and robustness reports  ·  project repository", 27, WHITE,
                        width=11.70).move_to(loc(0, -0.63))
        team = label(os.environ.get("KMEANS_VIDEO_TEAM") or "CSC14005 course project team",
                     24, MUTED, width=11.70).move_to(loc(0, -1.38))
        self.play(FadeIn(VGroup(authors, title, paper, reports, team)), run_time=0.8)
        self.finish()
