"""Generate journal figures from the current KISS-DAOGF result files."""

from __future__ import annotations

import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"
ASSET_DIR = ROOT / "journal" / "assets"


def _mean_ate(rows: dict[str, dict], method: str) -> float:
    values = [float(record[method]["ate_sim3"]) for record in rows.values()]
    return sum(values) / max(len(values), 1)


def _font(size: int, *, bold: bool = False) -> ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Helvetica Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Helvetica.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _symlog(value: float, linthresh: float = 1.0) -> float:
    if abs(value) <= linthresh:
        return value / linthresh
    return math.copysign(1.0 + math.log10(abs(value) / linthresh), value)


def _draw_panel(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    title: str,
    labels: list[str],
    series: list[tuple[str, str, list[float]]],
    *,
    y_log: bool = False,
) -> None:
    left, top, right, bottom = box
    title_font = _font(18, bold=True)
    tick_font = _font(12)
    label_font = _font(13)
    axis_font = _font(12)
    draw.text((left, top - 28), title, fill=(30, 30, 30), font=title_font)

    plot_left = left + 58
    plot_right = right - 20
    plot_top = top + 8
    plot_bottom = bottom - 58
    values = [v for _name, _color, vals in series for v in vals]
    if y_log:
        transformed = [_symlog(max(v, 1e-6)) for v in values]
        y_min = min(0.0, min(transformed))
        y_max = max(transformed) * 1.08
        ticks = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0]
        tick_pairs = [(tick, _symlog(tick)) for tick in ticks if y_min <= _symlog(tick) <= y_max]
        y_label = "Mean ATE [m], log"
    else:
        y_min = min(values) * 0.92
        y_max = max(values) * 1.08
        if abs(y_max - y_min) < 1e-6:
            y_max = y_min + 1.0
        tick_count = 4
        ticks = [y_min + i * (y_max - y_min) / tick_count for i in range(tick_count + 1)]
        tick_pairs = [(tick, tick) for tick in ticks]
        y_label = "Mean ATE [m]"

    def y_to_px(raw: float) -> float:
        value = _symlog(max(raw, 1e-6)) if y_log else raw
        return plot_bottom - (value - y_min) / (y_max - y_min) * (plot_bottom - plot_top)

    def x_to_px(idx: int) -> float:
        if len(labels) == 1:
            return (plot_left + plot_right) / 2
        return plot_left + idx * (plot_right - plot_left) / (len(labels) - 1)

    for tick, transformed in tick_pairs:
        y = plot_bottom - (transformed - y_min) / (y_max - y_min) * (plot_bottom - plot_top)
        draw.line((plot_left, y, plot_right, y), fill=(225, 225, 225), width=1)
        draw.text((left + 4, y - 7), f"{tick:.2g}", fill=(75, 75, 75), font=tick_font)

    draw.rectangle((plot_left, plot_top, plot_right, plot_bottom), outline=(45, 45, 45), width=1)
    for idx, label in enumerate(labels):
        x = x_to_px(idx)
        draw.line((x, plot_bottom, x, plot_bottom + 4), fill=(45, 45, 45), width=1)
        draw.text((x - 34, plot_bottom + 10), label, fill=(45, 45, 45), font=tick_font)

    for name, color, vals in series:
        rgb = tuple(int(color[i : i + 2], 16) for i in (1, 3, 5))
        points = [(x_to_px(i), y_to_px(value)) for i, value in enumerate(vals)]
        draw.line(points, fill=rgb, width=3)
        for x, y in points:
            draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=rgb, outline=(255, 255, 255), width=1)
        lx = plot_left + 8
        ly = plot_top + 8 + series.index((name, color, vals)) * 18
        draw.line((lx, ly + 6, lx + 22, ly + 6), fill=rgb, width=3)
        draw.text((lx + 28, ly), name, fill=(45, 45, 45), font=axis_font)

    draw.text((plot_left, bottom - 20), y_label, fill=(45, 45, 45), font=label_font)


def plot_kiss_degradation() -> Path:
    """Plot the KISS-ICP + DA-OGF degradation table used in the manuscript."""

    results = json.loads((OUT_DIR / "kiss_daogf_results_short.json").read_text())
    groups = [
        (
            "Velocity Noise",
            [
                ("Clean", "Clean"),
                (r"$\sigma=0.01$ m/s", "sigma=0.01"),
                (r"$\sigma=0.05$ m/s", "sigma=0.05"),
                (r"$\sigma=0.10$ m/s", "sigma=0.10"),
            ],
        ),
        ("Gyro Bias", [(label, label) for label in ["Clean", "b=0.01 rad/s", "b=0.05 rad/s", "b=0.10 rad/s"]]),
        ("GPS/OXTS Dropout", [(label, label) for label in ["Clean", "30s/5s", "30s/10s", "30s/20s"]]),
    ]
    methods = [
        ("KISS-ICP", "#4C78A8"),
        ("Robust MLP", "#B279A2"),
        ("KISS-DAOGF", "#F58518"),
    ]
    method_keys = {
        "KISS-ICP": "KISS-ICP LiDAR",
        "Robust MLP": "KISS-DAOGF/Robust MLP",
        "KISS-DAOGF": "KISS-DAOGF",
    }

    img = Image.new("RGB", (1800, 760), "white")
    draw = ImageDraw.Draw(img)
    draw.text((520, 22), "KISS-ICP + DA-OGF under controlled navigation degradation", fill=(25, 25, 25), font=_font(24, bold=True))
    panel_width = 560
    for idx, (group, label_pairs) in enumerate(groups):
        keys = [key for key, _display in label_pairs]
        labels = [display for _key, display in label_pairs]
        panel_series = []
        rows = results["degradation"][group.replace("/OXTS", "")]
        for name, color in methods:
            vals = [_mean_ate(rows[key], method_keys[name]) for key in keys]
            panel_series.append((name, color, vals))
        left = 35 + idx * (panel_width + 30)
        _draw_panel(draw, (left, 105, left + panel_width, 705), group, labels, panel_series, y_log=(group == "Gyro Bias"))

    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    out = ASSET_DIR / "fig_kiss_daogf_degradation-1.png"
    img.save(out)
    return out


def main() -> None:
    print(plot_kiss_degradation())


if __name__ == "__main__":
    main()
