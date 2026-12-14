"""Read plot geometry directly from a PDF display list, without rasterizing.

Pages are one-based. Drawing IDs are zero-based indices in get_drawings()
(or text sequence numbers for glyphs). Coordinates are points, with Y negated.
The returned dictionaries can be written directly to a v1 JSONL manifest.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Literal, TypedDict

import numpy as np
import pymupdf


class SeriesRecord(TypedDict):
    series_id: str
    file: str
    values: list[float]
    decimals: int
    source_pdf_page: int
    drawing_id: int
    geometry_kind: Literal["polyline", "scatter", "glyph"]
    quantization_step_pt: float
    metadata: dict[str, Any]


def _step(y: np.ndarray) -> float:
    """Estimate the least coordinate increment, ignoring float32 transform noise."""
    delta = np.abs(np.diff(y))
    positive = delta[delta > 2 * np.spacing(np.float32(np.max(np.abs(y))))]
    if positive.size < 8:
        return 0.0
    q = positive.min()
    # A lone small gap in continuous data isn't evidence of a lattice.
    short = positive[positive < 20 * q][:512]
    if len(short) < 8:
        return 0.0
    candidates = np.linspace(.95, 1.05, 201) * q
    ratios = short[:, None] / candidates
    errors = np.mean(np.abs(ratios - np.rint(ratios)), axis=0)
    best = errors.argmin()
    return float(candidates[best]) if errors[best] < .06 else 0.0


def _quantizer(y: np.ndarray) -> dict:
    """Propose a lattice only when a single step and phase fit every anchor.

    The parser and exporter are uncalibrated. These are discovery hypotheses,
    never evidence of a rounding rule or a verified measurement precision.
    """
    q = _step(y)
    model = dict(rule="unknown", verified=False, parser_error_pt=.001, transform_error_pt=.0015)
    if q:
        levels = np.rint((y - y[0]) / q)
        if np.ptp(levels):
            centered = levels - levels.mean()
            pitch = float(centered @ (y - y.mean()) / (centered @ centered))
            phase = float((y - pitch * levels).mean() % pitch)
            error = y - phase - pitch * np.rint((y - phase) / pitch)
            if np.max(abs(error)) <= min(.0025, pitch / 8):
                model.update(rule="nearest", phase_pt=phase, step_pt=pitch)
    return model


def _grid(x: np.ndarray) -> np.ndarray | None:
    """Snap monotone anchors to a grid only if the entire path agrees."""
    dx = np.abs(np.diff(x))
    median = np.median(dx)
    if median <= 0 or dx.max() > 15 * median + 1e-4:
        return None
    pitch = dx[dx < 1.5 * median].mean()
    steps = np.rint(dx / pitch).astype(int)
    if steps.min() < 1:
        return None
    indices = np.r_[0, steps.cumsum()]
    positions = (x - x[0]) * indices[-1] / (x[-1] - x[0])
    if np.max(np.abs(positions - indices)) > 0.45:
        return None
    return indices


def _traces(items: list[tuple]) -> Iterator[np.ndarray]:
    """Keep endpoints of mixed paths without treating controls as samples."""
    points = []
    for item in items:
        line = item[0] in ("l", "c")
        if points and (not line or item[1] != points[-1]):
            if len(points) >= 41:
                yield np.asarray(points, dtype=float)
            points = []
        if line:
            if not points:
                points.append(item[1])
            points.append(item[-1])
    if len(points) >= 41:
        yield np.asarray(points, dtype=float)


def _has_peak(y: np.ndarray) -> bool:
    if len(y) < 80:
        return False
    width = min(16, len(y) // 10)
    smooth = np.convolve(y, np.ones(width) / width, mode="valid")
    noise = np.median(np.abs(np.diff(y))) / 0.954
    return np.ptp(smooth) > 2.5 * noise


def _polylines(file: str, page: int, drawing: int, path: dict) -> Iterator[SeriesRecord]:
    if path["type"] == "f" or path.get("closePath") or len(path["items"]) < 40:
        return
    mixed = any(item[0] == "c" for item in path["items"])
    if mixed and sum(item[0] == "l" for item in path["items"]) < 40:
        return
    for part, pts in enumerate(_traces(path["items"])):
        x, y = pts[:, 0], -pts[:, 1]
        dx = np.diff(x)
        if not (np.all(dx > 0) or np.all(dx < 0)) or np.unique(y).size < 8:
            continue
        quantizer = _quantizer(y)
        q = quantizer.get("step_pt", 0.)
        grid = _grid(x)
        missing = np.array([], dtype=int)
        if grid is not None and grid[-1] + 1 > len(x):
            full = np.arange(grid[-1] + 1)
            missing = np.setdiff1d(full, grid)
            # Preserve the legacy dense serialization. Both search stages mask fills.
            x, y = np.interp(full, grid, x), np.interp(full, grid, y)
        windows = [(0, len(y))]
        if _has_peak(y):
            w = min(192, len(y) // 4)
            windows.extend([(0, w), (len(y) - w, len(y))])
        for direction, stride in (("forward", 1), ("reverse", -1)):
            gaps = missing if stride == 1 else len(y) - 1 - missing[::-1]
            for start, end in windows:
                sid = f"{file}:p{page}:d{drawing}.{part}:{direction}:{start}-{end}"
                yield SeriesRecord(
                    series_id=sid, file=file, values=y[::stride][start:end].tolist(),
                    decimals=6, source_pdf_page=page, drawing_id=drawing,
                    geometry_kind="polyline", quantization_step_pt=q,
                    metadata=dict(
                        order=direction, quantization=quantizer, discovery_only=mixed,
                        mixed_spline=mixed, x_values=x[::stride][start:end].tolist(),
                        uniform_grid=grid is not None, grid_size=len(y),
                        missing_indices=(gaps[(gaps >= start) & (gaps < end)] - start).tolist(),
                        window_start=start, baseline=end - start < len(y),
                    ),
                )


@dataclass(frozen=True)
class _Mark:
    x: float
    y: float
    drawing: int
    seqno: int
    kind: str
    stroke: tuple | None
    fill: tuple | None
    signature: str


def _small(rect: pymupdf.Rect) -> bool:
    return 0.5 <= rect.width <= 15 and 0.5 <= rect.height <= 15


def _shape(d: dict) -> str | None:
    items, box = d["items"], d["rect"]
    if not items or not _small(box):
        return None
    ops = [it[0] for it in items]
    if ops in (["re"], ["qu"]):
        name = "square" if ops == ["re"] else "quad"
    elif all(op in ("l", "c") for op in ops):
        if any(a[-1] != b[1] for a, b in zip(items, items[1:])):
            return None
        closed = items[0][1] == items[-1][-1]
        if not (closed or d.get("closePath") or "f" in d["type"]):
            return None
        vertices = [it[1] for it in items]
        if not closed:
            vertices.append(items[-1][-1])
        if 2 <= ops.count("c") <= 8:
            name = f"circle{ops.count('c')}"
        elif len(vertices) == 3:
            name = "triangle"
        elif len(vertices) == 4:
            dx = abs(vertices[0].x - vertices[1].x)
            dy = abs(vertices[0].y - vertices[1].y)
            name = "diamond" if dx > box.width * .2 and dy > box.height * .2 else "square"
        else:
            return None
    else:
        return None
    return f"{name}:{box.width:.1f}x{box.height:.1f}"


def _glyphs(page: pymupdf.Page) -> Iterator[_Mark]:
    symbols = "●○◦◉•▪▫■□▲△▼▽◆◇♦★✦✚✖×+"
    for span in page.get_texttrace():
        if span["type"] not in (0, 1) or not span["opacity"]:
            continue
        font = span["font"]
        symbolic = any(s in font.lower() for s in ("dingbat", "symbol", "wingding"))
        for code, gid, _, bbox in span["chars"]:
            rect = pymupdf.Rect(bbox)
            if not _small(rect) or not (symbolic or (code >= 0 and chr(code) in symbols)):
                continue
            color = span["color"]
            color = (color,) if isinstance(color, (int, float)) else tuple(color)
            seq = span["seqno"]
            yield _Mark((rect.x0 + rect.x1) / 2, -(rect.y0 + rect.y1) / 2, seq, seq,
                        "glyph", color if span["type"] else None, None if span["type"] else color,
                        f"{font}:{gid}:{span['size']:.1f}")


def _panels(marks: list[_Mark]) -> Iterator[list[_Mark]]:
    """Split unframed plots at wide empty gutters with enough dots on both sides."""
    if len(marks) < 15:
        return
    for axis in ("y", "x"):
        ordered = sorted(marks, key=lambda m: getattr(m, axis))
        coords = np.array([getattr(m, axis) for m in ordered])
        gaps = np.diff(coords)
        if len(marks) >= 30:
            k = 15 + int(gaps[14:-14].argmax())
            if gaps[k - 1] > max(12, .16 * np.ptp(coords), 6 * np.median(gaps)):
                yield from _panels(ordered[:k])
                yield from _panels(ordered[k:])
                return
    yield sorted(marks, key=lambda m: m.seqno)


def _dense_grid(marks: list[_Mark]) -> bool:
    """Detect filled rectangular rasters before grouping cells by color."""
    if len(marks) < 100 or not marks[0].signature.startswith(("square:", "quad:")):
        return False
    cells = {(round(m.x, 2), round(m.y, 2)) for m in marks}
    nx, ny = len({x for x, _ in cells}), len({y for _, y in cells})
    return min(nx, ny) >= 5 and len(cells) >= .8 * nx * ny


def _scatter(file: str, page: pymupdf.Page, paths: list[dict]) -> Iterator[SeriesRecord]:
    frames = []
    marks = []
    for i, d in enumerate(paths):
        box = d["rect"]
        if len(d["items"]) == 1 and d["items"][0][0] == "re" and min(box.width, box.height) > 15:
            frames.append((box.get_area(), i, box))
        shape = _shape(d)
        if shape:
            marks.append(_Mark((box.x0 + box.x1) / 2, -(box.y0 + box.y1) / 2, i,
                               d["seqno"], "scatter", d.get("color"), d.get("fill"), shape))
    marks.extend(_glyphs(page))
    frames.sort()
    templates = defaultdict(list)
    for m in marks:
        frame = next((i for _, i, box in frames if (m.x, -m.y) in box), None)
        templates[frame, m.signature].append(m)
    groups = defaultdict(list)
    for (frame, shape), template in templates.items():
        if _dense_grid(template):
            continue
        seen = set()
        for m in template:
            # A second paint of the same marker is not independent evidence.
            key = (m.x, m.y, m.stroke, m.fill)
            if key in seen:
                continue
            seen.add(key)
            groups[frame, m.stroke, m.fill, shape].append(m)
    for (frame, stroke, fill, shape), group in groups.items():
        if len(group) < 15:
            continue
        # A page background is not a panel boundary.
        unframed = frame is None or paths[frame]["rect"].get_area() >= .95 * page.rect.get_area()
        panels = _panels(group) if unframed else [sorted(group, key=lambda m: m.seqno)]
        for panel in panels:
            first = panel[0]
            xy = np.array([(m.x, m.y) for m in panel])
            ids = np.array([m.drawing for m in panel])
            p = page.number + 1
            cluster = f"group-{first.drawing}" if unframed else f"frame-{frame}"
            for axis, name in enumerate(("x", "y")):
                quantizer = _quantizer(xy[:, axis])
                for order, idx in (("draw", np.arange(len(panel))),
                                   ("sorted", np.argsort(xy[:, axis], kind="stable"))):
                    sid = f"{file}:p{p}:{first.kind}:{cluster}:{first.drawing}:{shape}:{name}:{order}"
                    yield SeriesRecord(
                        series_id=sid, file=file, values=xy[idx, axis].tolist(), decimals=6,
                        geometry_kind=first.kind, source_pdf_page=p, drawing_id=first.drawing,
                        quantization_step_pt=quantizer.get("step_pt", 0.),
                        metadata=dict(panel_cluster=cluster, shape_signature=shape,
                                      stroke_color=stroke, fill_color=fill,
                                      axis=name, order=order, quantization=quantizer,
                                      discovery_only=order == "sorted", drawing_ids=ids[idx].tolist(),
                                      paired_values=xy[idx, 1 - axis].tolist()),
                    )


def extract_pdf(path: str | Path) -> list[SeriesRecord]:
    """Extract all eligible series in document order, without paper-specific hints."""
    file = str(path)
    records = []
    with pymupdf.open(file) as doc:
        for page in doc:
            drawings = page.get_drawings()
            for i, d in enumerate(drawings):
                records.extend(_polylines(file, page.number + 1, i, d))
            records.extend(_scatter(file, page, drawings))
    return records
