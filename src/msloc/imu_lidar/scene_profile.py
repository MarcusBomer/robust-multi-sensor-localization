"""Scene and navigation-quality descriptors for journal experiments."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from statistics import mean

from msloc.imu_lidar.oxts import OxtsPacket


@dataclass(frozen=True)
class SceneProfile:
    """Human-readable role of one KITTI driving record in the experiments."""

    record_id: str
    road_context: str
    degradation_role: str
    journal_description: str


@dataclass(frozen=True)
class OxtsQualitySummary:
    """Compact summary of KITTI OXTS navigation-quality fields."""

    frame_count: int
    mean_pos_accuracy_m: float
    mean_vel_accuracy_mps: float
    mean_numsats: float
    poor_pos_accuracy_pct: float
    low_satellite_pct: float
    navigation_quality_label: str


_SCENE_PROFILES = {
    "00": SceneProfile(
        record_id="00",
        road_context="Urban long-loop driving record",
        degradation_role="Long urban route for drift and cross-area generalization",
        journal_description=(
            "A long urban loop used to evaluate accumulated drift, repeated-place "
            "exposure, and whether learned fusion remains stable over a larger "
            "city route."
        ),
    ),
    "01": SceneProfile(
        record_id="01",
        road_context="Highway sparse-structure driving record",
        degradation_role="High-speed and sparse-geometry stress for LiDAR/navigation trust allocation",
        journal_description=(
            "A highway record with long forward motion and comparatively sparse "
            "near-field structure, used to test whether the fusion head avoids "
            "overfitting to dense urban geometry."
        ),
    ),
    "02": SceneProfile(
        record_id="02",
        road_context="Long urban/suburban driving record",
        degradation_role="Long-route generalization and accumulated drift stress",
        journal_description=(
            "A long mixed urban/suburban route used to expand the training and "
            "test distribution beyond the original four-record protocol, with "
            "particular emphasis on long-prefix consistency."
        ),
    ),
    "04": SceneProfile(
        record_id="04",
        road_context="Short low-speed urban driving record",
        degradation_role="Short-sequence sanity check with limited sample count",
        journal_description=(
            "A short urban sequence with fewer than 500 ground-truth frames, used "
            "as a compact sanity check rather than a full 500-frame route."
        ),
    ),
    "05": SceneProfile(
        record_id="05",
        road_context="Urban road with turns and intersections",
        degradation_role="Motion-pattern variation and local geometry change",
        journal_description=(
            "An urban route with frequent turning and intersection-like motion, "
            "used to test whether the fusion head adapts when LiDAR geometry and "
            "vehicle motion change together."
        ),
    ),
    "06": SceneProfile(
        record_id="06",
        road_context="Urban distribution-shift stress record",
        degradation_role="Scene OOD and learned-fusion failure diagnosis",
        journal_description=(
            "A short urban route that exposes the strongest learned-fusion failure "
            "in the current leave-one-record protocol, and is therefore used as "
            "the main OOD stress case."
        ),
    ),
    "07": SceneProfile(
        record_id="07",
        road_context="Urban short low-speed record",
        degradation_role="Low-speed local consistency and dense-structure check",
        journal_description=(
            "A shorter urban route used to evaluate local consistency under lower "
            "speed and compact scene structure."
        ),
    ),
}


def scene_profile_for_record(record_id: str) -> SceneProfile:
    """Return the journal-facing scene profile for a KITTI record id."""
    key = str(record_id).zfill(2)
    try:
        return _SCENE_PROFILES[key]
    except KeyError as exc:
        msg = f"No scene profile is defined for KITTI record {key}."
        raise ValueError(msg) from exc


def _finite_values(values: list[float]) -> list[float]:
    return [float(v) for v in values if isfinite(float(v))]


def _pct(count: int, total: int) -> float:
    return 100.0 * count / total if total > 0 else 0.0


def summarize_oxts_quality(
    packets: list[OxtsPacket],
    *,
    pos_accuracy_warning_m: float = 1.0,
    min_satellites_warning: int = 5,
) -> OxtsQualitySummary:
    """Summarize OXTS quality fields without treating them as ground-truth faults."""
    if not packets:
        raise ValueError("at least one OXTS packet is required")

    pos_values = _finite_values([p.pos_accuracy for p in packets])
    vel_values = _finite_values([p.vel_accuracy for p in packets])
    sat_values = [float(p.numsats) for p in packets if p.numsats >= 0]
    total = len(packets)

    poor_pos = sum(p.pos_accuracy > pos_accuracy_warning_m for p in packets if isfinite(p.pos_accuracy))
    low_sat = sum(0 <= p.numsats < min_satellites_warning for p in packets)
    poor_pos_pct = _pct(poor_pos, len(pos_values))
    low_sat_pct = _pct(low_sat, len(sat_values))
    label = "degraded" if poor_pos_pct >= 25.0 or low_sat_pct >= 25.0 else "nominal"

    return OxtsQualitySummary(
        frame_count=total,
        mean_pos_accuracy_m=mean(pos_values) if pos_values else float("nan"),
        mean_vel_accuracy_mps=mean(vel_values) if vel_values else float("nan"),
        mean_numsats=mean(sat_values) if sat_values else float("nan"),
        poor_pos_accuracy_pct=poor_pos_pct,
        low_satellite_pct=low_sat_pct,
        navigation_quality_label=label,
    )
