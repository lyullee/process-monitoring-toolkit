"""Point and event metrics without retrospective alarm expansion."""

from __future__ import annotations
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


def chronological_split(
    batch, train_fraction=0.5, calibration_fraction=0.2, gap_rows=0
):
    if (
        not 0 < train_fraction < 1
        or not 0 < calibration_fraction < 1
        or train_fraction + calibration_fraction >= 1
        or gap_rows < 0
    ):
        raise ValueError("invalid partition fractions or gap")
    n = len(batch.time_s)
    a = int(n * train_fraction)
    b = int(n * (train_fraction + calibration_fraction))
    if a < 2 or b - a - gap_rows < 2 or n - b - gap_rows < 2:
        raise ValueError("partitions too small")
    return (
        batch.subset(slice(0, a)),
        batch.subset(slice(a + gap_rows, b)),
        batch.subset(slice(b + gap_rows, n)),
    )


def episode_split(batch, train_ids, calibration_ids, test_ids):
    groups = [set(train_ids), set(calibration_ids), set(test_ids)]
    if any(groups[i] & groups[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError("episode partitions overlap")
    return tuple(
        batch.subset(np.flatnonzero(np.isin(batch.episodes, list(group))))
        for group in groups
    )


def _intervals(mask, episodes, time_s, max_gap_s):
    result = []
    start = None
    for i, on in enumerate(mask):
        boundary = i > 0 and (
            episodes[i] != episodes[i - 1]
            or (max_gap_s is not None and time_s[i] - time_s[i - 1] > max_gap_s)
        )
        if boundary and start is not None:
            result.append((start, i))
            start = None
        if on and start is None:
            start = i
        if not on and start is not None:
            result.append((start, i))
            start = None
    if start is not None:
        result.append((start, len(mask)))
    return result


def evaluate(
    result,
    labels,
    *,
    episodes=None,
    max_gap_s=None,
    label_kind="pointwise",
    time_is_physical=True,
):
    """Labels must be explicit 0/1; -1 means unknown, never a negative example."""
    y = np.asarray(labels)
    n = len(result.scores)
    if y.shape != (n,) or not np.isin(y, [-1, 0, 1]).all():
        raise ValueError("aligned labels must be -1, 0 or 1")
    valid = result.valid & (y >= 0)
    truth = y[valid]
    alarm = result.alarms[valid]
    score = result.scores[valid]
    report = {
        "rows": n,
        "evaluated_rows": int(valid.sum()),
        "abstention_fraction": float(1 - result.valid.mean()),
        "unknown_label_rows": int((y < 0).sum()),
        "label_kind": label_kind,
        "point_adjustment": False,
    }
    if not valid.any():
        return report
    report.update(
        precision=float(precision_score(truth, alarm, zero_division=0)),
        recall=float(recall_score(truth, alarm, zero_division=0)),
        f1=float(f1_score(truth, alarm, zero_division=0)),
        confusion_matrix=confusion_matrix(truth, alarm, labels=[0, 1]).tolist(),
        normal_rows=int((truth == 0).sum()),
        fault_rows=int((truth == 1).sum()),
    )
    report["roc_auc"] = (
        float(roc_auc_score(truth, score)) if len(np.unique(truth)) == 2 else None
    )
    report["average_precision"] = (
        float(average_precision_score(truth, score)) if (truth == 1).any() else None
    )
    ep = np.zeros(n, int) if episodes is None else np.asarray(episodes)
    if ep.shape != (n,):
        raise ValueError("episode shape mismatch")
    events = _intervals(y == 1, ep, result.time_s, max_gap_s)
    delays = []
    detected = 0
    for start, end in events:
        hit = np.flatnonzero(result.alarms[start:end] & result.valid[start:end])
        if len(hit):
            detected += 1
            delays.append(float(result.time_s[start + hit[0]] - result.time_s[start]))
    report.update(
        events=len(events),
        detected_events=detected,
        event_recall=detected / len(events) if events else None,
        detection_delay_s_median=float(np.median(delays))
        if delays and time_is_physical
        else None,
    )
    # Exposure excludes gaps, fault intervals, unknown labels and invalid rows.
    dt = np.diff(result.time_s)
    exposure = (
        (y[:-1] == 0) & (y[1:] == 0) & valid[:-1] & valid[1:] & (ep[:-1] == ep[1:])
    )
    if max_gap_s is not None:
        exposure &= dt <= max_gap_s
    normal_hours = float(dt[exposure].sum() / 3600) if time_is_physical else 0.0
    starts = _intervals(result.alarms & valid & (y == 0), ep, result.time_s, max_gap_s)
    report.update(
        normal_exposure_hours=normal_hours,
        false_alarm_events=len(starts),
        false_alarm_events_per_hour=len(starts) / normal_hours
        if normal_hours > 0
        else None,
    )
    if label_kind != "pointwise":
        report["interpretation"] = (
            "Event boundaries inherit the declared cycle/report labels; they are not independently observed physical fault onsets."
        )
    return report
