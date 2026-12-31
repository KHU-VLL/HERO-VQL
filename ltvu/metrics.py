import json
from pathlib import Path
from collections import defaultdict

import torch
import numpy as np
import pandas as pd

from ltvu.structures import ResponseTrack


# frame level
def compute_iou(xywh1, xywh2):
    x1, y1, w1, h1 = xywh1
    x2, y2, w2, h2 = xywh2
    x1, y1, x2, y2 = max(x1, x2), max(y1, y2), min(x1+w1, x2+w2), min(y1+h1, y2+h2)
    if x1 >= x2 or y1 >= y2:
        return 0
    intersection = (x2 - x1) * (y2 - y1)
    union = w1 * h1 + w2 * h2 - intersection
    return intersection / union


# clip level
def compute_tious(all_preds: dict[str, list[ResponseTrack]], all_pos: dict[str, ResponseTrack]):
    """
    Bboxes are in the format of xyhw, aspect to the input clip size.

    Parameters
    ----------
    all_preds : qset_uuid -> list of predicted response tracks
    gts : qset_uuid -> GT response track
    """
    all_qset_uuids = set(all_preds.keys())
    assert all_qset_uuids == set(all_pos.keys())
    all_qset_uuids = sorted(all_qset_uuids)

    tious = {}
    for qset_uuid in all_qset_uuids:
        pos_rt = all_pos[qset_uuid]
        pred_rt = max(all_preds[qset_uuid], key=lambda rt: rt.score)  # highest score
        pos_ext, pred_ext = pos_rt.temporal_extent, pred_rt.temporal_extent
        tinter = pos_ext.intersection(pred_ext)
        tunion = pos_ext.union(pred_ext)
        tiou = tinter / tunion
        tious[qset_uuid] = tiou
    return tious


# clip level
def compute_stious(all_preds: dict[str, list[ResponseTrack]], all_pos: dict[str, ResponseTrack]):
    all_qset_uuids = set(all_preds.keys())
    assert all_qset_uuids == set(all_pos.keys())
    all_qset_uuids = sorted(all_qset_uuids)

    stious = {}
    for qset_uuid in all_qset_uuids:
        pos_rt = all_pos[qset_uuid]
        pred_rt = max(all_preds[qset_uuid], key=lambda rt: rt.score)  # highest score
        stinter = pos_rt.intersection(pred_rt)
        stunion = pos_rt.union(pred_rt)
        stiou = stinter / stunion
        stious[qset_uuid] = stiou
    return stious


# frame level
def compute_sious_for_positives(all_preds: dict[str, list[ResponseTrack]], all_pos: dict[str, ResponseTrack]):
    all_qset_uuids = set(all_preds.keys())
    assert all_qset_uuids == set(all_pos.keys())
    all_qset_uuids = sorted(all_qset_uuids)

    all_sious: dict[str, list[float]] = defaultdict(list)  # qset_uuid -> list of sious for each GT frame
    all_areas: dict[str, list[float]] = defaultdict(list)  # qset_uuid -> list of areas for each GT frame
    for qset_uuid in all_qset_uuids:
        pos_rt = all_pos[qset_uuid]
        pred_rt = max(all_preds[qset_uuid], key=lambda rt: rt.score)  # highest score
        pos_ext, pred_ext = pos_rt.temporal_extent, pred_rt.temporal_extent
        for fno in pos_ext:
            pos_bbox = pos_rt[fno]
            pred_bbox = pred_rt.get(fno)
            sinter = pos_bbox.intersection(pred_bbox)
            sunion = pos_bbox.union(pred_bbox)
            if sunion == 0:
                print(qset_uuid, pos_bbox, pred_bbox)
            siou = sinter / sunion
            all_sious[qset_uuid].append(siou)
            all_areas[qset_uuid].append(pos_bbox.area)
    return all_sious, all_areas  # all sious for positives, all areas for positives


def compute_average_precision_dict(
    ious: np.ndarray,  # [N_samples]
    thresholds: np.ndarray | list[float] = np.array([.25, .5, .75, .95]),
    scores: np.ndarray | None = None,
):
    """Top-one detections per query, with confidence-ranked interpolated AP.

    The Ego4D detection metrics rank by decreasing confidence and use the
    VOC precision envelope. For equal confidence scores, evaluate only at
    the end of each tie group: there is no confidence threshold separating
    those predictions. This removes arbitrary query-ID dependence (the
    submission writer currently emits the same score for all tracks).
    With no scores supplied, the caller's order is an explicit ranking.
    """
    ious = np.asarray(ious)
    if ious.ndim != 1 or ious.size == 0:
        raise ValueError("AP requires a nonempty one-dimensional IoU array")
    num_samples = ious.size
    if not np.isfinite(ious).all():
        raise ValueError("AP requires finite IoUs")
    if scores is None:
        group_ends = np.arange(num_samples)
    else:
        scores = np.asarray(scores, dtype=float)
        if scores.shape != ious.shape or not np.isfinite(scores).all():
            raise ValueError("AP requires one finite score per detection")
        order = np.argsort(-scores, kind="stable")
        ious, scores = ious[order], scores[order]
        group_ends = np.flatnonzero(np.r_[scores[:-1] != scores[1:], True])

    thresholds = np.array(thresholds)
    tp = ious >= thresholds[..., None]
    cumulative_tp = tp.cumsum(axis=1)[:, group_ends]
    precisions = cumulative_tp / (group_ends + 1)
    recalls = cumulative_tp / num_samples
    rec_diffs = np.diff(recalls, prepend=0, axis=1)
    # VOC 2011 / Ego4D: the precision envelope is non-increasing.
    precision_envelope = np.maximum.accumulate(precisions[:, ::-1], axis=1)[:, ::-1]
    aps = (precision_envelope * rec_diffs).sum(axis=1)
    f1s = 2 * precisions * recalls / (precisions + recalls + 1e-8)  # [N_ths, N_groups]
    return {
        'mAP': aps.mean(),
        'APs': [{'threshold': th, 'AP': ap} for th, ap in zip(thresholds, aps)],
        'precisions': precisions,
        'recalls': recalls,
        'F1_scores': f1s,
    }


def get_metrics_vq2d(p_ann_flat, p_pred):
    """
    Usage:

        import json
        from pathlib import Path
        from ltvu.metrics import get_metrics_vq2d, print_metrics_vq2d
        p_ann = Path("data/vq_v2_val_anno.json")
        p_pred = Path("notebooks/43634_results.json.gz")
        subset_metrics = get_metrics_vq2d(p_ann, p_pred)
        print_metrics_vq2d(subset_metrics)
    """
    p_ann_flat = Path(p_ann_flat)
    p_pred = Path(p_pred)
    all_anns_flat = json.load(p_ann_flat.open())
    all_preds_stratified = json.load(p_pred.open())

    quid2pred, quid2pos = defaultdict(list), {}
    for ann in all_anns_flat:
        qset_uuid = f'{ann["annotation_uid"]}_{ann["query_set"]}'
        ann['bboxes'] = ResponseTrack.from_json(ann)
        quid2pos[qset_uuid] = ann['bboxes']

    for pred_video in all_preds_stratified['results']['videos']:
        video_uid = pred_video['video_uid']
        for pred_clip in pred_video['clips']:
            clip_uid = pred_clip['clip_uid']
            for pred_qsets in pred_clip['predictions']:
                annotation_uid = pred_qsets['annotation_uid']
                for qset_id, qset in pred_qsets['query_sets'].items():
                    qset_uuid = f'{annotation_uid}_{qset_id}'
                    if qset_uuid in quid2pos:
                        quid2pred[qset_uuid].append(ResponseTrack.from_json(qset))

    quid2pos = {quid: pos for quid, pos in quid2pos.items()}
    quid2pred = {quid: pred for quid, pred in quid2pred.items()}

    tious: dict[str, float] = compute_tious(quid2pred, quid2pos)
    stious: dict[str, float] = compute_stious(quid2pred, quid2pos)
    all_sious, all_areas = compute_sious_for_positives(quid2pred, quid2pos)
    all_max_areas = {quid: max(areas) for quid, areas in all_areas.items()}

    # subsample GT samples based on their max bbox area of each RT
    subset_max_bbox_area_ranges_base = {
        'all':    (0, np.inf),
        'large':  (96 ** 2, np.inf),
        'medium': (32 ** 2, 96 ** 2),
        'small':  (0, 32 ** 2),
    }
    input_area_base = 224 ** 2
    input_area = 448 ** 2
    mul = input_area / input_area_base
    subset_max_bbox_area_ranges = {k: (mul*v[0], mul*v[1]) for k, v in subset_max_bbox_area_ranges_base.items()}

    # Keep identifiers only for alignment, not for confidence ranking.
    all_quids_in_order = sorted(quid2pos)
    tious_arr = np.array([tious[quid] for quid in all_quids_in_order])
    stious_arr = np.array([stious[quid] for quid in all_quids_in_order])
    scores_arr = np.array([
        max(quid2pred[quid], key=lambda rt: rt.score).score for quid in all_quids_in_order
    ], dtype=float)
    all_max_areas_arr = np.array([all_max_areas[quid] for quid in all_quids_in_order])

    subset_metrics = {}
    for subset_name, (lbd, ubd) in subset_max_bbox_area_ranges.items():
        max_area_mask = (lbd <= all_max_areas_arr) & (all_max_areas_arr < ubd)
        if not max_area_mask.any():
            # As in Ego4D, an empty size category has no defined metrics.
            continue
        subset_tious = tious_arr[max_area_mask]
        subset_stious = stious_arr[max_area_mask]
        subset_scores = scores_arr[max_area_mask]
        tap_dict = compute_average_precision_dict(subset_tious, scores=subset_scores)
        stap_dict = compute_average_precision_dict(subset_stious, scores=subset_scores)
        # Recovery is the proportion of GT frames recovered, not an AP.
        # Explicit flattening also works when every track has the same length.
        subset_sious = np.array([
            siou for quid, include in zip(all_quids_in_order, max_area_mask)
            if include for siou in all_sious[quid]
        ])

        tap = tap_dict['mAP']
        tap25 = tap_dict['APs'][0]["AP"]
        stap = stap_dict['mAP']
        stap25 = stap_dict['APs'][0]["AP"]
        rec = (subset_sious >= .5).mean()
        succ = (subset_stious >= .05).mean()
        r1_03 = (subset_tious >= .3).mean()
        r1_05 = (subset_tious >= .5).mean()

        subset_metrics[subset_name] = {
            'subset_info': {
                'lbd': lbd,
                'ubd': ubd,
                'max_area_mask': max_area_mask,
            },
            'metrics': {
                'tap': tap,
                'taps': tap25,
                'stap': stap,
                'staps': stap25,
                'rec': rec,
                'succ': succ,
                'r1_03': r1_03,
                'r1_05': r1_05,
            }
        }

    return subset_metrics


def print_metrics_vq2d(subset_metrics):
    for subset_name, subset_info in subset_metrics.items():
        lbd, ubd = subset_info['subset_info']['lbd'], subset_info['subset_info']['ubd']
        max_area_mask = subset_info['subset_info']['max_area_mask']
        metrics = subset_info['metrics']
        tap, tap25 = metrics['tap'], metrics['taps']
        stap, stap25 = metrics['stap'], metrics['staps']
        rec, succ = metrics['rec'], metrics['succ']
        r1_03, r1_05 = metrics['r1_03'], metrics['r1_05']

        print(f'{subset_name} ({lbd**.5:.0f}^2 - {ubd**.5:.0f}^2) ({max_area_mask.sum()} samples / {max_area_mask.mean():.1%})')
        print('VQ2D Evaluation')
        print(f'tAP             : {tap:6.3f}')
        print(f'tAP  @ IoU=0.25 : {tap25:6.3f}')
        print(f'stAP            : {stap:6.3f}')
        print(f'stAP @ IoU=0.25 : {stap25:6.3f}')
        print(f'Recovery %      : {100*rec:6.3f}')
        print(f'Success         : {100*succ:6.3f}')
        print('EgoNLQ Evaluation')
        print(f'R1 @ IoU=.3     : {100*r1_03:6.3f}')
        print(f'R1 @ IoU=.5     : {100*r1_05:6.3f}')
        print()


def format_metrics_vq2d(subset_metrics):
    import io, sys
    stdout = sys.stdout
    sys.stdout = io.StringIO()
    print_metrics_vq2d(subset_metrics)
    metrics_str = sys.stdout.getvalue()
    sys.stdout = stdout
    return metrics_str



if __name__ == '__main__':
    p_ann = Path("data/vq_v2_val_anno.json")
    p_pred = Path("notebooks/43634_results.json.gz")
    # p_pred = Path("outputs/batch/2024-10-19/133186/predictions0.6.json")
    subset_metrics = get_metrics_vq2d(p_ann, p_pred)
    print_metrics_vq2d(subset_metrics)