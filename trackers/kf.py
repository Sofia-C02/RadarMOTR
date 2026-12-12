from argparse import Namespace

import torch
import numpy as np

from scipy.ndimage import label
from skimage.measure import regionprops

from trackers.tracker_base import Tracker
from trackers.radarmotr import RadarMOTRTracker
from trackers.util.kf import KalmanBoxTracker, RDSort


def _clip(x, x_min, x_max):
    return max(x_min, min(x, x_max))

class KFTracker(Tracker):
    def __init__(self, args: Namespace):
        super().__init__()

        self.max_age: int = args.max_age
        self.min_hits: int = args.min_hits
        self.dist_threshold: float = args.dist_threshold
        self.range_resolution: float = args.range_resolution
        self.velocity_resolution: float = args.velocity_resolution
        self.fps: int = args.fps

        self.model = RDSort(self.max_age, self.min_hits, self.dist_threshold, self.fps)

        self.conf_threshold = args.score_threshold
        # Statistics for feature extraction
        self.last_frame_stats = {}

    def get_active_tracks(self) -> dict[int, KalmanBoxTracker]:
        return self.model.get_active_tracks()

    def get_last_frame_stats(self) -> dict[str, float]:
            return self.last_frame_stats

    def _compute_low_confidence_association_rate(
        self,
        targets: dict[str, torch.Tensor],
        indices: np.ndarray,
        radarmotr_boxes: torch.Tensor | None,
    ) -> float:
        
        if radarmotr_boxes is not None or targets['proposals'].shape[1] != 5 or len(indices) == 0:
            return 0.0

        # confidence scores of proposals that matched active tracks
        matched_confidence = targets['proposals'][indices, 4].detach().cpu().numpy()
        return float(np.mean(matched_confidence < self.conf_threshold))

    def _compute_pairwise_proposal_iou(self, boxes_xywh: np.ndarray) -> tuple[float, float]:
        n = len(boxes_xywh)
        # if 0 or 1 boxes, there is no overlap
        if n < 2:
            return 0.0, 0.0

        boxes_t = torch.from_numpy(boxes_xywh)

        iou_matrix = RadarMOTRTracker.calculate_iou(boxes_t, boxes_t)
        row_idx, col_idx = torch.triu_indices(n, n, offset=1)
        pair_ious = iou_matrix[row_idx, col_idx]

        return float(pair_ious.max().item()), float(pair_ious.mean().item())

    def _compute_detection_stats(
        self,
        targets: dict[str, torch.Tensor],
        radarmotr_boxes: torch.Tensor | None,
    ) -> tuple[float, float, float]:
        if radarmotr_boxes is not None or targets['proposals'].shape[1] != 5:
            return 0.0, 1.0, 1.0

        proposals = targets['proposals']
        proposal_count = len(proposals)
        if proposal_count == 0:
            return 0.0, 1.0, 1.0

        confidence = proposals[:, 4].detach().cpu().numpy()
        return float(proposal_count), float(np.min(confidence)), float(np.mean(confidence))

    def track_frame_with_proposal_ids(
        self, 
        frame: int, 
        data: tuple[torch.Tensor, dict[str, torch.Tensor]],
        detection_ids: np.ndarray | None = None,
        association_mode: str = 'none',
        weight: float = 0.5,
        radarmotr_boxes: torch.Tensor | None = None
    ):
        image, targets = data
        
        img_h, img_w = targets['orig_size'].unbind()
        img_h, img_w = img_h.item(), img_w.item()
        max_v = img_w * self.velocity_resolution
        max_r = img_h * self.range_resolution

        if radarmotr_boxes is None:
            detections = targets['proposals'][:, :4].clone().numpy()

            # xc,yc,w,h -> x,y,w,h
            detections[:, 0] -= (detections[:, 2] / 2)
            detections[:, 1] -= (detections[:, 3] / 2)
        else:
            # Already x, y, w, h
            detections = radarmotr_boxes.detach().cpu().numpy().copy()

        centroids = []
        for detection in detections:
            x_min, x_max, y_min, y_max = int(detection[0]), int(detection[0] + detection[2]), int(detection[1]), int(detection[1] + detection[3])
            x_min = _clip(x_min, 0, img_w - 1)
            x_max = _clip(x_max, 0, img_w - 1)
            y_min = _clip(y_min, 0, img_h - 1)
            y_max = _clip(y_max, 0, img_h - 1)

            partitioned_rd = image[0, y_min:y_max+1, x_min:x_max+1].numpy()

            if partitioned_rd.size == 0:
                c = np.array([(y_min + y_max) / 2, (x_min + x_max) / 2])
            else:
                threshold_probability = np.max(partitioned_rd) * 0.5
                bw = np.array(partitioned_rd)
                bw[bw < threshold_probability] = 0

                img_cc, _ = label(bw)
                cc = regionprops(img_cc)
                if len(cc) > 0:
                    i = np.argmax([c.area for c in cc])
                    c = np.array(cc[i].centroid)
                    c[0] += y_min
                    c[1] += x_min
                else:
                    c = np.array([(y_min + y_max) / 2, (x_min + x_max) / 2])
                
            centroids.append(c)

        # r,v

        centroids = np.asarray(centroids).reshape(-1, 2)

        centroids *= np.array([self.range_resolution, self.velocity_resolution])
        centroids[:, 0] = centroids[:, 0] * -1 + max_r
        centroids[:, 1] = centroids[:, 1] - max_v / 2

        order = np.arange(len(centroids)).reshape(-1, 1)
        dets = np.concatenate((centroids, order), axis=1)

        tracks = self.model.update(
            dets,
            detection_ids,
            association_mode,
            weight
        )

        indices = tracks[:, 3].astype(np.int32)
        tracks_boxes = detections[indices]
        ids = tracks[:, 2].astype(np.int32)

        low_confidence_rate = self._compute_low_confidence_association_rate(targets, indices, radarmotr_boxes)
        iou_max, iou_mean = self._compute_pairwise_proposal_iou(detections)
        proposal_count, proposal_confidence_min, proposal_confidence_mean = self._compute_detection_stats(targets, radarmotr_boxes)
        self.last_frame_stats = {
            **self.model.last_frame_stats,
            # Association Ambiguity
            'low_confidence_association_rate': low_confidence_rate,
            'proposal_iou_max': iou_max,
            'proposal_iou_mean': iou_mean,
            # Detection State
            'proposal_count': proposal_count,
            'proposal_confidence_min': proposal_confidence_min,
            'proposal_confidence_mean': proposal_confidence_mean,
        }

        identities = torch.tensor(ids, dtype=torch.int64)

        proposal_track_ids = np.full(len(detections), -1, dtype=np.int64)
        proposal_track_ids[indices] = ids

        return torch.from_numpy(tracks_boxes), identities, proposal_track_ids

    def track_frame(self, frame: int, data: tuple[torch.Tensor, dict[str, torch.Tensor]]):
        bbox_xywh, identities, _ = self.track_frame_with_proposal_ids(frame, data)

        return bbox_xywh, identities

    def reset(self, seq_id: str | None = None):
        self.model.reset()
        self.last_frame_stats = {}
