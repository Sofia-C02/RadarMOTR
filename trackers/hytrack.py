from argparse import Namespace
from collections import defaultdict
from pathlib import Path
import torch
import numpy as np
from scipy.optimize import linear_sum_assignment

from hytrack.features.window_extractor import (
    WindowFeatureExtractor,
    unnormalize_kf_inputs,
)
from hytrack.selectors.learned_selector import LearnedSelector
from hytrack.selectors.oracle import OracleSelector
from datasets.radartrack import STANDARDIZATION

from trackers.kf import KFTracker
from trackers.radarmotr import RadarMOTRTracker
from trackers.tracker_base import Tracker

class HyTrack(Tracker):
    def __init__(self, args: Namespace):
        super().__init__()

        self.kf_tracker = KFTracker(args)
        self.radarmotr_tracker = RadarMOTRTracker(args)

        # Default: none
        self.association_mode = args.association_mode
        self.weight = args.weight

        self.motr_to_kf = {}
        self.kf_to_motr = {}

        # ID handover
        self.link_scores = defaultdict(float)
        self.link_decay = args.link_decay
        self.link_margin = args.link_margin
        self.link_seed = args.link_seed

        self.selector_type = args.selector
        self.feature_extractor: WindowFeatureExtractor | None = None

        if args.selector == 'oracle':
            if not args.oracle_labels_path:
                raise ValueError('args.oracle_labels_path must be set when selector == "oracle".')
            self.selector = OracleSelector(
                labels_csv=Path(args.oracle_labels_path),
                window_size=args.selector_window_size,
            )
        elif args.selector == 'learned':
            if not args.learned_model_path:
                raise ValueError('args.learned_model_path must be set when selector == "learned".')
            self.feature_extractor = WindowFeatureExtractor(
                args=args,
                window_size=args.selector_window_size,
            )
            self.selector = LearnedSelector(
                model_path=Path(args.learned_model_path),
                window_size=args.selector_window_size,
                threshold=args.selector_threshold,
                use_oof=args.selector_use_oof,
            )

        else:
            raise ValueError(f'Unsupported selector "{args.selector}".')
            
        self.prev_use_radarmotr = None

        # Cache box [w, h] sizes (in pixels) per KF track ID
        self.kf_box_sizes = {}

        stats = STANDARDIZATION[args.dataset]
        self.img_mean = float(stats['mean'][0])
        self.img_std = float(stats['std'][0])

    def map_motr_ids_to_kf_ids(self, motr_ids: np.ndarray) -> np.ndarray | None:
        if self.association_mode == 'none' or not self.motr_to_kf:
            return None

        kf_ids = np.full(len(motr_ids), -1)
        for i, motr_id in enumerate(motr_ids):
            if motr_id >= 0:
                kf_ids[i] = self.motr_to_kf.get(int(motr_id), -1)

        return kf_ids

    def _verify_bidirectional_map(self) -> None:
        if len(self.motr_to_kf) != len(self.kf_to_motr) or not all(
            self.kf_to_motr.get(k) == m for m, k in self.motr_to_kf.items()
        ):
            raise RuntimeError('Bidirectional mapping out of sync between motr_to_kf and kf_to_motr.')

    def _remove_mapping_by_kf_id(
        self,
        kf_id: int,
        clear_scores: bool = True,
        clear_box_size: bool = True,
    ) -> None:
        motr_id = self.kf_to_motr.pop(kf_id)
        self.motr_to_kf.pop(motr_id)
        if clear_box_size:
            self.kf_box_sizes.pop(kf_id, None)
        if clear_scores:
            stale = [id_pair for id_pair in self.link_scores if id_pair[0] == motr_id or id_pair[1] == kf_id]
            for id_pair in stale:
                self.link_scores.pop(id_pair)

    def _should_link_ids(self, motr_id: int, kf_id: int, candidate_score: float) -> bool:
        old_kf = self.motr_to_kf.get(motr_id)
        old_motr = self.kf_to_motr.get(kf_id)

        # If neither ID has an existing link, accept immediately
        if old_kf is None and old_motr is None:
            return True

        # Require candidate_score to beat any existing link on either side by link_margin
        existing_score = max(
            self.link_scores.get((motr_id, old_kf), 0.0),
            self.link_scores.get((old_motr, kf_id), 0.0),
        )
        return candidate_score > existing_score + self.link_margin

    def update_id_mapping(self, motr_ids: np.ndarray, kf_ids: np.ndarray, boxes_xywh: np.ndarray) -> None:
        if len(motr_ids) != len(kf_ids):
            raise ValueError('RadarMOTR and KF ID arrays must have equal length.')

        if self.association_mode == 'hard':
            for i, (motr_id, kf_id) in enumerate(zip(motr_ids, kf_ids)):
                if motr_id < 0 or kf_id < 0:
                    continue

                motr_id = int(motr_id)
                kf_id = int(kf_id)

                existing_kf_id = self.motr_to_kf.get(motr_id)
                existing_motr_id = self.kf_to_motr.get(kf_id)
                if existing_kf_id is not None and existing_kf_id != kf_id:
                    raise RuntimeError(
                        f'RadarMOTR ID {motr_id} is already mapped to KF ID {existing_kf_id}, '
                        f'but hard association returned KF ID {kf_id}.'
                    )
                if existing_motr_id is not None and existing_motr_id != motr_id:
                    raise RuntimeError(
                        f'KF ID {kf_id} is already mapped to RadarMOTR ID {existing_motr_id}, '
                        f'but hard association returned RadarMOTR ID {motr_id}.'
                    )

                self.motr_to_kf[motr_id] = kf_id
                self.kf_to_motr[kf_id] = motr_id
                self.kf_box_sizes[kf_id] = boxes_xywh[i, 2:4].copy()

            self._verify_bidirectional_map()
            return

        # Decay scores and delete dead ID pairs
        for id_pair in list(self.link_scores.keys()):
            self.link_scores[id_pair] *= self.link_decay
            if self.link_scores[id_pair] < 1e-3:
                self.link_scores.pop(id_pair)

        # Add +1 to current frame ID pair scores and record [w, h] boxes by KF ID
        current_box_by_kf = {}
        for i, (motr_id, kf_id) in enumerate(zip(motr_ids, kf_ids)):
            if kf_id < 0:
                continue

            kf_id = int(kf_id)
            current_box_by_kf[kf_id] = boxes_xywh[i, 2:4].copy()

            if motr_id < 0:
                continue

            motr_id = int(motr_id)
            self.link_scores[(motr_id, kf_id)] += 1.0

        # Update cached box sizes for active KF tracks seen on this frame
        active_kf_ids = set(self.kf_tracker.get_active_tracks().keys())
        for kf_id, box_wh in current_box_by_kf.items():
            if kf_id in active_kf_ids:
                self.kf_box_sizes[kf_id] = box_wh

        if not self.link_scores:
            self._verify_bidirectional_map()
            return

        # Restrict Hungarian assignment to currently active tracks
        active_motr_ids = set(self.radarmotr_tracker.get_active_track_ids())

        all_motr_ids = sorted({motr_id for motr_id, _ in self.link_scores if motr_id in active_motr_ids})
        motr_idx = {motr_id: idx for idx, motr_id in enumerate(all_motr_ids)}
        all_kf_ids = sorted({kf_id for _, kf_id in self.link_scores if kf_id in active_kf_ids})
        kf_idx = {kf_id: idx for idx, kf_id in enumerate(all_kf_ids)}


        if not all_motr_ids or not all_kf_ids:
            self._verify_bidirectional_map()
            return

        score_matrix = np.zeros((len(all_motr_ids), len(all_kf_ids)), dtype=np.float64)
        for (motr_id, kf_id), score in self.link_scores.items():
            if motr_id in motr_idx and kf_id in kf_idx:
                score_matrix[motr_idx[motr_id], kf_idx[kf_id]] = score

        row_ind, col_ind = linear_sum_assignment(-score_matrix)

        # Evaluate all proposed pairs against current mappings before mutating
        accepted_pairs = []
        for row, col in zip(row_ind, col_ind):
            candidate_score = score_matrix[row, col]
            if candidate_score <= 0.0:
                continue

            motr_id = all_motr_ids[row]
            kf_id = all_kf_ids[col]

            # If candidate should be accepted
            if self.motr_to_kf.get(motr_id) != kf_id and self._should_link_ids(motr_id, kf_id, candidate_score):
                accepted_pairs.append((motr_id, kf_id))

        # Evict displaced mappings and insert accepted candidates as a batch
        for motr_id, kf_id in accepted_pairs:
            old_kf = self.motr_to_kf.get(motr_id)
            if old_kf is not None:
                self._remove_mapping_by_kf_id(old_kf, False, False)
            if kf_id in self.kf_to_motr:
                self._remove_mapping_by_kf_id(kf_id, False, False)


        for motr_id, kf_id in accepted_pairs:
            self.motr_to_kf[motr_id] = kf_id
            self.kf_to_motr[kf_id] = motr_id

        self._verify_bidirectional_map()


    def _rv_to_normalized_cxcywh(
        self,
        r_m: float,
        v_mps: float,
        wh_px: np.ndarray,
        img_h: int,
        img_w: int,
    ) -> list[float]:
        max_r = img_h * self.kf_tracker.range_resolution
        max_v = img_w * self.kf_tracker.velocity_resolution

        cx_px = (v_mps + max_v / 2.0) / self.kf_tracker.velocity_resolution
        cy_px = (max_r - r_m) / self.kf_tracker.range_resolution

        cx_norm = float(np.clip(cx_px / img_w, 0.0, 1.0))
        cy_norm = float(np.clip(cy_px / img_h, 0.0, 1.0))
        w_norm = float(np.clip(float(wh_px[0]) / img_w, 1e-6, 1.0))
        h_norm = float(np.clip(float(wh_px[1]) / img_h, 1e-6, 1.0))

        return [cx_norm, cy_norm, w_norm, h_norm]

    def _sync_kf_to_radarmotr(self, targets: dict[str, torch.Tensor]) -> None:
        img_h, img_w = targets['orig_size'].tolist()
        img_h, img_w = int(img_h), int(img_w)

        # Obtain KF active tracks (includes surviving, newborn, and tentative tracks)
        active_kf_tracks = self.kf_tracker.get_active_tracks()

        # Obtain KF dead tracks
        dead_kf_ids = []
        for kf_id in self.kf_to_motr:
            if kf_id not in active_kf_tracks:
                dead_kf_ids.append(kf_id)

        # Remove dead tracks from RadarMOTR_ID <-> KF_ID map
        for kf_id in dead_kf_ids:
            self._remove_mapping_by_kf_id(kf_id, True, True)

        # Get active RadarMOTR track IDs to separate surviving tracks from newborn tracks
        existing_motr_ids = self.radarmotr_tracker.get_active_track_ids()

        surviving_boxes = {}
        newborn_boxes = {}
        for kf_id, track in active_kf_tracks.items():
            # Skip Tentative KF tracks or KF track does not have a box size
            if kf_id not in self.kf_to_motr or kf_id not in self.kf_box_sizes:
                continue

            motr_id = self.kf_to_motr[kf_id]

            x_pred = track.kf.F @ track.kf.x
            wh_px = self.kf_box_sizes[kf_id]
            norm_box = self._rv_to_normalized_cxcywh(
                float(x_pred[0, 0]), float(x_pred[1, 0]), wh_px, img_h, img_w
            )

            # Get surviving tracks' updated bounding box
            if motr_id in existing_motr_ids:
                surviving_boxes[motr_id] = norm_box
            # Get newborn track's bounding box
            else:
                newborn_boxes[motr_id] = norm_box

        # Provide RadarMOTR with updated bounding boxes of surviving tracks,
        # and bounding boxes for newborn tracks
        self.radarmotr_tracker.sync_from_kf(surviving_boxes, newborn_boxes)

    def _unstandardize_image(self, image: torch.Tensor) -> torch.Tensor:
        return image * self.img_std + self.img_mean

    def track_frame(
        self,
        frame: int,
        data: tuple[torch.Tensor, dict[str, torch.Tensor]]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, targets = data

        kf_data = None
        if self.feature_extractor is not None:
            kf_data = unnormalize_kf_inputs(data, self.img_mean, self.img_std)
            boundary_features = self.feature_extractor.update(frame, kf_data)
            use_radarmotr = self.selector.should_use_radarmotr(frame, boundary_features)
        else:
            use_radarmotr = self.selector.should_use_radarmotr(frame)

        # KF -> RadarMOTR handoff
        if use_radarmotr and self.prev_use_radarmotr is False:
            self._sync_kf_to_radarmotr(targets)

        # RadarMOTR active
        if use_radarmotr:
            motr_boxes_xywh, motr_ids = self.radarmotr_tracker.track_frame(frame, data)

            motr_ids_np = motr_ids.detach().cpu().numpy()
            detection_ids = self.map_motr_ids_to_kf_ids(motr_ids_np)

            # Pass in the RadarMOTR active track bounding boxes to KF
            kf_image = self._unstandardize_image(data[0])
            _, _, proposal_kf_ids = self.kf_tracker.track_frame_with_proposal_ids(
                frame,
                (kf_image, targets),
                detection_ids,
                self.association_mode,
                self.weight,
                motr_boxes_xywh,
            )

            # Sync RadarMOTR_ID <-> KF_ID map and cache box [w, h] sizes
            self.update_id_mapping(
                motr_ids_np,
                proposal_kf_ids,
                motr_boxes_xywh.detach().cpu().numpy(),
            )

            bbox_xywh = motr_boxes_xywh
            identities = motr_ids
        # KF Active
        else:
            if kf_data is None:
                kf_data = unnormalize_kf_inputs(data, self.img_mean, self.img_std)

            bbox_xywh, kf_ids, proposal_kf_ids = self.kf_tracker.track_frame_with_proposal_ids(frame, kf_data)

            # Pre-allocate RadarMOTR IDs and seed link scores for newborn KF tracks during sleep
            newborn_mapped_ids = []
            for kf_id in kf_ids.tolist():
                kf_id = int(kf_id)
                if kf_id not in self.kf_to_motr:
                    new_motr_id = self.radarmotr_tracker.reserve_next_id()
                    self.kf_to_motr[kf_id] = new_motr_id
                    self.motr_to_kf[new_motr_id] = kf_id
                    self.link_scores[(new_motr_id, kf_id)] = self.link_seed
                newborn_mapped_ids.append(self.kf_to_motr[kf_id])

            identities = torch.tensor(newborn_mapped_ids, dtype=torch.long, device=kf_ids.device)

            # Cache [w, h] sizes for any tracks active during sleep (includes surviving and newborn tracks, excludes tentative)
            proposals_xywh = self.radarmotr_tracker.proposals_to_xywh(
                targets['proposals'],
                tuple(targets['orig_size'].tolist()),
                normalized=True,
            ).cpu().numpy()
            for proposal_idx, kf_id in enumerate(proposal_kf_ids):
                if kf_id != -1:
                    self.kf_box_sizes[int(kf_id)] = proposals_xywh[proposal_idx, 2:4].copy()

        self.prev_use_radarmotr = use_radarmotr
        return bbox_xywh, identities

    def reset(self, seq_id: str | None = None):
        self.kf_tracker.reset()
        self.radarmotr_tracker.reset()
        self.motr_to_kf.clear()
        self.kf_to_motr.clear()
        self.kf_box_sizes.clear()
        self.link_scores.clear()
        self.prev_use_radarmotr = None
        self.selector.reset(seq_id)
        if self.feature_extractor is not None:
            self.feature_extractor.reset(seq_id)

