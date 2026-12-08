from argparse import Namespace
from pathlib import Path
import torch
import numpy as np

from hytrack.selectors.oracle import OracleSelector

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

        self.motr_to_kf: dict[int, int] = {}
        self.kf_to_motr: dict[int, int] = {}

        if args.selector == 'oracle':
            if not args.oracle_labels_path:
                raise ValueError('args.oracle_labels_path must be set when selector == "oracle".')
            self.selector = OracleSelector(
                labels_csv=Path(args.oracle_labels_path),
                window_size=args.selector_window_size,
            )
        else:
            raise ValueError(f'Unsupported selector "{args.selector}".')
        
        self.prev_use_radarmotr: bool | None = None

        # Cache box [w, h] sizes (in pixels) per KF track ID
        self.kf_box_sizes: dict[int, np.ndarray] = {}

    def map_motr_ids_to_kf_ids(self, motr_ids: np.ndarray) -> np.ndarray | None:
        if self.association_mode == 'none' or not self.motr_to_kf:
            return None

        kf_ids = np.full(len(motr_ids), -1)
        for i, motr_id in enumerate(motr_ids):
            if motr_id >= 0:
                kf_ids[i] = self.motr_to_kf.get(int(motr_id), -1)

        return kf_ids

    def update_id_mapping(self, motr_ids: np.ndarray, kf_ids: np.ndarray, boxes_xywh: np.ndarray) -> None:
        if len(motr_ids) != len(kf_ids):
            raise ValueError('RadarMOTR and KF ID arrays must have equal length.')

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
                    f'but association returned KF ID {kf_id}.'
                )
            if existing_motr_id is not None and existing_motr_id != motr_id:
                raise RuntimeError(
                    f'KF ID {kf_id} is already mapped to RadarMOTR ID {existing_motr_id}, '
                    f'but association returned RadarMOTR ID {motr_id}.'
                )

            self.motr_to_kf[motr_id] = kf_id
            self.kf_to_motr[kf_id] = motr_id

            # Keep latest [w, h] box size for KF track
            self.kf_box_sizes[kf_id] = boxes_xywh[i, 2:4].copy()

    def _remove_mapping_by_kf_id(self, kf_id: int) -> None:
        motr_id = self.kf_to_motr.pop(kf_id)
        self.motr_to_kf.pop(motr_id)
        self.kf_box_sizes.pop(kf_id)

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
            self._remove_mapping_by_kf_id(kf_id)

        # Get RadarMOTR old tracks (includes surviving and dead tracks)
        existing_motr_ids = self.radarmotr_tracker.get_active_track_ids()

        surviving_boxes = {}
        newborn_boxes = {}
        for kf_id, track in active_kf_tracks.items():
            # Skip Tentative KF tracks
            if kf_id not in self.kf_to_motr:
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

    def _unnormalize_cxcywh(
        self, 
        data: tuple[torch.Tensor, dict[str, torch.Tensor]]
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        image, targets = data
        kf_targets = targets.copy()
        kf_targets['proposals'] = targets['proposals'].clone()

        img_h, img_w = kf_targets['orig_size'].tolist()
        scale = kf_targets['proposals'].new_tensor([
            img_w, img_h, img_w, img_h
        ])
        kf_targets['proposals'][:, :4] *= scale
        return (image, kf_targets)

    def track_frame(
        self,
        frame: int,
        data: tuple[torch.Tensor, dict[str, torch.Tensor]]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, targets = data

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
            _, _, proposal_kf_ids = self.kf_tracker.track_frame_with_proposal_ids(
                frame,
                data,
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
            kf_data = self._unnormalize_cxcywh(data)

            bbox_xywh, kf_ids, proposal_kf_ids = self.kf_tracker.track_frame_with_proposal_ids(frame, kf_data)

            # Pre-allocate newborn KF tracks born during RadarMOTR sleep
            newborn_mapped_ids = []
            for kf_id in kf_ids.tolist():
                kf_id = int(kf_id)
                if kf_id not in self.kf_to_motr:
                    new_motr_id = self.radarmotr_tracker.reserve_next_id()
                    self.kf_to_motr[kf_id] = new_motr_id
                    self.motr_to_kf[new_motr_id] = kf_id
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
        self.prev_use_radarmotr = None
        self.selector.reset(seq_id)
