import torch
import torch.nn.functional as F
from typing import List, Dict, Tuple
import torch.nn as nn

from structures.track_instances import TrackInstances
from detector.util import box_ops
from utils.utils import is_distributed, distributed_world_size
from detector.util.misc import accuracy, get_world_size, is_dist_avail_and_initialized

from tracker.matcher import HungarianMatcher as RFDMatcher


def trackinstances_to_targets(track_list: List[TrackInstances], device=None) -> List[Dict[str, torch.Tensor]]:
    targets = []
    for tracks in track_list:
        dev = device or (tracks.boxes.device if len(tracks) else torch.device("cpu"))
        if len(tracks) == 0:
            targets.append({
                "labels": torch.zeros((0,), dtype=torch.long, device=dev),
                "boxes": torch.zeros((0, 4), dtype=torch.float, device=dev)
            })
            continue
        targets.append({"labels": tracks.labels.to(torch.long), "boxes": tracks.boxes.to(torch.float)})
    return targets


class SetCriterion(nn.Module):
    """ This class computes the loss for Conditional DETR.
    The process happens in two steps:
        1) we compute hungarian assignment between ground truth boxes and the outputs of the model
        2) we supervise each pair of matched ground-truth / prediction (supervise class and box)
    """
    def __init__(self,
                num_classes,
                matcher,
                weight_dict,
                focal_alpha,
                losses,
                group_detr=1,
                sum_group_losses=False,
                use_varifocal_loss=False,
                use_position_supervised_loss=False,
                ia_bce_loss=False,
                mask_point_sample_ratio: int = 16,):
        """ Create the criterion.
        Parameters:
            num_classes: number of object categories, omitting the special no-object category
            matcher: module able to compute a matching between targets and proposals
            weight_dict: dict containing as key the names of the losses and as values their relative weight.
            losses: list of all the losses to be applied. See get_loss for list of available losses.
            focal_alpha: alpha in Focal Loss
            group_detr: Number of groups to speed detr training. Default is 1.
        """
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.losses = losses
        self.focal_alpha = focal_alpha
        self.group_detr = group_detr
        self.sum_group_losses = sum_group_losses
        self.use_varifocal_loss = use_varifocal_loss
        self.use_position_supervised_loss = use_position_supervised_loss
        self.ia_bce_loss = ia_bce_loss
        self.mask_point_sample_ratio = mask_point_sample_ratio

    def loss_labels(self, outputs, targets, indices, num_boxes, log=True):
        """Classification loss (Binary focal loss)
        targets dicts must contain the key "labels" containing a tensor of dim [nb_target_boxes]
        """
        assert 'pred_logits' in outputs
        src_logits = outputs['pred_logits']

        idx = self._get_src_permutation_idx(indices)
        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])

        if self.ia_bce_loss:
            alpha = self.focal_alpha
            gamma = 2 
            src_boxes = outputs['pred_boxes'][idx]
            target_boxes = torch.cat([t['boxes'][i] for t, (_, i) in zip(targets, indices)], dim=0)

            iou_targets=torch.diag(box_ops.box_iou(
                box_ops.box_cxcywh_to_xyxy(src_boxes.detach()),
                box_ops.box_cxcywh_to_xyxy(target_boxes))[0])
            pos_ious = iou_targets.clone().detach()
            prob = src_logits.sigmoid()
            #init positive weights and negative weights
            pos_weights = torch.zeros_like(src_logits)
            neg_weights =  prob ** gamma

            pos_ind=[id for id in idx]
            pos_ind.append(target_classes_o)

            t = prob[pos_ind].pow(alpha) * pos_ious.pow(1 - alpha)
            t = torch.clamp(t, 0.01).detach()

            pos_weights[pos_ind] = t.to(pos_weights.dtype)
            neg_weights[pos_ind] = 1 - t.to(neg_weights.dtype)
            # a reformulation of the standard loss_ce = - pos_weights * prob.log() - neg_weights * (1 - prob).log()
            # with a focus on statistical stability by using fused logsigmoid
            loss_ce = neg_weights * src_logits - F.logsigmoid(src_logits) * (pos_weights + neg_weights)
            loss_ce = loss_ce.sum() / num_boxes

        elif self.use_position_supervised_loss:
            src_boxes = outputs['pred_boxes'][idx]
            target_boxes = torch.cat([t['boxes'][i] for t, (_, i) in zip(targets, indices)], dim=0)

            iou_targets=torch.diag(box_ops.box_iou(
                box_ops.box_cxcywh_to_xyxy(src_boxes.detach()),
                box_ops.box_cxcywh_to_xyxy(target_boxes))[0])
            pos_ious = iou_targets.clone().detach()
            # pos_ious_func = pos_ious ** 2
            pos_ious_func = pos_ious

            cls_iou_func_targets = torch.zeros((src_logits.shape[0], src_logits.shape[1],self.num_classes),
                                        dtype=src_logits.dtype, device=src_logits.device)

            pos_ind=[id for id in idx]
            pos_ind.append(target_classes_o)
            cls_iou_func_targets[pos_ind] = pos_ious_func
            norm_cls_iou_func_targets = cls_iou_func_targets \
                / (cls_iou_func_targets.view(cls_iou_func_targets.shape[0], -1, 1).amax(1, True) + 1e-8)
            loss_ce = position_supervised_loss(src_logits, norm_cls_iou_func_targets, num_boxes, alpha=self.focal_alpha, gamma=2) * src_logits.shape[1]

        elif self.use_varifocal_loss:
            src_boxes = outputs['pred_boxes'][idx]
            target_boxes = torch.cat([t['boxes'][i] for t, (_, i) in zip(targets, indices)], dim=0)

            iou_targets=torch.diag(box_ops.box_iou(
                box_ops.box_cxcywh_to_xyxy(src_boxes.detach()),
                box_ops.box_cxcywh_to_xyxy(target_boxes))[0])
            pos_ious = iou_targets.clone().detach()

            cls_iou_targets = torch.zeros((src_logits.shape[0], src_logits.shape[1],self.num_classes),
                                        dtype=src_logits.dtype, device=src_logits.device)

            pos_ind=[id for id in idx]
            pos_ind.append(target_classes_o)
            cls_iou_targets[pos_ind] = pos_ious
            loss_ce = sigmoid_varifocal_loss(src_logits, cls_iou_targets, num_boxes, alpha=self.focal_alpha, gamma=2) * src_logits.shape[1]
        else:
            target_classes = torch.full(src_logits.shape[:2], self.num_classes,
                                        dtype=torch.int64, device=src_logits.device)
            target_classes[idx] = target_classes_o

            target_classes_onehot = torch.zeros([src_logits.shape[0], src_logits.shape[1], src_logits.shape[2]+1],
                                                dtype=src_logits.dtype, layout=src_logits.layout, device=src_logits.device)
            target_classes_onehot.scatter_(2, target_classes.unsqueeze(-1), 1)

            target_classes_onehot = target_classes_onehot[:,:,:-1]
            loss_ce = sigmoid_focal_loss(src_logits, target_classes_onehot, num_boxes, alpha=self.focal_alpha, gamma=2) * src_logits.shape[1]
        losses = {'loss_ce': loss_ce}

        if log:
            # TODO this should probably be a separate loss, not hacked in this one here
            losses['class_error'] = 100 - accuracy(src_logits[idx], target_classes_o)[0]
        return losses

    @torch.no_grad()
    def loss_cardinality(self, outputs, targets, indices, num_boxes):
        """ Compute the cardinality error, ie the absolute error in the number of predicted non-empty boxes
        This is not really a loss, it is intended for logging purposes only. It doesn't propagate gradients
        """
        pred_logits = outputs['pred_logits']
        device = pred_logits.device
        tgt_lengths = torch.as_tensor([len(v["labels"]) for v in targets], device=device)
        # Count the number of predictions that are NOT "no-object" (which is the last class)
        card_pred = (pred_logits.argmax(-1) != pred_logits.shape[-1] - 1).sum(1)
        card_err = F.l1_loss(card_pred.float(), tgt_lengths.float())
        losses = {'cardinality_error': card_err}
        return losses

    def loss_boxes(self, outputs, targets, indices, num_boxes):
        """Compute the losses related to the bounding boxes, the L1 regression loss and the GIoU loss
           targets dicts must contain the key "boxes" containing a tensor of dim [nb_target_boxes, 4]
           The target boxes are expected in format (center_x, center_y, w, h), normalized by the image size.
        """
        assert 'pred_boxes' in outputs
        idx = self._get_src_permutation_idx(indices)
        src_boxes = outputs['pred_boxes'][idx]
        target_boxes = torch.cat([t['boxes'][i] for t, (_, i) in zip(targets, indices)], dim=0)

        loss_bbox = F.l1_loss(src_boxes, target_boxes, reduction='none')

        losses = {}
        losses['loss_bbox'] = loss_bbox.sum() / num_boxes

        loss_giou = 1 - torch.diag(box_ops.generalized_box_iou(
            box_ops.box_cxcywh_to_xyxy(src_boxes),
            box_ops.box_cxcywh_to_xyxy(target_boxes)))
        losses['loss_giou'] = loss_giou.sum() / num_boxes
        return losses
    
    def loss_masks(self, outputs, targets, indices, num_boxes):
        """Compute BCE-with-logits and Dice losses for segmentation masks on matched pairs.
        Expects outputs to contain 'pred_masks' of shape [B, Q, H, W] and targets with key 'masks'.
        """
        assert 'pred_masks' in outputs, "pred_masks missing in model outputs"
        pred_masks = outputs['pred_masks']  # [B, Q, H, W]
        # gather matched prediction masks
        idx = self._get_src_permutation_idx(indices)
        src_masks = pred_masks[idx]  # [N, H, W]
        # handle no matches
        if src_masks.numel() == 0:
            return {
                'loss_mask_ce': src_masks.sum(),
                'loss_mask_dice': src_masks.sum(),
            }
        # gather matched target masks
        target_masks = torch.cat([t['masks'][j] for t, (_, j) in zip(targets, indices)], dim=0)  # [N, Ht, Wt]
        
        # No need to upsample predictions as we are using normalized coordinates :)
        # N x 1 x H x W
        src_masks = src_masks.unsqueeze(1)
        target_masks = target_masks.unsqueeze(1).float()

        num_points = max(src_masks.shape[-2], src_masks.shape[-2] * src_masks.shape[-1] // self.mask_point_sample_ratio)

        with torch.no_grad():
            # sample point_coords
            point_coords = get_uncertain_point_coords_with_randomness(
                src_masks,
                lambda logits: calculate_uncertainty(logits),
                num_points,
                3,
                0.75,
            )
            # get gt labels
            point_labels = point_sample(
                target_masks,
                point_coords,
                align_corners=False,
                mode="nearest",
            ).squeeze(1)

        point_logits = point_sample(
            src_masks,
            point_coords,
            align_corners=False,
        ).squeeze(1)

        losses = {
            "loss_mask_ce": sigmoid_ce_loss_jit(point_logits, point_labels, num_boxes),
            "loss_mask_dice": dice_loss_jit(point_logits, point_labels, num_boxes),
        }

        del src_masks
        del target_masks
        return losses
    
 
    def _get_src_permutation_idx(self, indices):
        # permute predictions following indices
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def _get_tgt_permutation_idx(self, indices):
        # permute targets following indices
        batch_idx = torch.cat([torch.full_like(tgt, i) for i, (_, tgt) in enumerate(indices)])
        tgt_idx = torch.cat([tgt for (_, tgt) in indices])
        return batch_idx, tgt_idx

    def get_loss(self, loss, outputs, targets, indices, num_boxes, **kwargs):
        loss_map = {
            'labels': self.loss_labels,
            'cardinality': self.loss_cardinality,
            'boxes': self.loss_boxes,
            'masks': self.loss_masks,
        }
        assert loss in loss_map, f'do you really want to compute {loss} loss?'
        return loss_map[loss](outputs, targets, indices, num_boxes, **kwargs)

    def forward(self, outputs, targets):
        """ This performs the loss computation.
        Parameters:
             outputs: dict of tensors, see the output specification of the model for the format
             targets: list of dicts, such that len(targets) == batch_size.
                      The expected keys in each dict depends on the losses applied, see each loss' doc
        """
        group_detr = self.group_detr if self.training else 1
        outputs_without_aux = {k: v for k, v in outputs.items() if k != 'aux_outputs'}

        # Retrieve the matching between the outputs of the last layer and the targets
        indices = self.matcher(outputs_without_aux, targets, group_detr=group_detr)

        # Compute the average number of target boxes accross all nodes, for normalization purposes
        num_boxes = sum(len(t["labels"]) for t in targets)
        if not self.sum_group_losses:
            num_boxes = num_boxes * group_detr
        num_boxes = torch.as_tensor([num_boxes], dtype=torch.float, device=next(iter(outputs.values())).device)
        if is_dist_avail_and_initialized():
            torch.distributed.all_reduce(num_boxes)
        num_boxes = torch.clamp(num_boxes / get_world_size(), min=1).item()

        # Compute all the requested losses
        losses = {}
        for loss in self.losses:
            losses.update(self.get_loss(loss, outputs, targets, indices, num_boxes))

        # In case of auxiliary losses, we repeat this process with the output of each intermediate layer.
        if 'aux_outputs' in outputs:
            for i, aux_outputs in enumerate(outputs['aux_outputs']):
                indices = self.matcher(aux_outputs, targets, group_detr=group_detr)
                for loss in self.losses:
                    kwargs = {}
                    if loss == 'labels':
                        # Logging is enabled only for the last layer
                        kwargs = {'log': False}
                    l_dict = self.get_loss(loss, aux_outputs, targets, indices, num_boxes, **kwargs)
                    l_dict = {k + f'_{i}': v for k, v in l_dict.items()}
                    losses.update(l_dict)

        if 'enc_outputs' in outputs:
            enc_outputs = outputs['enc_outputs']
            indices = self.matcher(enc_outputs, targets, group_detr=group_detr)
            for loss in self.losses:
                kwargs = {}
                if loss == 'labels':
                    # Logging is enabled only for the last layer
                    kwargs['log'] = False
                l_dict = self.get_loss(loss, enc_outputs, targets, indices, num_boxes, **kwargs)
                l_dict = {k + f'_enc': v for k, v in l_dict.items()}
                losses.update(l_dict)

        return losses


class ClipCriterionRFDET:
    def __init__(self, num_classes, n_det_queries, aux_loss, weight_dict, 
                 max_frame_length, n_aux, matcher_cfg, aux_weights, hidden_dim=256, use_dab=True):
        """Hybrid criterion using RF-DETR loss inside MeMOTR’s temporal framework."""
        self.num_classes = num_classes
        self.n_det_queries = n_det_queries
        self.aux_loss = aux_loss
        self.weight_dict = weight_dict
        self.max_frame_length = max_frame_length
        self.n_aux = n_aux
        self.hidden_dim = hidden_dim
        self.use_dab = use_dab
        self.device = None
        self.loss = {}
        self.log = {}
        self.n_gts = []
        self.frame_weights = torch.ones(max_frame_length, dtype=torch.float)

        # Build RF-DETR matcher and criterion
        self.matcher = RFDMatcher(
            cost_class=matcher_cfg.get("MATCH_COST_CLASS", 1.0),
            cost_bbox=matcher_cfg.get("MATCH_COST_BBOX", 1.0),
            cost_giou=matcher_cfg.get("MATCH_COST_GIOU", 1.0),
            focal_alpha=matcher_cfg.get("FOCAL_ALPHA", 0.25),
        )

        self.rfdet_criterion = SetCriterion(
            num_classes=num_classes,
            matcher=self.matcher,
            weight_dict=weight_dict,
            focal_alpha=0.25,
            losses=['labels', 'boxes', 'cardinality'],
        )

    def set_device(self, device):
        self.device = device
        self.rfdet_criterion.to(device)

    def init_a_clip(self, batch: dict, hidden_dim: int, num_classes: int, device: torch.device):
        """
        Initialize tracking instances and loss containers for a new video clip.
        This mirrors MeMOTR’s ClipCriterion.init_a_clip but uses RF-DETR for losses.
        """
        self.device = device

        # 1. Reset accumulators
        self.loss = {}
        self.log = {}
        self.n_gts = []

        # 2. Initialize per-frame TrackInstances
        tracked_instances = TrackInstances.init_tracks(
            batch=batch,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            device=device,
            use_dab=self.use_dab,
        )

        # 3. Prepare per-frame loss containers
        for i in range(len(batch["imgs"])):
            self.loss[f"frame{i}"] = torch.tensor(0.0, device=device)
            self.log[f"frame{i}"] = torch.tensor(0.0, device=device)
            self.n_gts.append(0)

        return tracked_instances

    def process_single_frame(
        self,
        model_outputs: dict,
        tracked_instances: List[TrackInstances],
        frame_idx: int,
    ):
        """
        RF-DETR based single-frame loss computation inside MeMOTR's clip processing.
        This keeps MeMOTR's tracking structure but replaces its manual loss calc
        with RF-DETR's SetCriterion.
        """

        # === 1. Get ground truths for this frame ===
        gt_trackinstances = self.gt_trackinstances_list[frame_idx]

        # === 2. Update tracked instances (motion continuity) ===
        tracked_instances = self.update_tracked_instances(
            model_outputs=model_outputs,
            tracked_instances=tracked_instances,
        )

        # === 3. Prepare DETR-style outputs ===
        rf_outputs = {
            "pred_logits": model_outputs["pred_logits"],
            "pred_boxes": model_outputs["pred_bboxes"],
        }
        if "aux_outputs" in model_outputs:
            rf_outputs["aux_outputs"] = model_outputs["aux_outputs"]

        # === 4. Convert ground-truth TrackInstances → target dicts ===
        targets = trackinstances_to_targets(gt_trackinstances, self.device)

        # === 5. Compute loss with RF-DETR criterion ===
        loss_dict = self.rfdet_criterion(rf_outputs, targets)

        # === 6. Accumulate loss values (MeMOTR style) ===
        # Initialize loss dict entries if first frame
        if frame_idx == 0 and not self.loss:
            for k in loss_dict.keys():
                self.loss[k] = torch.tensor(0.0, device=self.device)
        # Weighted accumulation by frame
        for k, v in loss_dict.items():
            self.loss[k] += v * self.frame_weights[frame_idx]
            self.log[f"frame{frame_idx}_{k}"] = v.item()

        # === 7. Count number of GT boxes for normalization ===
        n_gts = sum(len(gts) for gts in gt_trackinstances)
        self.n_gts.append(n_gts)

        # === 8. Return updated tracks (unchanged tracking logic) ===
        # For now, we skip detection-to-track matching inside the criterion
        # because RF-DETR's matcher already covers GT–prediction assignment
        # at the frame level.
        new_trackinstances = []
        unmatched_detections = []

        return tracked_instances, new_trackinstances, unmatched_detections

    
    def update_tracked_instances(self, model_outputs: dict, tracked_instances: List[TrackInstances])\
            -> List[TrackInstances]:
        """
        Update tracked instances.
        """
        for b in range(len(tracked_instances)):
            if len(tracked_instances[b]) > 0:
                track_mask = model_outputs["query_mask"][b][self.n_det_queries:]
                tracked_instances[b].boxes = model_outputs["pred_bboxes"][b][self.n_det_queries:][~track_mask]
                tracked_instances[b].logits = model_outputs["pred_logits"][b][self.n_det_queries:][~track_mask]
                # Query embed and ref_pts will be updated in the query_updater module.
                tracked_instances[b].output_embed = model_outputs["outputs"][b][self.n_det_queries:][~track_mask]
                tracked_instances[b].matched_idx = torch.zeros((0, ), dtype=tracked_instances[b].matched_idx.dtype)
                tracked_instances[b].labels = torch.zeros((0, ), dtype=tracked_instances[b].matched_idx.dtype)
        return tracked_instances

    def get_sum_loss_dict(self, loss_dict: dict):
        """
        Compute weighted total loss from individual components (RF-DETR style).
        """
        def get_weight(loss_name):
            if "loss_bbox" in loss_name:
                return self.rfdet_criterion.weight_dict.get("loss_bbox", 1.0)
            elif "loss_giou" in loss_name:
                return self.rfdet_criterion.weight_dict.get("loss_giou", 1.0)
            elif "loss_ce" in loss_name:
                return self.rfdet_criterion.weight_dict.get("loss_ce", 1.0)
            elif "loss_mask_ce" in loss_name:
                return self.rfdet_criterion.weight_dict.get("loss_mask_ce", 1.0)
            elif "loss_mask_dice" in loss_name:
                return self.rfdet_criterion.weight_dict.get("loss_mask_dice", 1.0)
            else:
                return 1.0  # fallback for aux losses

        loss = sum([get_weight(k) * v for k, v in loss_dict.items()])
        return loss


    def get_mean_by_n_gts(self) -> Tuple[Dict, Dict]:
        
        total_n_gts = sum(self.n_gts)
        total_n_gts = torch.as_tensor(total_n_gts, dtype=torch.float, device=self.device)
        n_gts = torch.as_tensor(self.n_gts, dtype=torch.float, device=self.device)
        if is_distributed():
            torch.distributed.all_reduce(total_n_gts)
            torch.distributed.all_reduce(n_gts)
        total_n_gts = torch.clamp(total_n_gts / distributed_world_size(), min=1).item()
        n_gts = torch.clamp(n_gts / distributed_world_size(), min=1).tolist()

        loss = {}
        for k in self.loss:
            loss[k] = self.loss[k] / total_n_gts
        log = {}
        for k in self.log:
            for i in range(len(n_gts)):
                if f"frame{i}" in k:
                    log[k] = (self.log[k] / n_gts[i], 1)
                    break
        return loss, log


def build(config: dict):
    dataset_num_classes = {"DanceTrack": 1}
    return ClipCriterionRFDET(
        num_classes=dataset_num_classes[config["DATASET"]],
        n_det_queries=config["NUM_DET_QUERIES"],
        aux_loss=config["AUX_LOSS"],
        weight_dict={
            "loss_bbox": config["LOSS_WEIGHT_L1"],
            "loss_giou": config["LOSS_WEIGHT_GIOU"],
            "loss_ce": config["LOSS_WEIGHT_FOCAL"],
        },
        max_frame_length=max(config["SAMPLE_LENGTHS"]),
        n_aux=config["NUM_DEC_LAYERS"] - 1,
        matcher_cfg=config,
        aux_weights=config["AUX_LOSS_WEIGHT"],
        hidden_dim=config["HIDDEN_DIM"],
        use_dab=config["USE_DAB"],
    )