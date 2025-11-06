# 🎯 Criterion System – Mathematical and Code Mapping (MeMOTR + RF-DETR Hybrid)

This document explains the relationship between the **mathematical formulation** and the **code structure** of the new hybrid criterion system (`ClipCriterionRFDET` + `SetCriterion`).

---

## 🧮 Mathematical ↔ Code Mapping Table

| **#** | **Mathematical Concept / Formula** | **Corresponding Method / Function (Code)** | **Notes / Implementation Detail** |
|-------|------------------------------------|--------------------------------------------|-----------------------------------|
| **1** | **Per-clip total loss**  <br> \(\displaystyle \mathcal{L}_{clip} = \sum_t w_t \mathcal{L}_{RF-DETR}(I_t)\) | `ClipCriterionRFDET.process_single_frame()` (accumulation loop) and `ClipCriterionRFDET.get_mean_by_n_gts()` | Each frame loss from `SetCriterion` is added to `self.loss[k]` weighted by `self.frame_weights[frame_idx]`. |
| **2** | **Per-frame RF-DETR loss**  <br> \(\mathcal{L}_{RF-DETR}(I_t)\) | `SetCriterion.forward()` | Called once per frame inside `process_single_frame()`. Handles Hungarian matching + loss computation internally. |
| **3** | **Hungarian matching**  <br> \(\displaystyle \sigma_t = \arg\min_\sigma \sum_j [\lambda_{cls}\mathcal{C}_{cls} + \lambda_{L1}\|\cdot\|_1 + \lambda_{GIoU}(1-\text{GIoU})]\) | `RFDMatcher.__call__()` (constructed in `ClipCriterionRFDET.__init__`) | Computes bipartite matching between predicted queries and GT boxes for each frame. |
| **4** | **Classification loss (Focal / Varifocal)**  <br> \(\mathcal{L}_{cls,t} = -\frac{1}{M_t} \sum_j \alpha (1-\hat{p}^{(y_j)})^\gamma \log(\hat{p}^{(y_j)})\) | `SetCriterion.loss_labels()` → uses `sigmoid_focal_loss()` or `sigmoid_varifocal_loss()` depending on flags | Handles matched indices to compute per-query focal-style classification loss. |
| **5** | **Box L1 loss**  <br> \(\mathcal{L}_{L1,t} = \frac{1}{M_t} \sum_j \|\hat{b}_{\sigma(j)} - b_j\|_1\) | `SetCriterion.loss_boxes()` → line `loss_bbox = F.l1_loss(...)` | L1 distance between matched predicted and GT boxes. |
| **6** | **GIoU loss**  <br> \(\mathcal{L}_{GIoU,t} = \frac{1}{M_t} \sum_j (1 - \text{GIoU}(\hat{b}, b))\) | `SetCriterion.loss_boxes()` → line `loss_giou = 1 - torch.diag(box_ops.generalized_box_iou(...))` | Uses `box_ops.generalized_box_iou()` from RF-DETR utilities. |
| **7** | **Cardinality loss**  <br> \(\mathcal{L}_{card,t} = \frac{1}{B}\sum_b |\hat{N}_b - N_b|\) | `SetCriterion.loss_cardinality()` | Optional auxiliary loss for stabilizing number of predictions. |
| **8** | **Auxiliary decoder loss**  <br> \(\displaystyle \mathcal{L}_{aux} = \sum_{l=1}^{L-1} \beta_l \mathcal{L}_{RF-DETR}^{(l)}(I_t)\) | Internal loop in `SetCriterion.forward()` handling `aux_outputs` | Iterates over `outputs['aux_outputs']` and applies losses at each decoder layer. Weighted by `aux_weights`. |
| **9** | **Total weighted loss for a frame**  <br> \(\displaystyle \mathcal{L}_{frame} = \lambda_{cls}\mathcal{L}_{cls} + \lambda_{L1}\mathcal{L}_{L1} + \lambda_{GIoU}\mathcal{L}_{GIoU} + \lambda_{card}\mathcal{L}_{card}\) | `SetCriterion.forward()` + `ClipCriterionRFDET.get_sum_loss_dict()` | `weight_dict` provides λ weights for each component; `get_sum_loss_dict()` multiplies and sums them to one scalar total. |
| **10** | **Normalization by number of GTs**  <br> \(\displaystyle \bar{\mathcal{L}}_{clip} = \frac{\mathcal{L}_{clip}}{\sum_t M_t}\) | `ClipCriterionRFDET.get_mean_by_n_gts()` | Divides accumulated losses by total GT count (`self.n_gts`). Uses distributed reduction if needed. |
| **11** | **Temporal tracking update** (not a loss) — continuity of track queries | `ClipCriterionRFDET.update_tracked_instances()` | Applies model’s `query_mask` to retain or drop active track queries for the next frame. |
| **12** | **GT conversion**  (TrackInstances → targets dicts) | `trackinstances_to_targets()` | Produces `targets = [{"labels": ..., "boxes": ...}]` for input to `SetCriterion`. |
| **13** | **Overall total loss used for backprop**  <br> \(\mathcal{L}_{total} = \frac{1}{\sum_t M_t}\sum_t w_t(\lambda_{cls}\mathcal{L}_{cls,t} + \lambda_{L1}\mathcal{L}_{L1,t} + \lambda_{GIoU}\mathcal{L}_{GIoU,t} + \sum_l \beta_l \mathcal{L}_{aux,t}^{(l)})\) | Combined result of `ClipCriterionRFDET.get_sum_loss_dict()` and `get_mean_by_n_gts()` | The scalar loss returned to the optimizer during training, matching DETR-style supervision but aggregated temporally. |

---

## 🧠 Interpretation Summary

- Rows **2–9** → internal **RF-DETR SetCriterion** (per-frame Hungarian matching + losses).  
- Rows **1, 10–13** → external **ClipCriterionRFDET** (temporal accumulation + normalization).  
- Integration point between both: **`process_single_frame()`**.

---

## 🧩 Data & Computation Flow

```text
┌───────────────────────────────────────────────┐
│              Model Forward Pass               │
│ (memotr.py → MeMOTR.forward(frame, tracks))   │
└───────────────────────────────────────────────┘
                │
                ▼
┌───────────────────────────────────────────────┐
│ Outputs (per frame):                          │
│   pred_logits  ∈ ℝ[B × Q × C]                 │
│   pred_bboxes  ∈ ℝ[B × Q × 4]                 │
│   aux_outputs  = [{...}, ...] (optional)      │
│   outputs      = decoder query embeddings     │
│   query_mask   = active track flags           │
└───────────────────────────────────────────────┘
                │
                ▼
┌───────────────────────────────────────────────┐
│   Criterion Interface (ClipCriterionRFDET)    │
│   process_single_frame(model_outputs, tracks) │
└───────────────────────────────────────────────┘
                │
                ▼
        🔹 Step 1: Ground Truth Retrieval
        gt_trackinstances = self.gt_trackinstances_list[t]
                │
        🔹 Step 2: Track Query Update
        → update_tracked_instances()
                │
        🔹 Step 3: Prepare DETR-format inputs
        rf_outputs = {
          "pred_logits": model_outputs["pred_logits"],
          "pred_boxes":  model_outputs["pred_bboxes"],
          "aux_outputs": model_outputs.get("aux_outputs", [])
        }
                │
        🔹 Step 4: GT Conversion
        targets = trackinstances_to_targets(gt_trackinstances)
                │
                ▼
┌───────────────────────────────────────────────┐
│     SetCriterion.forward(rf_outputs, targets) │
│         (RF-DETR internal criterion)          │
└───────────────────────────────────────────────┘
                │
                ▼
        🔹 Step 5: Matching
        σ = argminΣ[λ_cls*C_cls + λ_L1*‖b̂-b‖ + λ_GIoU*(1-GIoU)]
             ↓
        HungarianMatcher.__call__()
                │
                ▼
        🔹 Step 6: Loss Computations
        ┌────────────────────────────┐
        │ loss_labels() → L_cls      │  Focal / Varifocal Loss
        │ loss_boxes()  → L_L1, L_GIoU│  L1 + GIoU Loss
        │ loss_cardinality() → L_card│  Count regularization
        └────────────────────────────┘
                │
        🔹 Step 7: Combine
        L_RFDETR = λ_cls*L_cls + λ_L1*L_L1 + λ_GIoU*L_GIoU + λ_card*L_card
        (auxiliary layers included)
                │
                ▼
┌───────────────────────────────────────────────┐
│ Back to ClipCriterionRFDET                    │
│ Accumulate losses: self.loss[k] += L_t * w_t  │
│ Log per-frame values in self.log[...]         │
└───────────────────────────────────────────────┘
                │
                ▼
        🔹 Step 8: Normalize by GT Count
        (get_mean_by_n_gts)
        L̄_clip = Σ_t L_t / Σ_t |GT_t|
                │
                ▼
        🔹 Step 9: Weighted Sum (Final Loss)
        total_loss = Σ_k weight[k] * self.loss[k]
                │
                ▼
┌───────────────────────────────────────────────┐
│         Backpropagation Step                  │
│         (optimizer.backward(total_loss))      │
└───────────────────────────────────────────────┘


## 🧮 Formula Path Summary

| **Mathematical Symbol** | **Where Computed** | **Code Reference** |
|--------------------------|--------------------|--------------------|
| \( \hat{p}_{i,t}, \hat{b}_{i,t} \) | Model output per frame | `MeMOTR.forward()` |
| \( \sigma_t \) (Hungarian assignment) | Matching step | `RFDMatcher.__call__()` |
| \( \mathcal{L}_{cls,t} \) | Focal / Varifocal classification loss | `SetCriterion.loss_labels()` |
| \( \mathcal{L}_{L1,t} \) | L1 box regression loss | `SetCriterion.loss_boxes()` |
| \( \mathcal{L}_{GIoU,t} \) | Generalized IoU loss | `SetCriterion.loss_boxes()` |
| \( \mathcal{L}_{card,t} \) | Cardinality (count) loss | `SetCriterion.loss_cardinality()` |
| \( \mathcal{L}_{RF-DETR}(I_t) \) | Combined per-frame loss | `SetCriterion.forward()` |
| \( \mathcal{L}_{clip} = \sum_t w_t \mathcal{L}_t \) | Frame-wise accumulation | `ClipCriterionRFDET.process_single_frame()` |
| \( \bar{\mathcal{L}}_{clip} = \frac{\mathcal{L}_{clip}}{\sum_t M_t} \) | Normalization by total GT count | `ClipCriterionRFDET.get_mean_by_n_gts()` |
| \( \mathcal{L}_{total} = \sum_k \lambda_k \mathcal{L}_k \) | Weighted total loss | `ClipCriterionRFDET.get_sum_loss_dict()` |

---

## 🧠 Intuitive Summary

- **Model** → produces spatial predictions (`pred_logits`, `pred_bboxes`) for all queries.  
- **RF-DETR SetCriterion** → performs *Hungarian matching* and *per-frame loss computation*.  
- **ClipCriterionRFDET** → manages *temporal accumulation*, *normalization*, and *continuity updates* across frames.  

---

### 📘 Final Loss Formulation

The overall temporal–DETR hybrid loss is given by:

\[
\mathcal{L}_{total}
= \frac{1}{\sum_t M_t}
\sum_{t=1}^T
w_t \Big[
\lambda_{cls}\mathcal{L}_{cls,t}
+ \lambda_{L1}\mathcal{L}_{L1,t}
+ \lambda_{GIoU}\mathcal{L}_{GIoU,t}
+ \lambda_{card}\mathcal{L}_{card,t}
\Big]
\]

Where:

- \( M_t \): number of ground-truth boxes in frame \( t \)  
- \( w_t \): frame weighting factor (usually 1)  
- \( \lambda_{cls}, \lambda_{L1}, \lambda_{GIoU}, \lambda_{card} \): respective loss weights  
- Each \(\mathcal{L}_{*,t}\) term corresponds to the functions listed in the table above.  

---

✅ You can append this section directly to the Markdown file  
(e.g. `criterion_mapping.md`) for documentation or internal reports.
