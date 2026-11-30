# Models and data

This page describes the PPE detectors the app uses, why they were chosen, and which datasets can be used to fine-tune them.
All metrics below are **reported by the model authors** on their own data and splits; they were not reproduced by this project
and are not comparable across models.

## PPE detectors

The app bundles two PPE detectors (see [`weights/README.md`](../weights/README.md) for files, checksums and licenses).
The class-to-PPE mapping is defined in `src/ppe_compliance/detection/models.py`.

| Key | Model | Architecture | Classes | Weights license |
|---|---|---|---|---|
| `safetyvision` (default) | [ayushgupta7777/safetyvision-yolov8](https://huggingface.co/ayushgupta7777/safetyvision-yolov8), file `v2/best.pt` | YOLOv8s | 13, with positive and negative (`NO-*`) pairs for hardhat, vest, gloves, goggles and mask, plus `No_Harness`, `Fall-Detected` and `Person` | AGPL-3.0 |
| `chd` | [yihong1120/Construction-Hazard-Detection](https://huggingface.co/yihong1120/Construction-Hazard-Detection) ([GitHub](https://github.com/yihong1120/Construction-Hazard-Detection)) | YOLO26-L (the family has 5 sizes) | 11, with pairs for hardhat, vest and mask, plus `Person`, `Safety Cone`, `machinery`, `utility pole` and `vehicle` | AGPL-3.0 |

### Why these models

- **Classes paired positive/negative.** Both models detect the missing item directly (`NO-Hardhat`, `NO-Safety Vest`, ...), so the app does not need to infer absence from a missing detection.
- **Published metrics.** Most PPE models on public hubs publish no metrics at all. These two do:
  - SafetyVision v2 reports mAP50 0.766 and mAP50-95 0.487 on its test split (4,026 images, imgsz 896), with per-class values. It was trained on about 80k deduplicated images from 5 Roboflow Universe datasets.
  - Construction-Hazard-Detection reports validation mAP50-95 per size on 6,664 validation images, for example 0.5996 for YOLO26s, 0.6482 for YOLO26l and 0.6673 for YOLO26x.
- **Coverage.** SafetyVision covers hardhat, vest, gloves, goggles, mask, harness and falls. Construction-Hazard-Detection covers only hardhat, vest and mask, so the two can be compared on the same video.
- **License.** Both are AGPL-3.0, consistent with Ultralytics. Review the obligations before a networked or commercial deployment.

### Class mapping

The app lower-cases the class names stored in the weights and maps them as follows.

| PPE item | Worn (positive class) | Missing (infraction class) | SafetyVision | CHD |
|---|---|---|---|---|
| Hardhat | `Hardhat` | `NO-Hardhat` | yes | yes |
| Safety vest | `Safety Vest` | `NO-Safety Vest` | yes | yes |
| Mask | `Mask` | `NO-Mask` | yes | yes |
| Gloves | `Gloves` | `NO-Gloves` | yes | no |
| Goggles | `Goggles` | `NO-Goggles` | yes | no |
| Harness | none | `No_Harness` | yes | no |
| Fall | none | `Fall-Detected` | yes | no |

`Person` is not used for compliance. `Safety Cone`, `machinery`, `utility pole` and `vehicle` (CHD) are ignored.
Read `model.names` from the loaded weights rather than hard-coding class ids.

### Caveats specific to each model

- SafetyVision: `NO-Safety Vest` is weak (test mAP50 0.386), and the model card advises against using it as the only vest signal. Run inference at `imgsz=896` to match the reported numbers. The card states a Western-site bias and does not state the dataset licenses.
- Construction-Hazard-Detection: no gloves, goggles or fall classes. Its metrics are on its own validation set and cannot be compared directly with the SafetyVision test set. Run inference at `imgsz=640`.

### Other candidates considered

Not used because they lack negative classes or published metrics, or have weak negative classes:
[Hexmon/vyra-yolo-ppe-detection](https://huggingface.co/Hexmon/vyra-yolo-ppe-detection) (no published metrics),
[constructelligence/construction-site-safety-hazards](https://huggingface.co/constructelligence/construction-site-safety-hazards),
[badmuriss/ppe-detection-yolov8s](https://huggingface.co/badmuriss/ppe-detection-yolov8s) (hardhat and vest only),
[killuminati1/construction-ppe-yolov8](https://huggingface.co/killuminati1/construction-ppe-yolov8),
[Hansung-Cho/yolov8-ppe-detection](https://huggingface.co/Hansung-Cho/yolov8-ppe-detection),
[Nexus3/yolov8n-ppe-detection-6classes](https://huggingface.co/Nexus3/yolov8n-ppe-detection-6classes) (positive classes only),
[SH17 weights](https://github.com/ahmadmughees/SH17dataset) (positive classes only, non-commercial dataset) and
[keremberke/yolov8m-protective-equipment-detection](https://huggingface.co/keremberke/yolov8m-protective-equipment-detection) (val mAP50 0.273).

## Datasets for fine-tuning

| Dataset | Size | Classes | License |
|---|---|---|---|
| [Ultralytics Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe) | 1,000 images, 14,863 boxes (800 train / 200 val, no test split) | 12: helmet, gloves, vest, boots, goggles, Person, no_helmet, no_goggle, no_gloves, no_boots, forklift, no_vest | Images and annotations CC BY 4.0 (per docs) |
| [SH17](https://github.com/ahmadmughees/SH17dataset) ([paper](https://arxiv.org/abs/2407.04590)) | 8,099 images, 75,994 instances | 17 PPE items and body parts, no negative classes | CC BY-NC-SA 4.0 (README); non-commercial |
| [Hard Hat Workers (Roboflow)](https://public.roboflow.com/object-detection/hard-hat-workers) | about 7,035-7,041 images, depending on version | head, helmet, person | Listed as Public Domain by Roboflow |
| [CHV](https://github.com/ZijianWang-ZW/PPE_detection) | 1,330 images | person, vest, 4 helmet colours | No license on the repository; Roboflow mirrors say CC BY 4.0 |
| [Pictor-PPE](https://github.com/ciber-lab/pictor-ppe) | 774 crowd-sourced + 698 web-mined images | Hat, Vest, Worker | Not stated |
| Roboflow [Construction Site Safety](https://universe.roboflow.com/safety-object-detection-app/construction-site-safety-ccp7o) family | Varies | Includes NO-Hardhat, NO-Safety Vest | Several forks list CC BY 4.0; check each page |

A reasonable fine-tuning recipe is a merged, class-remapped mix of the Construction-PPE set and the CC BY 4.0 Roboflow sets,
starting from the SafetyVision `v2/best.pt` weights. Avoid SH17 if the result may be used commercially.
Keep a fixed held-out set (for example Construction-PPE val plus target clips) that is never trained on, and deduplicate across sources.
This is an estimate, not a validated procedure.

## Test video

The sample clips are Pexels videos used under the [Pexels License](https://www.pexels.com/license/); see
[`samples/README.md`](../samples/README.md). Wide or back-view shots are preferred, because labelling recognisable workers as
non-compliant could show them in a bad light.

## Caveats

- Metrics are self-reported, use different datasets and splits, and are not comparable across models.
- Most Ultralytics-trained weights inherit AGPL-3.0 obligations, whatever the card says. Several dataset licenses could not be verified at the original source. Get licensing reviewed before any commercial or networked deployment.
- Worker footage is personal data. Prefer wide or back shots, avoid identifying individuals, and keep humans in the loop.
- PPE detector output is a screening signal, not evidence. A qualified person should review results before any safety decision.
