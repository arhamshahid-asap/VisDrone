# Small Object Detection with YOLOv8: Baseline vs Fine-Tuned

AI 375 Computer Vision, Assignment 2
Author: M. Arham Shahid (BSAI, University of Management and Technology)

This project tests whether fine-tuning YOLOv8s on the VisDrone aerial dataset improves small-object detection compared with the original COCO-pretrained YOLOv8s. Both models use the same architecture (YOLOv8s), the same resolution (960 px) and the same test images.

## Results (1,610 test images, 6 shared classes)

| Metric | Baseline | Fine-tuned |
|---|---|---|
| Precision (conf 0.25) | 0.744 | 0.733 |
| Recall (conf 0.25) | 0.172 | 0.566 |
| mAP@0.5 | 0.141 | 0.457 |
| mAP@0.5:0.95 | 0.082 | 0.270 |
| AP small objects (<32 px) | 0.031 | 0.143 |
| Recall small objects | 0.071 | 0.438 |
| Recall crowded scenes (50+ objects) | 0.155 | 0.509 |
| False positives per image | 2.72 | 9.47 |
| Inference time (ms) | 17.2 | 21.0 |
| FPS | 58.0 | 47.7 |

Fine-tuned model on all 10 VisDrone classes (test set): precision 0.524, recall 0.411, mAP@0.5 0.397, mAP@0.5:0.95 0.232. These numbers include harder classes and are not comparable with the table above.

Fine-tuning roughly triples recall and mAP@0.5 while precision stays about the same. The cost is more false positives per image and slightly slower inference. See the technical report for the full analysis.

## Repository contents

| Path | Description |
|---|---|
| `YOLOv8_VisDrone.ipynb` | Full notebook with all outputs retained (training, evaluation, plots) |
| `webcam_demo.py` | Script for live detection and recording a demo video |
| `models/best.pt` | Best fine-tuned weights (epoch 44) |
| `config/` | `training_config.yaml`, `environment.json`, `split_sizes.json` |
| `results/` | Comparison tables (CSV/JSON) and the training log |
| `figures/` | Loss curves, metric comparison, per-class AP, confidence histogram |
| `samples/` | Five test images with ground truth, baseline and fine-tuned detections |
| `report/Technical_Report.docx` | Technical report |
| `requirements.txt` | Python libraries |

## Dataset

VisDrone2019-DET (https://github.com/VisDrone/VisDrone-Dataset), 10 classes: pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus, motor.

| Split | Images |
|---|---|
| Train | 6,471 |
| Validation | 548 |
| Test (test-dev) | 1,610 |

The test set was not used for training or model selection. The dataset is not included in this repository. The notebook downloads and converts it automatically through the Ultralytics `VisDrone.yaml` config.

## Preprocessing

- Ultralytics converts the annotations to YOLO format. Regions marked "ignore" are dropped.
- Images are resized with letterboxing to 960 px. Training uses the default Ultralytics augmentation (mosaic, HSV, flip, scale, translate).
- The pretrained model has 80 COCO classes, so both models are mapped to six shared classes for a fair comparison:

| Shared class | COCO (baseline) | VisDrone (fine-tuned and ground truth) |
|---|---|---|
| person | person | pedestrian, people |
| bicycle | bicycle | bicycle |
| car | car | car, van |
| motorcycle | motorcycle | motor |
| bus | bus | bus |
| truck | truck | truck |

Tricycle and awning-tricycle are excluded from the shared comparison.

## Training configuration

| Parameter | Value |
|---|---|
| Model | YOLOv8s, initialised from COCO weights |
| Epochs | 50 (early stopping patience 15) |
| Batch size | 8 |
| Image size | 960 |
| Optimizer | SGD, momentum 0.937, weight decay 0.0005 |
| Learning rate | 0.01 initial, final factor 0.01 |
| Seed | 42 (deterministic mode) |
| Hardware | Tesla T4 GPU (Google Colab) |

Training was interrupted once by the Colab session and resumed from the last checkpoint.

## Evaluation method

Both models run through identical code: confidence 0.001, NMS IoU 0.7. mAP is computed with pycocotools. Precision, recall and false-positive counts use confidence 0.25 and IoU 0.5. "Small" means under 32 x 32 pixels in the original image. "Crowded" means 50 or more objects in an image. Inference time covers pre-processing, inference and post-processing, measured after a warm-up.

## Environment

Python 3.13, PyTorch 2.14, Ultralytics 8.4.250, Tesla T4. See `config/environment.json`.

```bash
pip install -r requirements.txt
```

## How to reproduce

1. Open `YOLOv8_VisDrone.ipynb` in Google Colab and select a T4 GPU (Runtime > Change runtime type).
2. Run all cells. The dataset downloads automatically. If Colab disconnects, run all again and training resumes.
3. Results are saved to `MyDrive/cv_a2` on Google Drive.

Small numerical differences are possible on different GPUs, even with the same seed.

## Live demo script

```bash
python webcam_demo.py --weights models/best.pt
python webcam_demo.py --weights models/best.pt --source http://PHONE_IP:8080/video
```

It shows boxes, class labels, confidence and FPS, and records 18 seconds to `demo.mp4`.
**A demo video is not included in this submission because the webcam was unavailable.**

## Limitations

- Recall is still only 0.57 overall and 0.44 for small objects.
- Bicycle and person remain the weakest classes.
- Some false positives may be real objects missing from the ground truth. This was not checked manually.
- Results come from one training run with one seed.
- The comparison covers six merged classes, not the full VisDrone benchmark.
