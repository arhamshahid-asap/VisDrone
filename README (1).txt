AI 375 Computer Vision - Assignment 2
Small Object Detection Using YOLOv8: Baseline vs Fine-Tuned

DATASET
VisDrone2019-DET (https://github.com/VisDrone/VisDrone-Dataset), 10 classes.
Full splits: train (6471 images), val (548), test-dev (1610) used as test set.
The exact counts used are saved in split_sizes.json.

PREPROCESSING
- Ultralytics VisDrone.yaml downloads the data and converts labels to YOLO format;
  regions marked "ignore" are dropped.
- Images are letterboxed to 960 px; training uses Ultralytics default augmentation.
- For baseline comparison, both models are mapped to 6 shared classes
  (person, bicycle, car, motorcycle, bus, truck). See the notebook.

ENVIRONMENT AND LIBRARIES
Google Colab with T4 GPU. Python, ultralytics, torch, opencv-python,
pycocotools, numpy, pandas, matplotlib.
Exact versions and GPU are saved in environment.json.

TRAINING
yolov8s, 960 px, 50 epochs (early stop patience 15), batch 8, SGD,
lr0 0.01, lrf 0.01, momentum 0.937, weight decay 0.0005. Full list:
training_config.yaml.

RANDOM SEED
42 (deterministic=True). Small differences between GPUs are still possible.

REPRODUCE
1. Open YOLOv8_VisDrone.ipynb in Colab and select a T4 GPU.
2. Run all cells. If disconnected, run all again to resume.
3. Results are saved to Google Drive/MyDrive/cv_a2.

DEMO
pip install ultralytics
python webcam_demo.py --weights best.pt
