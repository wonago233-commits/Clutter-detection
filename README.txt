Description


//All experimental P-R images results are stored in the folder "wwj-result".

//GitHub file size is limit, so I couldn't upload all the training results. I have uploaded them to Google Drive instead:
https://drive.google.com/drive/folders/1L_JF3kahz_P5X38zZZJ8IWj3zAJvn4oV?usp=sharing

yolov5/
│
├── data/                  # Dataset configuration
│   └── *.yaml
│
├── models/                # Model definitions
│   ├── common.py
│   ├── yolo.py
│   └── *.yaml             # Model architectures (e.g., yolov5s.yaml)
│
├── utils/                 # Utility functions
│   ├── datasets.py
│   ├── loss.py
│   ├── metrics.py
│   └── general.py
│
├── train.py               # Training entry point
├── val.py                 # Validation / testing
├── detect.py              # Inference
│
├── runs/                  # Output results, this folder is invisible in the repo
│   └── train/
│       └── exp*/
│
├── weights/               # Pretrained weights
│   └── *.pt
│
|
│
└── README.md

Files Relevant to My Modifications

This project is based on YOLOv5. The following files are the main locations of my modifications:

1. models/common.py
Main custom modules are implemented here, including:
- SPDConv
- attention modules such as CA / CBAM / SE

2. models/yolo.py
Used to parse the model configuration and build the network.
Modified to support newly added modules.

3. models/*.yaml
These files define different experimental model structures.
Examples include:
- baseline YOLOv5s
- YOLOv5s + CA
- YOLOv5s + SPDConv
- YOLOv5s + CA + EIoU + SPDConv

4. utils/loss.py
Modified for loss-function experiments.
Mainly used to test EIoU-based regression loss.

5. data/*.yaml
Defines the dataset path, class names, and training/validation split.


