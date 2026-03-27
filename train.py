# -*- coding: utf-8 -*-

import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    # model.load('yolo11n.pt') # 加载预训练权重,改进或者做对比实验时候不建议打开，因为用预训练模型整体精度没有很明显的提升
    model = YOLO(model=r'/080038/gqh/YOLOv11/ultralytics-main/ultralytics/cfg/models/12/YOLOv12n/yolov12-2C2f.yaml')
    model.train(data=r'/080038/gqh/v93/v9/data/steel10800.yaml',
                imgsz=640,
                epochs=300,
                batch=32,
                workers=0,
                device='0',
                optimizer='SGD',
                close_mosaic=10,
                resume=False,
                project='/080038/gqh/YOLOv11/ultralytics-main/runs/train',
                name='exp',
                single_cls=False,
                cache=False,
                )
