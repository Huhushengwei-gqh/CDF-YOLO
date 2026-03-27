# -*- coding: utf-8 -*-

import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    # model.load('yolo11n.pt') # 加载预训练权重,改进或者做对比实验时候不建议打开，因为用预训练模型整体精度没有很明显的提升
    model = YOLO(model=r'/080038/gqh/YOLOv11/ultralytics-main/runs/train/exp99/weights/best.pt')
    model.predict( source='/080038/PCB/images/test',
                imgsz=640,
                batch=1,
                device='0',
                project='/080038/gqh/YOLOv11/ultralytics-main/runs/detect', 
                name='exp',
                save=True
                )
