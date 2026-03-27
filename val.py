from ultralytics.models import YOLO
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
 
if __name__ == '__main__':
    model = YOLO(model='/080038/gqh/YOLOv11/ultralytics-main/runs/train/exp79/weights/best.pt')
    model.val(data='/080038/gqh/v93/v9/data/nuts.yaml', split='val', batch=32, device='0', project='/080038/gqh/YOLOv11/ultralytics-main/runs/val', name='exp',
              half=False,)