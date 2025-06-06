import torch
# Some basic setup:
# Setup detectron2 logger
import detectron2
from detectron2.utils.logger import setup_logger
setup_logger()

# import some common libraries
import sys
import numpy as np
import os, json, cv2, random

# import some common detectron2 utilities
from detectron2 import model_zoo
from detectron2.engine import DefaultPredictor
from detectron2.config import get_cfg
from detectron2.utils.visualizer import Visualizer
from detectron2.data import MetadataCatalog, DatasetCatalog

# Detic libraries
sys.path.insert(0, '/Users/tvidk/Library/CloudStorage/OneDrive-WorcesterPolytechnicInstitute(wpi.edu)/WPI/Education/RBE 549/Project 3/Divam/Code/Detic/Detic/third_party/CenterNet2')
from centernet.config import add_centernet_config
sys.path.insert(0, '/Users/tvidk/Library/CloudStorage/OneDrive-WorcesterPolytechnicInstitute(wpi.edu)/WPI/Education/RBE 549/Project 3/Divam/Code/Detic/Detic')
from detic.config import add_detic_config
from detic.modeling.utils import reset_cls_test
from detic.predictor import get_clip_embeddings

# Build the detector and download our pretrained weights
cfg = get_cfg()
add_centernet_config(cfg)
add_detic_config(cfg)
cfg.merge_from_file("Detic/configs/Detic_LCOCOI21k_CLIP_SwinB_896b32_4x_ft4x_max-size.yaml")
cfg.MODEL.WEIGHTS = 'https://dl.fbaipublicfiles.com/detic/Detic_LCOCOI21k_CLIP_SwinB_896b32_4x_ft4x_max-size.pth'
cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.35  # set threshold for this model
cfg.MODEL.ROI_BOX_HEAD.ZEROSHOT_WEIGHT_PATH = 'rand'
cfg.MODEL.ROI_HEADS.ONE_CLASS_PER_PROPOSAL = False # For better visualization purpose. Set to False for all classes.
cfg.MODEL.DEVICE='cpu' # uncomment this to use cpu-only mode.
custom_vocab = ['SUV', 'Sedan', 'Motorcycle', 'Bicycle', 'Truck', 'Pickup Truck', 'Person',
                'Traffic Light', 'Trash Can', 'Traffic cone', 'Stop Sign', 'Fire Hydrant', 'Speed Limit']
# custom_vocab = ['Truck', 
#                 'Pickup Truck',
#                 ]
num_cls = len(custom_vocab)
cfg.MODEL.ROI_HEADS.NUM_CLASSES = num_cls
predictor = DefaultPredictor(cfg)

# Setup the model's vocabulary using build-in datasets

BUILDIN_CLASSIFIER = {
    'lvis': 'Detic/datasets/metadata/lvis_v1_clip_a+cname.npy',
    'objects365': 'Detic/datasets/metadata/o365_clip_a+cnamefix.npy',
    'openimages': 'Detic/datasets/metadata/oid_clip_a+cname.npy',
    'coco': 'Detic/datasets/metadata/coco_clip_a+cname.npy',
}

BUILDIN_METADATA_PATH = {
    'lvis': 'lvis_v1_val',
    'objects365': 'objects365_v2_val',
    'openimages': 'oid_val_expanded',
    'coco': 'coco_2017_val',
}

classes = {
    'lvis': ['Motorcycle'],
    'objects365': ['SUV'],
    'openimages': ['Person', 'Car'],
    'coco': ['Bicycle', 'Truck'],
}

# vocabulary = 'openimages' # change to 'lvis', 'objects365', 'openimages', or 'coco'
# metadata = MetadataCatalog.get(BUILDIN_METADATA_PATH[vocabulary])
# metadata = type("m", (), {"thing_classes": custom_vocab})
metadata = {"thing_classes": custom_vocab}

# classifier = BUILDIN_CLASSIFIER[vocabulary]
# num_classes = len(metadata.thing_classes)
classifier = get_clip_embeddings(custom_vocab)  
reset_cls_test(predictor.model, classifier, num_cls)

from ultralytics import YOLO
pose_model = YOLO("yolov8n-pose.pt")

def for_an_image(image_path=None):
    im = cv2.imread("/Users/tvidk/Library/CloudStorage/OneDrive-WorcesterPolytechnicInstitute(wpi.edu)/WPI/Education/RBE 549/Project 3/Divam/Code/Output_Results/Scene_2/front/original_images/frame_1610.png")
    # im = cv2.imread("/Users/tvidk/Downloads/image5.png")
    outputs = predictor(im)
    v = Visualizer(im[:, :, ::-1], metadata)
    out = v.draw_instance_predictions(outputs["instances"].to("cpu"))
    cv2.imshow('image', out.get_image()[:, :, ::-1])
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    return 0

# for_an_image()
# exit()
save_path = "/Users/tvidk/Library/CloudStorage/OneDrive-WorcesterPolytechnicInstitute(wpi.edu)/WPI/Education/RBE 549/Project 3/Divam/Code/Output_Results/Scene_3/front/randos"
os.makedirs(save_path, exist_ok=True) 
file = open("/Users/tvidk/Library/CloudStorage/OneDrive-WorcesterPolytechnicInstitute(wpi.edu)/WPI/Education/RBE 549/Project 3/Divam/Code/Output_Results/Scene_3/front/object_locations_2d.txt", "w")
def for_a_video(video_path):
    cap = cv2.VideoCapture(video_path)
    cnt = 0
    while(cap.isOpened()):
        ret, frame = cap.read()
        if ret:
            if cnt % 10 == 0:
            # if cnt > 550 and cnt < 950 and cnt % 10 == 0:
                print(cnt)
                outputs = predictor(frame)
                instances = outputs["instances"].to("cpu")
                v = Visualizer(frame[:, :, ::-1], metadata)
                out = v.draw_instance_predictions(outputs["instances"].to("cpu"))
                img = out.get_image()[:, :, ::-1]
                cv2.imwrite(f"{save_path}/frame_{cnt}.png", img)
                print(f"{save_path}/frame_{cnt}.png")

                pred_classes = instances.pred_classes.tolist()
                boxes        = instances.pred_boxes.tensor.tolist()
                for cls_idx, box in zip(pred_classes, boxes):
                    x1, y1, x2, y2 = box
                    x_center = (x1 + x2) / 2
                    y_center = (y1 + y2) / 2
                    object_name = metadata["thing_classes"][cls_idx]
                    file.writelines(f"Frame {cnt} {object_name} position: {x_center:.3f} {y_center:.3f}\n")
                # cv2.imshow('image', out.get_image()[:, :, ::-1])
                # if cv2.waitKey(1) & 0xFF == ord('q'):
                #     break
            cnt += 1
        else:
            break
    cap.release()
    cv2.destroyAllWindows()
    file.close()
    return 0


# for_a_video("/Users/tvidk/Library/CloudStorage/OneDrive-WorcesterPolytechnicInstitute(wpi.edu)/WPI/Education/RBE 549/Project 3/Divam/P3Data/Sequences/scene8/Undist/2023-03-03_11-40-47-front_undistort.mp4")
# for_a_video("/Users/tvidk/Library/CloudStorage/OneDrive-WorcesterPolytechnicInstitute(wpi.edu)/WPI/Education/RBE 549/Project 3/Divam/P3Data/Sequences/scene2/Undist/2023-03-03_10-31-11-front_undistort.mp4")
# for_a_video("/Users/tvidk/Library/CloudStorage/OneDrive-WorcesterPolytechnicInstitute(wpi.edu)/WPI/Education/RBE 549/Project 3/Divam/P3Data/Sequences/scene5/Undist/2023-02-14_11-56-56-front_undistort.mp4")
for_a_video("/Users/tvidk/Library/CloudStorage/OneDrive-WorcesterPolytechnicInstitute(wpi.edu)/WPI/Education/RBE 549/Project 3/Divam/P3Data/Sequences/scene3/Undist/2023-02-14_11-49-54-front_undistort.mp4")