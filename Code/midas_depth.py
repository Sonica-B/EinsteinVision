import os
import cv2
import torch
import numpy as np
from tqdm import tqdm

# pick the best device available
device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

# load MiDaS
model_type = "DPT_Hybrid"
midas = torch.hub.load("intel-isl/MiDaS", model_type)    # :contentReference[oaicite:0]{index=0}
midas.to(device).eval()

# load transforms
midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
transform = midas_transforms.dpt_transform

# input video and output .npy
video_path = "/Users/tvidk/Library/CloudStorage/OneDrive-WorcesterPolytechnicInstitute(wpi.edu)/WPI/Education/RBE 549/Project 3/Divam/P3Data/Sequences/scene5/Undist/2023-02-14_11-56-56-front_undistort.mp4"
scene = 5
output_npy = f"/Users/tvidk/Library/CloudStorage/OneDrive-WorcesterPolytechnicInstitute(wpi.edu)/WPI/Education/RBE 549/Project 3/Divam/Code/Output_Results/Scene_{scene}/midas_depth_front.npy"

cap = cv2.VideoCapture(video_path)                       # :contentReference[oaicite:1]{index=1}
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
depth_maps = []
frame_idx = 0

pbar = tqdm(total=total_frames, desc="Frames")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # only process every 10th frame
    if frame_idx % 10 == 0:
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        input_batch = transform(img_rgb).to(device)

        with torch.no_grad():
            prediction = midas(input_batch)
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=frame.shape[:2],
                mode="bicubic",
                align_corners=False
            ).squeeze()

        depth_maps.append(prediction.cpu().numpy())

    frame_idx += 1
    pbar.update(1)

pbar.close()
cap.release()

depth_maps = np.stack(depth_maps, axis=0)
os.makedirs(os.path.dirname(output_npy), exist_ok=True)
np.save(output_npy, depth_maps)

print(f"Saved {depth_maps.shape[0]} depth maps to {output_npy}")


# Alexix Bragg
# Gavin Hill
# Bryce Peterson
# Cameron Scott
# Adrian Wadhwa

