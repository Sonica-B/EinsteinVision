## PROGRAM TO MAKE A VIDEO FROM IMAGES

import cv2
import os

images_folder_path = "/Users/tvidk/Library/CloudStorage/OneDrive-WorcesterPolytechnicInstitute(wpi.edu)/WPI/Education/RBE 549/Project 3/Divam/Code/Output_Results/Scene_8/front/rendered_outputs"

total_images = len(os.listdir(images_folder_path))


video_path = f"/Users/tvidk/Library/CloudStorage/OneDrive-WorcesterPolytechnicInstitute(wpi.edu)/WPI/Education/RBE 549/Project 3/Divam/Code/Output_Results/Scene_8/front/render_video_scene8.mp4"
size = (1280, 960)
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(video_path, fourcc, 5, size)

for i in range(total_images):
    image_path = f"{images_folder_path}/frame_{i}.png"
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not read image {image_path}")
        continue
    img = cv2.resize(img, (size[0], size[1]))
    out.write(img)
