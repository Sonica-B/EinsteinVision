import cv2
import os
from PIL import Image
from ultralytics import YOLO

def pad_to_aspect_ratio(image, target_size=(384, 640)):
    width, height = image.size
    aspect_ratio = width / height

    if aspect_ratio > 1:
        new_width = target_size[0]
        new_height = int(new_width / aspect_ratio)
    else:
        new_height = target_size[1]
        new_width = int(new_height * aspect_ratio)

    resized_image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)  # Updated line
    padded_image = Image.new("RGB", target_size, (128, 128, 128))
    padded_image.paste(resized_image, ((target_size[0] - new_width) // 2, (target_size[1] - new_height) // 2))

    return padded_image

def process_images_in_folder(folder_path, model_path):
    model = YOLO(model_path)
    for cnt in range(len(os.listdir(folder_path))):
        filename = f'frame_{cnt*10}.png'
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            image_path = os.path.join(folder_path, filename)
            image = Image.open(image_path)
            padded_image = pad_to_aspect_ratio(image)

            # Save the padded image to Colab session storage
            temp_image_path = 'temp_padded_image.jpg'
            padded_image.save(temp_image_path)

            img = cv2.imread(temp_image_path)
            results = model(temp_image_path)[0]

            for result in results:
                bbox = result.boxes.xyxy[0].tolist()
                conf = result.boxes.conf[0].item()
                cls = result.boxes.cls[0].item()
                if conf > 0.5:
                    x1, y1, x2, y2 = map(int, bbox)
                    cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), 2)
                    cv2.putText(img, f'{model.names[int(cls)]} {conf:.2f}', (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
                for kpt in result.keypoints.data[0].tolist():
                    x, y = int(kpt[0]), int(kpt[1])
                    cv2.circle(img, (x, y), radius=3, color=(0, 255, 0), thickness=-1)

            cv2.imshow('iamge', img)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

            # Remove the temporary padded image
            os.remove(temp_image_path)

# Folder path for images to be inferred and model path
folder_path = '/Users/tvidk/Library/CloudStorage/OneDrive-WorcesterPolytechnicInstitute(wpi.edu)/WPI/Education/RBE 549/Project 3/Divam/Code/Output_Results/Scene_8/front/original_images'
model_path = '/Users/tvidk/Library/CloudStorage/OneDrive-WorcesterPolytechnicInstitute(wpi.edu)/WPI/Education/RBE 549/Project 3/Divam/Code/vehicle_pose_best.pt'
process_images_in_folder(folder_path, model_path)