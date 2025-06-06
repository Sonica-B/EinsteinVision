# RBE/CS 549 Computer Vision Project 3 Einstein Vision

By Divam Trivedi and Shreya Boyane (Group 5)


We have used multiple pretrained and finetuned models and some classical techniques for the project.

It is difficult to provide entire code directories for all the implementations, therefore we provide a basic script for each methodology that will help the user implement it entirely.

We also give a **main.blend** file that renders and saves the rendered image as scene for all sequencs and videos.

| Category                                                                                                                                          | Method   | Description                                                                                                                                                                           | Link                                                                     |
| ------------------------------------------------------------------------------------------------------------------------------------------------- | -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------ |
| Depth                                                                                                                                             | MiDas    | Intel Midas DPT-Hybrid model has been used as it gives raw depth compared to other models that give normalized depths                                                                 | [Link to Repo](https://github.com/isl-org/MiDaS.git)                        |
| Vehicle Pose                                                                                                                                      | YOLO3D   | Uses Yolov5 and ResNest18 to estimate 3D Bounding Box Estimation Using Deep Learning and Geometry                                                                                    | [Link to Repo](https://github.com/ruhyadi/yolo3d-lightning.git)             |
| Human Pose                                                                                                                                        | OSX      | One-Stage 3D Whole-Body Mesh Recovery with Component Aware Transformer                                                                                                                | [Link to Repo](https://github.com/IDEA-Research/OSX.git)                    |
| Lanes<br />Ground Arrow                                                                                                                           | MaskRCNN | Pretrained RCNN model performs instance segmentation.                                                                                                                                 | [Link to Article](https://debuggercafe.com/lane-detection-using-mask-rcnn/) |
| Sedan<br />Truck<br />Pickup Truck<br />SUV<br />Bicycle<br />Traffic Cone<br />Trash Can<br />Stop Signs<br />Traffic Cone<br />Traffic Cylinder | Detic    | Developed by Facebook, detects 20K classes using Image Level Supervision and gives the segmented masks.<br />Used Custom Vocabulary with the mentioned classes to get the detections. | [Link to Repo](https://github.com/facebookresearch/Detic.git)               |

We also faced many issues with the implementations.

Major issue was that the detection model was not able to give poses and the pose model was unable to detect all the vehicles that were present, this led to poor and inaccurate scene quality.

Another major issue was of speed limit signs. We were unable to implement a model capable of accurately depicting the speed and identifying the signage.

Detic allowed detection of various classes with its custom vocabulary but the detection quality was very poor as it was switching between SUV and Pickup_Truck category several times in a video for the same vehicle.

Optical Flow is not able to correctly identify the direction of the vehicle all the time. Especially if there is no movement in vehicles around turnings and corners, it shows that the vehicle is going in opposite direction and vice-versa. This however is a corner case and does not happen all the time.

In one of the scenes, a car goes through a tunnel and results in a lot of false detections mainly due to the reflections of the surface of the walls of tunnel.

In one of the scenes, there is some amount of blur on a few frames due to water on the camera resulting in inaccurate or absence of detections.
