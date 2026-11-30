# Calibration

```
pip install "opencv-python>=4.7,<5" numpy pyrealsense2 ur_rtde
```


Place the aruco tags on the markers by aligining the crosshairs.

Then run the script 

```
python3 calib_anchors.py station --refs refs_ws1.json --out T_base_cam_ws1.json
```


Copy the output lines and past in `perception.launch.py`