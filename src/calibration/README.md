# Calibration

```
pip install "opencv-python>=4.7,<5" numpy pyrealsense2 ur_rtde --break-system-packages
```

## Robot Arm to the left of the Camera

Place the marker corsshairs in the following positions

- REF 1 : (350,350)
- REF 2 : (350,0)
- REF 3 : (175,350)
- REF 4 : (175,0)

Then run the script 

```
python3 calib_anchors.py station --refs refs_ws1_left.json --out T_base_cam_ws1.json
```

Copy the output lines and paste in `perception.launch.py`


## Robot Arm to the right of the Camera

Place the marker corsshairs in the following positions

- REF 1 : (175,350)
- REF 2 : (175,0)
- REF 3 : (350,350)
- REF 4 : (350,0)

Then run the script 

```
python3 calib_anchors.py station --refs refs_ws1_right.json --out T_base_cam_ws1.json
```

Copy the output lines and paste in `perception.launch.py`