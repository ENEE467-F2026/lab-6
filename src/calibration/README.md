# Calibration

```
pip install "opencv-python>=4.7,<5" numpy pyrealsense2 ur_rtde --break-system-packages
```

Place the aruco tags on the markers by aligining the crosshairs.

For groups that have the Robot Arm to the left of the Camera

- REF 1 : (350,350)
- REF 2 : (350,0)
- REF 3 : (175,350)
- REF 4 : (175,0)

For groups that have the Robot Arm to the right of the Camera

- REF 1 : (175,350)
- REF 2 : (175,0)
- REF 3 : (350,350)
- REF 4 : (350,0)

and change `refs_ws1.json` accordingly. ( Talk to the TA )

Then run the script 

```
python3 calib_anchors.py station --refs refs_ws1.json --out T_base_cam_ws1.json
```

Copy the output lines and paste in `perception.launch.py`

