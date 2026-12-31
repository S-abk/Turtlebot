# TurtleBot 4 Gesture Control

Drive a TurtleBot 4 with hand gestures. A ROS 2 node reads a webcam, classifies the hand gesture with MediaPipe, and publishes velocity commands on `/cmd_vel`.

Built and tested on a physical TurtleBot 4 with ROS 2 Humble. The project report is in [Turtlebot_Hand.pdf](Turtlebot_Hand.pdf).

## How it works

```
Webcam -> OpenCV frame -> MediaPipe Gesture Recognizer -> gesture label -> Twist on /cmd_vel -> TurtleBot 4
```

| Gesture | Command | Velocity published |
|---|---|---|
| Open palm, or no recognized gesture | Stop | linear 0.0 m/s, angular 0.0 rad/s |
| Closed fist | Forward | linear 0.2 m/s |
| Pointing up | Turn left | angular 0.5 rad/s |
| Victory (two fingers) | Turn right | angular -0.5 rad/s |

The camera is the webcam on the PC running the node (device 0), not the robot's camera.

## Requirements

- A TurtleBot 4 set up on your network, and a PC that can see its ROS 2 topics
- Ubuntu 22.04 with ROS 2 Humble on the PC
- Python 3.10 (the Ubuntu 22.04 default)
- A webcam
- MediaPipe 0.10.x. The scripts use `mp.solutions`, which MediaPipe 1.x no longer includes

## Setup

1. Clone the repository.

   ```bash
   git clone https://github.com/S-abk/Turtlebot.git
   cd Turtlebot
   ```

2. Create a virtual environment that can still see the ROS 2 Python packages.

   ```bash
   sudo apt install python3-venv
   python3 -m venv --system-site-packages venv
   source venv/bin/activate
   ```

3. Install MediaPipe. This also installs OpenCV.

   ```bash
   pip install "mediapipe==0.10.18"
   ```

4. Source ROS 2 in the same terminal.

   ```bash
   source /opt/ros/humble/setup.bash
   ```

5. Check that the PC can see the robot. Use the same `ROS_DOMAIN_ID` as the robot.

   ```bash
   ros2 topic list | grep cmd_vel
   ```

The model files `gesture_recognizer.task` and `hand_landmarker.task` are MediaPipe's pre-trained models and are already in the repository. The scripts load them by relative path, so run everything from the repository root.

## Run

1. Test the camera and gesture recognition without moving the robot. Detected gestures print in the terminal. Press `q` in the video window to quit.

   ```bash
   python3 gesture_test.py
   ```

2. Put the robot on the floor with clear space around it, then start the node.

   ```bash
   python3 gesture_node.py
   ```

3. Hold a gesture in front of the webcam. Show an open palm to stop. Press `q` in the video window to quit.

To check the commands without a robot, run `ros2 topic echo /cmd_vel` in a second terminal.

If your robot uses a namespace, remap the topic:

```bash
python3 gesture_node.py --ros-args -r /cmd_vel:=/<namespace>/cmd_vel
```

## Files

| File | Purpose |
|---|---|
| `gesture_node.py` | ROS 2 node: gesture recognition and `/cmd_vel` publishing |
| `gesture_test.py` | Gesture recognition with hand landmarks drawn, no ROS |
| `Hand_landmarker.py` | Hand landmark display only |
| `gesture_recognizer.task`, `hand_landmarker.task` | MediaPipe pre-trained models |
| `Turtlebot_Hand.pdf` | Project report |
| `setup.py` | Unfinished ROS 2 package scaffold (see below) |

## Known limitations

- `setup.py` is not usable yet. It refers to a `package.xml`, a launch file and a `main()` entry point that are not in the repository, so `colcon build` will not work. Run the node as a script as shown above.
- Gesture labels: `gesture_node.py` compares lower-case names such as `closed_fist`, while the bundled model returns `Closed_Fist`, `Open_Palm`, `Pointing_Up`, `Victory` and `None`. If the terminal prints a gesture but nothing appears on `/cmd_vel`, change the label line to `gesture_label = result.gestures[0][0].category_name.lower()`.
- The node sends a command only when a hand is in view. It sends no stop command when your hand leaves the frame or when you quit, so keep clear space around the robot.
- Recognition needs good, even indoor lighting and a hand held still and in frame. The report notes misclassifications in poor lighting and with fast gestures.
- Frame timestamps come from the camera driver. If MediaPipe reports that timestamps must increase, replace the timestamp in the script with `time.monotonic()` in milliseconds.
- Only four gestures are mapped. There is no reverse.
- No license file yet.
