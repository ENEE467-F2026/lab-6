#!/usr/bin/env python3
"""
ROS 2 node that requests a detected object's pose through the GetTargetObjPose
action and moves the UR3e arm to a standoff pose above it with MoveIt. Arm only;
the Hand-E gripper is not used in this part.

Usage:
    ros2 run ur3e_hande_moveit_py move_to_obj_pose

Authors: Clinton Enwerem, Akila Karunanayake
Developed for the course ENEE467: Robotics Project Laboratory, University of Maryland, College Park, MD.
"""

import time

import rclpy
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.node import Node

from geometry_msgs.msg import Point
from ur3e_hande_planning_interfaces.action import GetTargetObjPose
from pymoveit2 import MoveIt2
from pymoveit2.robots import ur as robot

import math
from ur3e_hande_planning_interfaces.msg import ObjectMetaData


STANDOFF_Z = 0.10  # meters above the detected object

SETTLE_TIME = 1.5  # letting ROS discovery finish before publishing
STARTUP_TIMEOUT = 10.0 
IK_ATTEMPTS = 20 

# Tooltip points straight down (change if need different orientation)
TOOL_DOWN_QUAT_XYZW = [1.0, 0.0, 0.0, 0.0] 
OBJECT_PADDING = 0.01

# Position limits
JOINT_LIMITS = {
    "shoulder_pan_joint": 2 * math.pi,
    "shoulder_lift_joint": 2 * math.pi,
    "elbow_joint": math.pi,
    "wrist_1_joint": 2 * math.pi,
    "wrist_2_joint": 2 * math.pi,
    "wrist_3_joint": 2 * math.pi,
}

def nearest_equivalent(angle:float, current:float, limit: float)->float:
    # Fix for treating angle and angle+2*pi as different goals
    candidates = [angle + 2 * math.pi * k for k in range(-2, 3)]
    candidates = [c for c in candidates if abs(c) <= limit + 1e-6] or [angle]
    return min(candidates, key=lambda c: abs(c - current))


class MoveToObjPose(Node):
    def __init__(self):
        super().__init__("move_to_obj_pose")

        # These are defaults should be overridden for your setup
        self.declare_parameter("target_x", 0.28)
        self.declare_parameter("target_y", 0.50)
        self.declare_parameter("target_z", 0.05)
        self.declare_parameter("target_height", 0.12)
        self.declare_parameter("target_obj_bounds", [0.20, 0.33, 0.0, 0.0])

        # Fallback x,y,z size ,if measured size not available from /object_metadata
        self.declare_parameter("object_box_size", [0.10, 0.10, 0.10])

        # tool 
        self.declare_parameter("tool_length",0.05)
        self.declare_parameter("tool_radius",0.04)

        self._cb_group = ReentrantCallbackGroup()

        self.moveit2 = MoveIt2(
            node=self,
            joint_names=robot.joint_names(),
            base_link_name=robot.base_link_name(),
            end_effector_name=robot.end_effector_name(),
            group_name=robot.MOVE_GROUP_ARM,
            callback_group=self._cb_group,
        )
        self.moveit2.max_velocity = 0.2
        self.moveit2.max_acceleration = 0.2

        self._action_client = ActionClient(
            self, GetTargetObjPose, "get_target_obj_pose", callback_group=self._cb_group
        )


        # self._start_timer = self.create_timer(
        #     1.5, self._request_pose, callback_group=self._cb_group
        # )
        
        # Saving detected objects for collision boxes matching
        self._detections = {}
        self.create_subscription(
            ObjectMetaData, 
            "/object_metadata",
            lambda msg: self._detections.__setitem__(msg.id, msg),
            10,
            callback_group = self._cb_group,
        )

    def run(self) -> bool:
        """Request object pose, then plan and execute arm motion. 
        """

        # Wait for the arm state , and for at least SETTLE_TIME so move_group discovers hte planning scene publishers. 
        start = time.monotonic()
        while self.moveit2.joint_state is None or time.monotonic() - start < SETTLE_TIME:
            if time.monotonic() - start > STARTUP_TIMEOUT:
                self.get_logger().error(
                    "No /joint_states received. Is the UR3e driver running?"
                )
                return False
            rclpy.spin_once(self, timeout_sec=0.1)

        # Add the mounting table to the planning scene before any planning. The stock
        # ur_moveit_config loads only the bare UR3e description, so the table from
        # ur3e_hande_description is absent on hardware; re-add it as a collision box
        # (dims/pose mirror table.urdf.xacro: 1.5x1.5x0.15 m at xyz 0 0.5 -0.095 in
        # base_link).
        self._add_support_surface()

        # to model what is mounted on the flange
        #self._add_tool()

        goal = GetTargetObjPose.Goal()
        goal.target_position = Point(
            x=self.get_parameter("target_x").value,
            y=self.get_parameter("target_y").value,
            z=self.get_parameter("target_z").value,
        )
        goal.target_height = float(self.get_parameter("target_height").value)
        goal.target_obj_bounds = [
            float(b) for b in self.get_parameter("target_obj_bounds").value
        ]

        self.get_logger().info("Requesting object pose...")

        if not self._action_client.wait_for_server(timeout_sec = STARTUP_TIMEOUT):
            self.get_logger().error(
                "Action server /get_target_obj_pose is not available. "
                "Is perception.launch.py running?"
            )
            return False

        goal_future = self._action_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, goal_future)
        goal_handle = goal_future.result()
        if not goal_handle.accepted: 
            self.get_logger().error("Goal rejected by the object pose server.")
            return False
        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)
        return self._move_to_standoff(result_future.result().result)


    def _add_support_surface(self):
        """Add the mounting table as a collision box and attach it to the base.

        Geometry/pose mirror ur3e_hande_description/urdf/table.urdf.xacro so the
        bare-hardware planning scene (stock ur_moveit_config) is aware of the bench.
        The box is attached to base_link with the base links as touch_links: the base
        is allowed to rest on the table (otherwise MoveIt reports the start state in
        collision and silently refuses to plan), while the forearm/wrist are still
        planned collision-free above it.
        """
        try:
            self.moveit2.add_collision_box(
                id="support_surface",
                size=(1.5, 1.5, 0.15),
                position=(0.0, 0.5, -0.095),
                quat_xyzw=(0.0, 0.0, 0.0, 1.0),
                frame_id=robot.base_link_name(),
            )
            time.sleep(0.5)  # let the planning scene register the world object first
            # Allow base contact only (touch_links); other links still avoid the table.
            self.moveit2.attach_collision_object(
                id="support_surface",
                link_name=robot.base_link_name(),
                touch_links=["base", "base_link", "base_link_inertia"],
            )
            time.sleep(0.3)
            self.get_logger().info("Added 'support_surface' (table); base contact allowed.")
        except Exception as e:
            self.get_logger().warn(f"Could not add support surface to planning scene: {e}")

    def _add_tool(self)->None:
        "For attachemnt on the flange"
        length = float(self.get_parameter("tool_length").value)
        radius = float(self.get_parameter("tool_radius").value)
        if length <= 0.0:
            return
        tool_link = robot.end_effector_name()
        self.moveit2.add_collision_cylinder(
            id="flange_tool",
            height=length,
            radius=radius,
            position=(0.0, 0.0, length / 2.0),  # sticks out along the tool axis
            quat_xyzw=(0.0, 0.0, 0.0, 1.0),
            frame_id=tool_link,
        )
        time.sleep(0.5)  # let the planning scene register the world object first
        self.moveit2.attach_collision_object(
            id="flange_tool",
            link_name=tool_link,
            touch_links=[tool_link, "flange", "wrist_3_link"],
        )
        time.sleep(0.3)
        self.get_logger().info(
            f"Attached 'flange_tool' cylinder ({length:.2f} m long, radius {radius:.2f} m) to {tool_link}."
        )

    def _add_target_object(self, target)->None:
        """Add the detected object to the planning scene as a collision box 
            without it Moveit will plan through the objects
        """
        p = target.pose.position
        # Size: the detection nearest the returned pose (its x, y, z extents in
        # base_link) plus padding; the fallback parameter if there is none.
        size = [float(v) for v in self.get_parameter("object_box_size").value]
        source = "fallback object_box_size"
        nearest = min(
            self._detections.values(),
            key=lambda d: math.dist(d.centroid, (p.x, p.y, p.z)),
            default=None,
        )
        if nearest is not None and math.dist(nearest.centroid, (p.x, p.y, p.z)) < 0.03:
            size = [float(d) + 2.0 * OBJECT_PADDING for d in nearest.dimensions]
            source = f"measured size + {OBJECT_PADDING} m padding"
        self.moveit2.add_collision_box(
            id="target_object",
            size=tuple(size),
            position=(p.x, p.y, p.z),
            quat_xyzw=(0.0, 0.0, 0.0, 1.0),
            frame_id=robot.base_link_name(),
        )
        time.sleep(0.5)  # let the planning scene register it before IK/planning
        self.get_logger().info(
            f"Added 'target_object' box {[round(v, 3) for v in size]} ({source}) "
            f"at ({p.x:.3f}, {p.y:.3f}, {p.z:.3f})."
        )

    def _move_to_standoff(self, result)->bool:

        """Plan and execute the arm motion for a GetTargetObjPose result."""

        ####################################################################
        # TODO (Exercise 2b): Guard against a failed detection.
        # If result.target_obj_found is 0, log an error with
        # self.get_logger().error(...) and return without planning.
        ####################################################################





        target = result.target_obj_pose
        x = target.pose.position.x
        y = target.pose.position.y
        

        ####################################################################
        # TODO (Exercise 2a): Add a vertical standoff above the object so the
        # tool stops above it instead of colliding with it. Set z to the
        # detected z plus STANDOFF_Z.
        ####################################################################
        z = target.pose.position.z  # <--- MODIFY (add the standoff)

        quat_xyzw = TOOL_DOWN_QUAT_XYZW 

        self.get_logger().info(
            f"Moving arm to standoff above object at ({x:.3f}, {y:.3f}, {z:.3f})"
        )

        self._add_target_object(target)

        current_state = self.moveit2.joint_state
        current = dict(zip(current_state.name, current_state.position))
        trajectory = None
        joint_goal = None
        for _ in range(IK_ATTEMPTS):
            ik_solution = self.moveit2.compute_ik([x,y,z], quat_xyzw)
            if ik_solution is None:
                continue

            ik_positions = dict(zip(ik_solution.name,ik_solution.position))

            joint_goal = [
                nearest_equivalent(ik_positions[name],current[name],JOINT_LIMITS[name])
                for name in robot.joint_names()
            ]

            trajectory = self.moveit2.plan(joint_positions=joint_goal)
            if trajectory is not None:
                break

        if trajectory is None:
            self.get_logger().error(
                f"No collision-free IK solution and plan for the standoff pose in "
                f"{IK_ATTEMPTS} attempts; arm not moved." 
            )
            return False

        self.get_logger().info(f"Joint goal: {[round(q, 3) for q in joint_goal]}")
        self.moveit2.execute(trajectory)
        if not self.moveit2.wait_until_executed():
            self.get_logger().error("Execution failed; standoff pose not reached.")
            return False
        self.get_logger().info("Reached standoff pose.")
        return True
        

    # def _request_pose(self):
    #     self._start_timer.cancel()

    #     # Add the mounting table to the planning scene before any planning. The stock
    #     # ur_moveit_config loads only the bare UR3e description, so the table from
    #     # ur3e_hande_description is absent on hardware; re-add it as a collision box
    #     # (dims/pose mirror table.urdf.xacro: 1.5x1.5x0.15 m at xyz 0 0.5 -0.095 in
    #     # base_link).
    #     self._add_support_surface()

    #     goal = GetTargetObjPose.Goal()
    #     goal.target_position = Point(
    #         x=self.get_parameter("target_x").value,
    #         y=self.get_parameter("target_y").value,
    #         z=self.get_parameter("target_z").value,
    #     )
    #     goal.target_height = float(self.get_parameter("target_height").value)
    #     goal.target_obj_bounds = [
    #         float(b) for b in self.get_parameter("target_obj_bounds").value
    #     ]

    #     self.get_logger().info("Requesting object pose...")
    #     self._action_client.wait_for_server()
    #     future = self._action_client.send_goal_async(goal)
    #     future.add_done_callback(self._goal_response)

    # def _goal_response(self, future):
    #     goal_handle = future.result()
    #     if not goal_handle.accepted:
    #         self.get_logger().error("Goal rejected by the object pose server.")
    #         return
    #     goal_handle.get_result_async().add_done_callback(self._result_cb)

    # def _result_cb(self, future):
    #     result = future.result().result

    #     ####################################################################
    #     # TODO (Exercise 2b): Guard against a failed detection.
    #     # If result.target_obj_found is 0, log an error with
    #     # self.get_logger().error(...) and return without planning.
    #     ####################################################################

    #     target = result.target_obj_pose
    #     x = target.pose.position.x
    #     y = target.pose.position.y

    #     ####################################################################
    #     # TODO (Exercise 2a): Add a vertical standoff above the object so the
    #     # tool stops above it instead of colliding with it. Set z to the
    #     # detected z plus STANDOFF_Z.
    #     ####################################################################
    #     z = target.pose.position.z  # <--- MODIFY (add the standoff)

    #     quat = target.pose.orientation
    #     quat_xyzw = [quat.x, quat.y, quat.z, quat.w]

    #     self.get_logger().info(
    #         f"Moving arm to standoff above object at ({x:.3f}, {y:.3f}, {z:.3f})"
    #     )
    #     q = self.moveit2.compute_ik([x, y, z], quat_xyzw)
    #     if q is None:
    #         self.get_logger().error("IK failed for the standoff pose; aborting move.")
    #         return
    #     self.moveit2.move_to_configuration(list(q))
    #     self.moveit2.wait_until_executed()
    #     self.get_logger().info("Reached standoff pose.")


def main(args=None):
    rclpy.init(args=args)
    node = MoveToObjPose()
    try:
        node.run()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()
