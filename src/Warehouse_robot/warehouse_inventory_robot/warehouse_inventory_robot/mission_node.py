"""
mission_node.py — Student entry point.
"""

import os
import rclpy
import time
from rclpy.node import Node
from rclpy.action import ActionClient

import yaml
import math
from pathlib import Path
from geometry_msgs.msg import PoseStamped

from geometry_msgs.msg import Twist, TwistStamped
from ament_index_python.packages import get_package_share_directory
from irobot_create_msgs.action import Undock
from std_msgs.msg import Empty

from control_msgs.action import FollowJointTrajectory
from trajectory_msgs.msg import JointTrajectoryPoint
from builtin_interfaces.msg import Duration

# TODO: Add any other necessary imports (e.g., for Nav2 actions, or behavior tree libraries).
from nav2_msgs.action import NavigateToPose
import py_trees

# ─────────────────────────────────────────────────────────────────────────────
# WHERE THE MISSION GOES, PER GRADE
#
# Every grade collects the cube from the same source box. They differ only in
# which box it is placed on, and config/shelves.yaml holds all of them.
#
# The grade comes from a ROS parameter rather than being written in here, so it
# cannot silently disagree with the grade the simulation was launched with. Set
# both from one place:
#
#     GRADE=c pixi run mission            # world, odometry, localization
#     GRADE=c pixi run mission-node       # this node
#
# MissionNode logs the grade it is running as, so a mismatch is visible in the
# first line of output rather than showing up as the robot driving to the wrong
# box twenty metres away.
# ─────────────────────────────────────────────────────────────────────────────
import copy

SOURCE_BOX = 'shelf_7_ID11'

DROP_BOX_BY_GRADE = {
    'e': 'shelf_7_ID10',   # target-1, near the start
    'c': 'shelf_7_ID20',   # target-2, across the warehouse
    'a': 'shelf_7_ID20',   # target-2, same as C

}


# Arm Joint Configurations [arm_joint1..6] in radians

SAFE_ARM_POSE  = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
SAFE_ARM_POSE_2  = [0.0, 0.0, 0.0, 0.0, -math.pi/2, 0.0]
PRE_PICK_ARM_POSE  = [0.042, 0.790, 1.310, -0.145, 0.610, 0.085]
PICK_ARM_POSE      = [0.038, 1.215, 1.495, -0.145, 0.345, 0.085]
PRE_PLACE_ARM_POSE = [0.055, 0.920, 1.530, -0.150, 0.365, 0.090]
PLACE_ARM_POSE     = [0.048, 1.340, 1.740, -0.150, 0.140, 0.090]

def load_shelf(name: str) -> PoseStamped:
    for shelf in load_shelves():
        if shelf['name'] == name:
            return shelf['pose']
    known = [s['name'] for s in load_shelves()]
    raise KeyError(f"no box named '{name}' in shelves.yaml; known boxes: {known}")

def load_shelves(priority_first: bool = False) -> list[dict]:
    pkg_share = get_package_share_directory('warehouse_inventory_robot')
    yaml_path = Path(pkg_share) / 'config' / 'shelves.yaml'

    with open(yaml_path, 'r') as f:
        data = yaml.safe_load(f)

    shelves = []
    for shelf in data.get('shelves', []):
        ps = PoseStamped()
        ps.header.frame_id = 'map'
        ps.pose.position.x = float(shelf['pose']['x'])
        ps.pose.position.y = float(shelf['pose']['y'])
        ps.pose.position.z = 0.0
        yaw = float(shelf['pose'].get('yaw', 0.0))
        ps.pose.orientation.z = math.sin(yaw / 2.0)
        ps.pose.orientation.w = math.cos(yaw / 2.0)
        shelves.append({
            'name':      shelf['name'],
            'marker_id': int(shelf['marker_id']),
            'priority':  shelf.get('priority', 'normal'),
            'pose':      ps,
        })

    if priority_first:
        shelves.sort(key=lambda s: 0 if s['priority'] == 'high' else 1)

    return shelves

def load_home_base() -> PoseStamped:
    pkg_share = get_package_share_directory('warehouse_inventory_robot')
    yaml_path = Path(pkg_share) / 'config' / 'shelves.yaml'

    with open(yaml_path, 'r') as f:
        data = yaml.safe_load(f)

    hb = data['home_base']
    ps = PoseStamped()
    ps.header.frame_id = 'map'
    ps.pose.position.x = float(hb['pose']['x'])
    ps.pose.position.y = float(hb['pose']['y'])
    yaw = float(hb['pose'].get('yaw', 0.0))
    ps.pose.orientation.z = math.sin(yaw / 2.0)
    ps.pose.orientation.w = math.cos(yaw / 2.0)
    return ps

class MissionNode(Node):

    def __init__(self):
        super().__init__('mission_node')

        # Which grade this run is for. Read from the GRADE environment
        # variable, so one spelling works whether you go through
        # `GRADE=c pixi run mission-node` or call ros2 run yourself inside a
        # pixi shell. An explicit -p grade:=c overrides it. Use the same value
        # you launched the simulation with.
        self.declare_parameter('grade', os.environ.get('GRADE', 'e'))
        self.grade = str(self.get_parameter('grade').value).strip().lower()
        if self.grade not in DROP_BOX_BY_GRADE:
            self.get_logger().warn(
                f"Unknown grade '{self.grade}'; falling back to 'e'. "
                f"Valid grades: {sorted(DROP_BOX_BY_GRADE)}")
            self.grade = 'e'

        self.source_box = SOURCE_BOX
        self.drop_box = DROP_BOX_BY_GRADE[self.grade]

        self.get_logger().info(
            f"Mission node started for grade '{self.grade}'. "
            f'Collect from {self.source_box}, place on {self.drop_box}.')

        self._attach_pub = self.create_publisher(Empty, '/vacuum_gripper/attach', 10)
        self._detach_pub = self.create_publisher(Empty, '/vacuum_gripper/detach', 10)
        self._undock_client = ActionClient(self, Undock, '/undock')
        self._arm_client = ActionClient(
            self, 
            FollowJointTrajectory, 
            '/lite6_traj_controller/follow_joint_trajectory'
        )

        # TODO: Define other necessary subscribers, publishers, and action clients (e.g., for navigation with Nav2).
        self._nav_client = ActionClient(self, NavigateToPose, '/navigate_to_pose')

    def undock_robot(self):
        # TODO: Implement undocking logic using the Undock action client (self._undock_client).
        #       Return True once the base is undocked, False if it refused.

        self.get_logger().info('Attempting to undock the robot...')
        if not self._undock_client.wait_for_server(timeout_sec=120.0):
            self.get_logger().error('Undock client took too long to respond.')
            return False

        goal_msg = Undock.Goal()
        send_goal_future = self._undock_client.send_goal_async(goal_msg)
        rclpy.spin_until_future_complete(self, send_goal_future, timeout_sec=15.0)

        if not send_goal_future.done():
            self.get_logger().error('Undock goal was never acknowledged!')
            return False


        goal_handle = send_goal_future.result()
        if not goal_handle.accepted:
            self.get_logger().error('Undock goal was rejected!')
            return False


        result_future = goal_handle.get_result_async()
        # rclpy.spin_until_future_complete(self, result_future, timeout_sec=180.0)
        rclpy.spin_until_future_complete(self, result_future)
        if not result_future.done():
            self.get_logger().error('Undock did not finish in time!')
            return False


        status = result_future.result().status
        if status != 4:
            self.get_logger().error(f'Undock failed with status code: {status}')
            return False

        self.get_logger().info('Undock succeeded.')

        # Wait until the base finishes its 180-degree rotation (angular vel settles to zero)
        start_wait = time.time()
        # Give it a 3-second grace period to start the turn
        time.sleep(3.0)
        while time.time() - start_wait < 30.0:
            rclpy.spin_once(self, timeout_sec=0.2)
            time.sleep(0.5)

        self.get_logger().info('Robot undocked successfully. (with a little nap)')

        return True

    def go_to_pose(self, pose_stamped):
        self.get_logger().info('Navigating to pose...')
        pose_stamped.header.stamp = self.get_clock().now().to_msg()
        self.get_logger().info(f"Navigating to x: {pose_stamped.pose.position.x}, y: {pose_stamped.pose.position.y}")
        # TODO: Implement navigation to the given pose using Nav2's NavigateToPose action.
        #       Return True once the robot has arrived, False if it did not. Callers
        #       read the return value as "did this work", so falling off the end and
        #       returning None counts as failure.

        if not self._nav_client.wait_for_server(timeout_sec=120.0):
            self.get_logger().error(
                'Navigation action server /navigate_to_pose '
                'never appeared. Is the navigation server active? Check with: '
                'ros2 action list')

            return False

        goal_msg = NavigateToPose.Goal()
        goal_msg.pose = pose_stamped


        # Every wait below is bounded, so a misbehaving controller will show an
        # error instead of an indefinite hang with no output.

        send_goal_future = self._nav_client.send_goal_async(goal_msg)
        rclpy.spin_until_future_complete(self, send_goal_future, timeout_sec=15.0)

        if not send_goal_future.done():
            self.get_logger().error('Navigation goal was never acknowledged!')
            return False

        goal_handle = send_goal_future.result()
        if not goal_handle.accepted:
            self.get_logger().error('Navigation goal was rejected!')
            return False

        result_future = goal_handle.get_result_async()
        # rclpy.spin_until_future_complete(self, result_future, timeout_sec=180.0)

        rclpy.spin_until_future_complete(self, result_future)

        if not result_future.done():
            self.get_logger().error('Navigation did not finish in time!')
            return False

        status = result_future.result().status
        if status != 4:
            self.get_logger().error(f'Navigation failed with status code: {status}')
            return False

        self.get_logger().info('Navigation succeeded.')

        return True


    def toggle_vacuum(self, enable=True):
        self.get_logger().info(f"{'Engaging' if enable else 'Releasing'} vacuum gripper...")
        state = "ENGAGING" if enable else "RELEASING"
        self.get_logger().info(f'{state} vacuum gripper...')
        (self._attach_pub if enable else self._detach_pub).publish(Empty())
        time.sleep(1.5)
        # added return statement for consistency with other actions
        self.get_logger().info(f'Vacuum gripper {"engaged" if enable else "released"}.')
        return True


    def move_arm_to_joint_angles(self, angles, duration_sec=4):

        """Generic helper function to send the arm to any 6-DOF joint configuration."""

        self.get_logger().info('Attempting to move arm to joint angles...')
        if not self._arm_client.wait_for_server(timeout_sec=120.0):
            self.get_logger().error(
                'Arm action server /lite6_traj_controller/follow_joint_trajectory '
                'never appeared. Is lite6_traj_controller active? Check with: '
                'ros2 control list_controllers')
            return False

        goal_msg = FollowJointTrajectory.Goal()
        goal_msg.trajectory.joint_names = [
            'arm_joint1', 'arm_joint2', 'arm_joint3', 
            'arm_joint4', 'arm_joint5', 'arm_joint6'
        ]

        point = JointTrajectoryPoint()
        point.positions = angles 
        point.time_from_start = Duration(sec=duration_sec, nanosec=0)
        goal_msg.trajectory.points.append(point)

        # Every wait below is bounded, so a misbehaving controller will show an
        # error instead of an indefinite hang with no output.

        send_goal_future = self._arm_client.send_goal_async(goal_msg)
        rclpy.spin_until_future_complete(self, send_goal_future, timeout_sec=15.0)
        if not send_goal_future.done():
            self.get_logger().error('Arm trajectory goal was never acknowledged!')
            return False

        goal_handle = send_goal_future.result()
        if not goal_handle.accepted:
            self.get_logger().error('Arm trajectory goal was rejected!')
            return False

        result_future = goal_handle.get_result_async()

        # rclpy.spin_until_future_complete(self, result_future, timeout_sec=180.0)

        rclpy.spin_until_future_complete(self, result_future)

        if not result_future.done():
            self.get_logger().error('Arm trajectory did not finish in time!')
            return False

        self.get_logger().info('Arm trajectory completed successfully!')
        return True

    # =========================================================================
    # THE MAIN MISSION SEQUENCE
    # =========================================================================

    def run_mission(self):
        self.get_logger().info('Starting mission.')
        rclpy.spin_once(self, timeout_sec=2.0)

        # Ensure gripper starts in a known-detached state
        time.sleep(1.0)  # allow ROS->bridge->gz discovery to complete across all hops
        self._detach_pub.publish(Empty())
        time.sleep(1.0)
        self._detach_pub.publish(Empty()) # do twice since that is what it said in relocate_robot.py
        time.sleep(1.0)

        # Load waypoints. Which box the cube is placed on depends on the grade,
        # so both boxes are looked up BY NAME through the constants at the top
        # of this file rather than by their position in shelves.yaml. Indexing
        # into the list instead would tie the mission to the order of that file
        # and quietly send the robot to the wrong box when it changed.
        home_base = load_home_base()
        pick_pose = load_shelf(self.source_box)
        drop_pose = load_shelf(self.drop_box)

        # TODO: Implement the mission logic (either State Machine or Behavior Tree).
        # behaviour tree
        root = self.create_mission_tree()
        behaviour_tree = py_trees.trees.BehaviourTree(root)
        behaviour_tree.setup(timeout=15)

        try:
            while rclpy.ok():
                behaviour_tree.tick()
                if root.status == py_trees.common.Status.SUCCESS:
                    self.get_logger().info("Mission completed successfully!")
                    break
                elif root.status == py_trees.common.Status.FAILURE:
                    self.get_logger().error("Mission failed!")
                    break
                time.sleep(0.1)

        except KeyboardInterrupt:
            self.get_logger().info("Mission interrupted.")

    def create_mission_tree(self):
        # Create the root of the behavior tree
        root = py_trees.composites.Sequence(name="Mission Sequence", memory=True)
        # Add behaviors to the sequence
        root.add_child(CustomBehaviorTree("Stow arm for undock", self.move_arm_to_joint_angles, SAFE_ARM_POSE_2))
        root.add_child(CustomBehaviorTree("Undock robot", self.undock_robot))
        root.add_child(CustomBehaviorTree("Move arm to safe pose", self.move_arm_to_joint_angles, SAFE_ARM_POSE))
        root.add_child(CustomBehaviorTree("Drive to source box", self.go_to_pose, load_shelf(self.source_box)))
        root.add_child(CustomBehaviorTree("Move arm to pre-pick up pose", self.move_arm_to_joint_angles, PRE_PICK_ARM_POSE))
        root.add_child(CustomBehaviorTree("Move arm to pick up pose", self.move_arm_to_joint_angles, PICK_ARM_POSE))
        root.add_child(CustomBehaviorTree("Toggle vacuum", self.toggle_vacuum, True))
        root.add_child(CustomBehaviorTree("Move arm to pre-pick up pose", self.move_arm_to_joint_angles, PRE_PICK_ARM_POSE))
        root.add_child(CustomBehaviorTree("Move arm to safe pose", self.move_arm_to_joint_angles, SAFE_ARM_POSE))
        root.add_child(CustomBehaviorTree("Go to target box", self.go_to_pose, load_shelf(self.drop_box)))
        root.add_child(CustomBehaviorTree("Move arm to pre-drop up pose", self.move_arm_to_joint_angles, PRE_PLACE_ARM_POSE))
        root.add_child(CustomBehaviorTree("Move arm to drop pose", self.move_arm_to_joint_angles, PLACE_ARM_POSE))
        root.add_child(CustomBehaviorTree("Release vacuum", self.toggle_vacuum, False))
        return root

class CustomBehaviorTree(py_trees.behaviour.Behaviour):
    def __init__(self, name: str, action, *args, **kwargs):
        super().__init__(name)
        self.action = action
        self.args = args
        self.kwargs = kwargs

    def update(self) -> py_trees.common.Status:
        """
        Minimal update implementation.
        When is this called?
          Every time your behaviour is ticked.
        What to do here?
          - Triggering, checking, monitoring. Anything...but do not block!
          - Set a feedback message
          - return a py_trees.common.Status.[RUNNING, SUCCESS, FAILURE]
        """

        success = self.action(*self.args, **self.kwargs)
        if success:
            self.feedback_message = "Action succeeded!"
            return py_trees.common.Status.SUCCESS
        else:
            self.feedback_message = "Action failed!"
            return py_trees.common.Status.FAILURE


def main(args=None):
    rclpy.init(args=args)
    node = MissionNode()

    try:
        node.run_mission()
    except KeyboardInterrupt:
        node.get_logger().info("Mission interrupted by user.")
    except Exception as e:
        node.get_logger().fatal(f"Mission failed: {str(e)}")
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main() 
