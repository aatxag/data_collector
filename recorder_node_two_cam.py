#!/usr/bin/env python3
"""
Demo recorder v3 — two cameras, timer-driven, with EE pose.

Changes vs v2:
  - Records EE pose (position + orientation) from /franka_robot_state_broadcaster/current_pose
  - Captures grasp_pose when gripper closes (saved as grasp_pose.json)
  - Detects duplicate camera frames (same timestamp reused across ticks)
  - Saves all signals with their actual timestamps for post-hoc auditing
  - Stores both joints AND EE pose so the converter can choose representation
"""

import json
import threading
from collections import deque
from pathlib import Path
from typing import Any, Optional, Tuple

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from franka_msgs.msg import FrankaRobotState
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
)
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Int8
from std_srvs.srv import Trigger


def stamp_to_sec(stamp_msg) -> float:
    return float(stamp_msg.sec) + float(stamp_msg.nanosec) * 1e-9


def pose_msg_to_array(pose) -> np.ndarray:
    """Convert geometry_msgs/Pose to [x, y, z, qx, qy, qz, qw]."""
    p = pose.position
    o = pose.orientation
    return np.array([p.x, p.y, p.z, o.x, o.y, o.z, o.w], dtype=np.float64)


class DemoRecorderNode(Node):
    def __init__(self):
        super().__init__("recorder_node")

        # ── Parameters ──────────────────────────────────────────────
        self.declare_parameter("output_base_dir", "~/dit_demos")
        self.declare_parameter("task_name", "pick_demo")
        self.declare_parameter("record_hz", 10.0)
        self.declare_parameter("image_width", 256)
        self.declare_parameter("image_height", 256)
        self.declare_parameter("jpeg_quality", 95)
        self.declare_parameter("max_cam_dt", 0.08)  # Cambiado de 0.04 a 0.08
        self.declare_parameter("max_arm_dt", 0.05)  # Cambiado de 0.04 a 0.05
        self.declare_parameter("max_pose_dt", 0.05) # Cambiado de 0.04 a 0.05
        self.declare_parameter("max_gripper_dt", 0.10)
        self.declare_parameter("buffer_keep_sec", 0.7)

        base_path = Path(self.get_parameter("output_base_dir").value).expanduser()
        self.output_dir = base_path / self.get_parameter("task_name").value
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.record_hz = self.get_parameter("record_hz").value
        self.img_w = self.get_parameter("image_width").value
        self.img_h = self.get_parameter("image_height").value
        self.max_cam_dt = self.get_parameter("max_cam_dt").value
        self.max_arm_dt = self.get_parameter("max_arm_dt").value
        self.max_pose_dt = self.get_parameter("max_pose_dt").value
        self.max_gripper_dt = self.get_parameter("max_gripper_dt").value
        self.buffer_keep_sec = self.get_parameter("buffer_keep_sec").value

        self.bridge = CvBridge()
        self.lock = threading.Lock()

        self.recording = False
        self.episode_idx = self._next_episode_idx()
        self.gripper_cmd_latched = 1  # +1 open, -1 close

        # ── Sensor buffers (filled by callbacks at sensor rate) ─────
        self.wrist_color_buf: deque = deque(maxlen=120)
        self.wrist_depth_buf: deque = deque(maxlen=120)
        self.ext_color_buf: deque = deque(maxlen=120)
        self.arm_buf: deque = deque(maxlen=2000)
        self.pose_buf: deque = deque(maxlen=2000)
        self.gripper_buf: deque = deque(maxlen=2000)

        # Track last camera timestamps to detect duplicates
        self._last_cam0_ts: Optional[float] = None
        self._last_cam1_ts: Optional[float] = None
        self._dup_cam0_count = 0
        self._dup_cam1_count = 0

        # Grasp pose capture
        self._prev_gripper_cmd = 1  # track transitions
        self._grasp_poses: list = []  # list of dicts with pose + timestamp

        # Episode data
        self._reset_episode_buffers()

        # ── Subscribers ─────────────────────────────────────────────
        qos_be = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self.create_subscription(
            Image, "/camera/camera_wrist/color/image_raw",
            self._cb_wrist_color, qos_be,
        )
        self.declare_parameter(
            "wrist_depth_topic",
            "/camera/camera_wrist/aligned_depth_to_color/image_raw",
        )
        self.create_subscription(
            Image,
            self.get_parameter("wrist_depth_topic").value,
            self._cb_wrist_depth, qos_be,
        )
        self.create_subscription(
            Image, "/camera/camera_ext/color/image_raw",
            self._cb_ext_color, qos_be,
        )
        self.create_subscription(
            FrankaRobotState,
            "/franka_robot_state_broadcaster/robot_state",
            self._cb_joint, qos_be,
        )
        self.create_subscription(
            PoseStamped,
            "/franka_robot_state_broadcaster/current_pose",
            self._cb_ee_pose, qos_be,
        )
        self.create_subscription(
            JointState,
            "/franka_gripper/franka_gripper/joint_states",
            self._cb_gripper, qos_be,
        )
        self.create_subscription(
            Int8, "/demo/gripper_cmd",
            self._cb_gripper_cmd, qos_be,
        )

        # ── Timer-driven sampling ──────────────────────────────────
        self.create_timer(1.0 / self.record_hz, self._timer_sample)

        # ── Services ───────────────────────────────────────────────
        self.create_service(Trigger, "~/start_episode", self._srv_start)
        self.create_service(Trigger, "~/stop_episode", self._srv_stop)
        self.create_service(Trigger, "~/discard_episode", self._srv_discard)

        self.get_logger().info(
            f"Recorder v3 ready | {self.record_hz} Hz | "
            f"output: {self.output_dir}"
        )

    # ─────────────────────────────────────────────────────────────
    # Sensor callbacks (just buffer data, no logic)
    # ─────────────────────────────────────────────────────────────

    def _cb_wrist_color(self, msg: Image):
        try:
            img = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            ts = stamp_to_sec(msg.header.stamp)
            with self.lock:
                self.wrist_color_buf.append((ts, img))
        except Exception as e:
            self.get_logger().warn(f"cam0: {e}")

    def _cb_wrist_depth(self, msg: Image):
        try:
            img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
            ts = stamp_to_sec(msg.header.stamp)
            with self.lock:
                self.wrist_depth_buf.append((ts, img))
        except Exception as e:
            self.get_logger().warn(f"cam0_depth: {e}")

    def _cb_ext_color(self, msg: Image):
        try:
            img = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            ts = stamp_to_sec(msg.header.stamp)
            with self.lock:
                self.ext_color_buf.append((ts, img))
        except Exception as e:
            self.get_logger().warn(f"cam1: {e}")

    def _cb_joint(self, msg: FrankaRobotState):
        js = msg.measured_joint_state
        q = np.array(js.position[:7], dtype=np.float64)
        ts = stamp_to_sec(js.header.stamp)
        with self.lock:
            self.arm_buf.append((ts, q))

    def _cb_ee_pose(self, msg: PoseStamped):
        ts = stamp_to_sec(msg.header.stamp)
        pose = pose_msg_to_array(msg.pose)
        with self.lock:
            self.pose_buf.append((ts, pose))

    def _cb_gripper(self, msg: JointState):
        ts = stamp_to_sec(msg.header.stamp)
        val = sum(msg.position)
        with self.lock:
            self.gripper_buf.append((ts, val))

    def _cb_gripper_cmd(self, msg: Int8):
        cmd = int(msg.data)
        if cmd > 0:
            cmd = 1
        elif cmd < 0:
            cmd = -1
        else:
            return

        with self.lock:
            prev = self.gripper_cmd_latched
            self.gripper_cmd_latched = cmd

            # Detect open→close transition → capture grasp pose
            if prev == 1 and cmd == -1:
                self._capture_grasp_pose()

    def _capture_grasp_pose(self):
        """Snapshot EE pose at the moment the gripper closes."""
        if not self.pose_buf:
            self.get_logger().warn("Grasp detected but no EE pose available")
            return

        ts, pose = self.pose_buf[-1]  # most recent pose
        grasp_info = {
            "timestamp": ts,
            "position": {"x": pose[0], "y": pose[1], "z": pose[2]},
            "orientation": {"qx": pose[3], "qy": pose[4], "qz": pose[5], "qw": pose[6]},
            "frame_index": len(self.buf_cam0),  # which frame in the episode
        }
        self._grasp_poses.append(grasp_info)
        self.get_logger().info(
            f"Grasp pose captured: [{pose[0]:.4f}, {pose[1]:.4f}, {pose[2]:.4f}] "
            f"at frame {grasp_info['frame_index']}"
        )

    # ─────────────────────────────────────────────────────────────
    # Timer-driven fixed-rate sampling
    # ─────────────────────────────────────────────────────────────

    def _timer_sample(self):
        with self.lock:
            if not self.recording:
                return
            if not self.wrist_color_buf:
                return
            # Use latest wrist frame timestamp as reference so all _nearest
            # searches operate in the camera's time domain, avoiding clock skew
            # between msg.header.stamp (sensor capture time) and get_clock().now().
            t_ref = self.wrist_color_buf[-1][0]

            self._prune(t_ref)

            cam0 = self._nearest(self.wrist_color_buf, t_ref, self.max_cam_dt)
            cam0_depth = self._nearest(self.wrist_depth_buf, t_ref, self.max_cam_dt)
            cam1 = self._nearest(self.ext_color_buf, t_ref, self.max_cam_dt)
            arm = self._nearest(self.arm_buf, t_ref, self.max_arm_dt)
            ee = self._nearest(self.pose_buf, t_ref, self.max_pose_dt)
            grip = self._nearest(self.gripper_buf, t_ref, self.max_gripper_dt)
            gripper_cmd = self.gripper_cmd_latched

        if cam0 is None or cam1 is None or arm is None or grip is None:
            self.get_logger().warn(
                f"DROP: cam0={'OK' if cam0 else 'NONE'} cam1={'OK' if cam1 else 'NONE'} "
                f"arm={'OK' if arm else 'NONE'} grip={'OK' if grip else 'NONE'}",
                throttle_duration_sec=2.0,
            )
            return

        cam0_ts, cam0_img = cam0
        cam1_ts, cam1_img = cam1
        arm_ts, arm_q = arm
        _grip_ts, grip_val = grip

        # EE pose is optional (for backwards compat if topic not available)
        ee_pose = ee[1] if ee is not None else np.full(7, np.nan)
        ee_ts = ee[0] if ee is not None else np.nan

        # Depth is optional — store None if unavailable
        depth_img = cam0_depth[1] if cam0_depth is not None else None

        # ── Duplicate frame detection (stats only) ──
        is_dup_cam0 = (self._last_cam0_ts is not None and cam0_ts == self._last_cam0_ts)
        is_dup_cam1 = (self._last_cam1_ts is not None and cam1_ts == self._last_cam1_ts)
        self._last_cam0_ts = cam0_ts
        self._last_cam1_ts = cam1_ts

        if is_dup_cam0:
            self._dup_cam0_count += 1
        if is_dup_cam1:
            self._dup_cam1_count += 1

        # ── Resize and store ──
        cam0_res = cv2.resize(cam0_img, (self.img_w, self.img_h))
        cam1_res = cv2.resize(cam1_img, (self.img_w, self.img_h))
        depth_res = (
            cv2.resize(depth_img, (self.img_w, self.img_h), interpolation=cv2.INTER_NEAREST)
            if depth_img is not None else None
        )

        with self.lock:
            self.buf_cam0.append(cam0_res)
            self.buf_cam0_depth.append(depth_res)
            self.buf_cam1.append(cam1_res)
            self.buf_q.append(arm_q)
            self.buf_ee_pose.append(ee_pose)
            self.buf_gripper.append(grip_val)
            self.buf_gripper_cmd.append(gripper_cmd)
            self.buf_cam0_ts.append(cam0_ts)
            self.buf_cam1_ts.append(cam1_ts)
            self.buf_arm_ts.append(arm_ts)
            self.buf_ee_ts.append(ee_ts)

    # ─────────────────────────────────────────────────────────────
    # Sync helpers
    # ─────────────────────────────────────────────────────────────

    def _nearest(self, buf, t, max_dt):
        best = None
        best_dt = 1e9
        for ts, data in reversed(buf):
            dt = abs(ts - t)
            if dt < best_dt:
                best = (ts, data)
                best_dt = dt
            if ts < t - max_dt:
                break
        return best if best_dt < max_dt else None

    def _prune(self, t):
        cutoff = t - self.buffer_keep_sec
        for b in [self.wrist_color_buf, self.wrist_depth_buf, self.ext_color_buf,
                   self.arm_buf, self.pose_buf, self.gripper_buf]:
            while b and b[0][0] < cutoff:
                b.popleft()

    # ─────────────────────────────────────────────────────────────
    # Episode management
    # ─────────────────────────────────────────────────────────────

    def _reset_episode_buffers(self):
        self.buf_cam0 = []
        self.buf_cam0_depth = []
        self.buf_cam1 = []
        self.buf_q = []
        self.buf_ee_pose = []
        self.buf_gripper = []
        self.buf_gripper_cmd = []
        self.buf_cam0_ts = []
        self.buf_cam1_ts = []
        self.buf_arm_ts = []
        self.buf_ee_ts = []
        self._grasp_poses = []
        self._last_cam0_ts = None
        self._last_cam1_ts = None
        self._dup_cam0_count = 0
        self._dup_cam1_count = 0

    def _srv_start(self, req, res):
        with self.lock:
            self._reset_episode_buffers()
            self.recording = True
        res.success = True
        res.message = f"Recording episode {self.episode_idx}"
        self.get_logger().info(f"▶ Recording episode {self.episode_idx}")
        return res

    def _srv_discard(self, req, res):
        with self.lock:
            self.recording = False
            self._reset_episode_buffers()
        res.success = True
        res.message = "Episode discarded."
        self.get_logger().info("✗ Episode discarded")
        return res

    def _srv_stop(self, req, res):
        with self.lock:
            self.recording = False
            # Snapshot all buffers under lock
            buf_cam0 = list(self.buf_cam0)
            buf_cam0_depth = list(self.buf_cam0_depth)
            buf_cam1 = list(self.buf_cam1)
            buf_q = list(self.buf_q)
            buf_ee_pose = list(self.buf_ee_pose)
            buf_gripper = list(self.buf_gripper)
            buf_gripper_cmd = list(self.buf_gripper_cmd)
            buf_cam0_ts = list(self.buf_cam0_ts)
            buf_cam1_ts = list(self.buf_cam1_ts)
            buf_arm_ts = list(self.buf_arm_ts)
            buf_ee_ts = list(self.buf_ee_ts)
            grasp_poses = list(self._grasp_poses)
            dup0 = self._dup_cam0_count
            dup1 = self._dup_cam1_count

        n_frames = len(buf_cam0)
        if n_frames == 0:
            res.success = False
            res.message = "No frames recorded."
            return res

        ep = self.output_dir / "episodes" / f"episode_{self.episode_idx:04d}"
        cam0_dir = ep / "cam0_256"
        cam0_depth_dir = ep / "cam0_depth"
        cam1_dir = ep / "cam1_256"
        cam0_dir.mkdir(parents=True, exist_ok=True)
        cam0_depth_dir.mkdir(parents=True, exist_ok=True)
        cam1_dir.mkdir(parents=True, exist_ok=True)

        # Save color images
        encode_params = [cv2.IMWRITE_JPEG_QUALITY, self.get_parameter("jpeg_quality").value]
        for i, img in enumerate(buf_cam0):
            cv2.imwrite(str(cam0_dir / f"{i:06d}.jpg"), img, encode_params)
        for i, img in enumerate(buf_cam1):
            cv2.imwrite(str(cam1_dir / f"{i:06d}.jpg"), img, encode_params)

        # Save wrist depth as 16-bit PNG (preserves mm values)
        for i, depth in enumerate(buf_cam0_depth):
            if depth is not None:
                cv2.imwrite(str(cam0_depth_dir / f"{i:06d}.png"), depth)

        # Save trajectory with all signals
        np.savez(
            ep / "traj.npz",
            q=np.array(buf_q),
            ee_pose=np.array(buf_ee_pose),
            gripper=np.array(buf_gripper),
            gripper_cmd=np.array(buf_gripper_cmd, dtype=np.int8),
            cam0_timestamps=np.array(buf_cam0_ts),
            cam1_timestamps=np.array(buf_cam1_ts),
            arm_timestamps=np.array(buf_arm_ts),
            ee_timestamps=np.array(buf_ee_ts),
        )

        # Save grasp pose(s) if any
        if grasp_poses:
            with open(ep / "grasp_poses.json", "w") as f:
                json.dump(grasp_poses, f, indent=2)

        # Report quality
        dup_pct_0 = (dup0 / n_frames * 100) if n_frames > 0 else 0
        dup_pct_1 = (dup1 / n_frames * 100) if n_frames > 0 else 0

        cam0_ts_arr = np.array(buf_cam0_ts)
        dts = np.diff(cam0_ts_arr) * 1000 if len(cam0_ts_arr) > 1 else np.array([])
        dt_report = ""
        if len(dts) > 0:
            dt_report = (
                f" | dt(ms): mean={dts.mean():.0f} "
                f"min={dts.min():.0f} max={dts.max():.0f}"
            )

        self.get_logger().info(
            f"✓ episode_{self.episode_idx:04d}: {n_frames} frames | "
            f"dup cam0={dup0}({dup_pct_0:.0f}%) cam1={dup1}({dup_pct_1:.0f}%)"
            f"{dt_report} | "
            f"grasps={len(grasp_poses)}"
        )

        self.episode_idx += 1
        self._reset_episode_buffers()

        res.success = True
        res.message = f"Saved to {ep}"
        return res

    def _next_episode_idx(self) -> int:
        episodes_dir = self.output_dir / "episodes"
        if not episodes_dir.exists():
            return 0
        existing = sorted(episodes_dir.glob("episode_*"))
        if not existing:
            return 0
        try:
            return int(existing[-1].name.split("_")[-1]) + 1
        except Exception:
            return len(existing)


def main():
    rclpy.init()
    node = DemoRecorderNode()
    rclpy.spin(node)


if __name__ == "__main__":
    main()