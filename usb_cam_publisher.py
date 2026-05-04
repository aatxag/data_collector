#!/usr/bin/env python3
"""
usb_cam_publisher.py – Publica imágenes de una cámara USB genérica (UVC) como ROS 2 topic.

Equivalente Python de gopro.cpp: abre el dispositivo V4L2 con OpenCV,
captura frames y los publica como sensor_msgs/Image.

Parámetros:
  device       (str)  /dev/video0
  frame_width  (int)  1280
  frame_height (int)  720
  fps          (int)  30
  topic        (str)  /camera/camera_d405/color/image_raw
  crop_rows    (int[2])  [-1, -1]  – sin crop
  crop_cols    (int[2])  [-1, -1]  – sin crop
"""

import subprocess
import threading

import cv2
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
)
from sensor_msgs.msg import Image


class UsbCamPublisher(Node):

    def __init__(self):
        super().__init__("usb_cam_publisher")

        self.declare_parameter("device", "/dev/video7")
        self.declare_parameter("frame_width", 1280)
        self.declare_parameter("frame_height", 720)
        self.declare_parameter("fps", 60)
        self.declare_parameter("topic", "/camera/camera_wrist/color/image_raw")
        self.declare_parameter("crop_rows", [-1, -1])
        self.declare_parameter("crop_cols", [-1, -1])

        device      = self.get_parameter("device").get_parameter_value().string_value
        frame_width = self.get_parameter("frame_width").get_parameter_value().integer_value
        frame_height= self.get_parameter("frame_height").get_parameter_value().integer_value
        fps         = self.get_parameter("fps").get_parameter_value().integer_value
        topic       = self.get_parameter("topic").get_parameter_value().string_value
        self.crop_rows = self.get_parameter("crop_rows").get_parameter_value().integer_array_value
        self.crop_cols = self.get_parameter("crop_cols").get_parameter_value().integer_array_value

        # ── Abrir cámara ───────────────────────────────────────────────────────
        # Pre-configure MJPEG via v4l2-ctl so OpenCV inherits the format
        # (OpenCV's set(FOURCC) after open is unreliable on V4L2 UVC cameras)
        self.get_logger().info(f"[UsbCam] Abriendo {device} ...")
        try:
            subprocess.run(
                ["v4l2-ctl", "--device", device,
                 f"--set-fmt-video=width={frame_width},height={frame_height},pixelformat=MJPG"],
                check=True, capture_output=True,
            )
        except Exception as e:
            self.get_logger().warn(f"[UsbCam] v4l2-ctl pre-config failed: {e}")

        self.cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(device)
        if not self.cap.isOpened():
            self.get_logger().fatal(f"[UsbCam] No se puede abrir {device}. Verifica la conexión USB.")
            raise RuntimeError(f"Cannot open {device}")

        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  frame_width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, frame_height)
        self.cap.set(cv2.CAP_PROP_FPS,          fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)

        actual_w   = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h   = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.get_logger().info(
            f"[UsbCam] Pedido: {frame_width}x{frame_height}@{fps}fps  |  "
            f"Obtenido: {actual_w}x{actual_h}@{actual_fps:.1f}fps"
        )

        # ── Publisher ─────────────────────────────────────────────────────────
        # RELIABLE para compatibilidad con RViz2 y otros subscribers estándar
        qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )
        self.pub = self.create_publisher(Image, topic, qos)
        self.bridge = CvBridge()

        self.get_logger().info(f"[UsbCam] Publicando en {topic}")

        # ── Hilo de captura ───────────────────────────────────────────────────
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

    def _capture_loop(self):
        """Bucle de captura en hilo separado — igual que next_rgb_frame_blocking() de gopro.cpp."""
        while not self._stop_event.is_set():
            ret, frame = self.cap.read()
            if not ret or frame is None:
                self.get_logger().warn("[UsbCam] Frame vacío, reintentando...")
                continue

            # Crop opcional (misma lógica que gopro.cpp)
            if self.crop_rows[0] >= 0 and self.crop_cols[0] >= 0:
                frame = frame[
                    self.crop_rows[0]:self.crop_rows[1],
                    self.crop_cols[0]:self.crop_cols[1],
                ]

            msg = self.bridge.cv2_to_imgmsg(frame, encoding="bgr8")
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = "usb_cam"
            self.pub.publish(msg)

    def destroy_node(self):
        self._stop_event.set()
        self._thread.join(timeout=2.0)
        self.cap.release()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = UsbCamPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
