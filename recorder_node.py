#!/usr/bin/env python3
"""
recorder_node.py – Graba demostraciones del Franka FR3.

Suscribe a:
  - /camera/camera_wrist/color/image_raw   (sensor_msgs/Image)
  - /joint_states                           (sensor_msgs/JointState) – brazo
  - /franka_gripper/.../joint_states        (sensor_msgs/JointState) – gripper
  - /camera/.../color/camera_info           (sensor_msgs/CameraInfo)

Produce por episodio:
  episodes/episode_XXXX/
    traj.npz          →  q (T,7) float64, gripper (T,) float64,
                         timestamps (T,) float64, camera_info (dict)
    cam0_256/
      000000.jpg ... TTTTTT.jpg   (256×256 RGB, JPEG)

Control por teclado (en terminal del episode_manager) o por servicio:
  - /demo_recorder/start_episode   (std_srvs/Trigger)
  - /demo_recorder/stop_episode    (std_srvs/Trigger)
  - /demo_recorder/discard_episode (std_srvs/Trigger)
"""

import threading
from pathlib import Path

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import (
    QoSProfile,
    ReliabilityPolicy,
    DurabilityPolicy,
    HistoryPolicy,
)
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_srvs.srv import Trigger


class DemoRecorderNode(Node):
    """Nodo principal de grabación de demostraciones."""

    def __init__(self):
        super().__init__("recorder_node")

# ── Parámetros (Declaración) ──────────────────────────
        self.declare_parameter("output_base_dir", "~/dit_demos")
        self.declare_parameter("task_name", "pick_demo")
        self.declare_parameter("image_topic", "/camera/camera_wrist/color/image_raw")
        self.declare_parameter("joint_states_topic", "/joint_states")
        self.declare_parameter("gripper_topic", "/franka_gripper/franka_gripper/joint_states")
        self.declare_parameter("camera_info_topic", "/camera/camera_wrist/color/camera_info")
        self.declare_parameter("record_hz", 10.0)
        self.declare_parameter("image_width", 256)
        self.declare_parameter("image_height", 256)
        self.declare_parameter("jpeg_quality", 95)
        self.declare_parameter("arm_joint_names", ["fr3_joint1", "fr3_joint2", "fr3_joint3", "fr3_joint4", "fr3_joint5", "fr3_joint6", "fr3_joint7"])
        self.declare_parameter("gripper_joint_names", ["fr3_finger_joint1", "fr3_finger_joint2"])
        self.declare_parameter("gripper_mode", "width")

        # ── Lectura de parámetros ─────────────────────────────
        # 1. Construcción de la ruta (Aquí estaba el error)
        base_path = Path(
            self.get_parameter("output_base_dir").get_parameter_value().string_value
        ).expanduser()

        task_name = self.get_parameter("task_name").get_parameter_value().string_value

        # Combinamos ambos para crear la ruta final
        self.output_dir = base_path / task_name
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # 2. Resto de parámetros
        self.record_hz = self.get_parameter("record_hz").get_parameter_value().double_value
        self.img_w = self.get_parameter("image_width").get_parameter_value().integer_value
        self.img_h = self.get_parameter("image_height").get_parameter_value().integer_value
        self.jpeg_quality = self.get_parameter("jpeg_quality").get_parameter_value().integer_value
        self.arm_joint_names = self.get_parameter("arm_joint_names").get_parameter_value().string_array_value
        self.gripper_joint_names = self.get_parameter("gripper_joint_names").get_parameter_value().string_array_value
        self.gripper_mode = self.get_parameter("gripper_mode").get_parameter_value().string_value

        # Construcción dinámica de la ruta
        base_path = Path(
            self.get_parameter("output_base_dir").get_parameter_value().string_value
        ).expanduser()

        task_name = self.get_parameter("task_name").get_parameter_value().string_value

        # El output_dir final será ~/dit_demos/el_nombre_que_tu_digas
        self.output_dir = base_path / task_name

        # Crear el directorio si no existe para evitar errores al buscar el índice
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # ── Estado interno ────────────────────────────────────
        self.bridge = CvBridge()
        self.lock = threading.Lock()

        self.recording = False
        self.episode_idx = self._get_next_episode_idx()

        # Últimos mensajes recibidos (protegidos por lock)
        self.latest_image = None       # np.ndarray BGR
        self.latest_image_stamp = None
        self.latest_arm_q = None       # np.ndarray (7,)
        self.latest_arm_stamp = None
        self.latest_gripper = None     # float
        self.latest_gripper_stamp = None
        self.latest_camera_info = None  # dict

        # Buffers del episodio actual
        self._reset_buffers()

        # ── QoS compatible con la cámara (RELIABLE + TRANSIENT_LOCAL) ──
        cam_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        default_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        # ── Subscripciones ────────────────────────────────────
        self.sub_image = self.create_subscription(
            Image,
            self.get_parameter("image_topic").get_parameter_value().string_value,
            self._cb_image,
            cam_qos,
        )
        self.sub_joints = self.create_subscription(
            JointState,
            self.get_parameter("joint_states_topic").get_parameter_value().string_value,
            self._cb_joint_states,
            default_qos,
        )
        self.sub_gripper = self.create_subscription(
            JointState,
            self.get_parameter("gripper_topic").get_parameter_value().string_value,
            self._cb_gripper,
            default_qos,
        )
        self.sub_cam_info = self.create_subscription(
            CameraInfo,
            self.get_parameter("camera_info_topic").get_parameter_value().string_value,
            self._cb_camera_info,
            cam_qos,
        )

        # ── Servicios ────────────────────────────────────────
        self.srv_start = self.create_service(
            Trigger, "~/start_episode", self._srv_start
        )
        self.srv_stop = self.create_service(
            Trigger, "~/stop_episode", self._srv_stop
        )
        self.srv_discard = self.create_service(
            Trigger, "~/discard_episode", self._srv_discard
        )

        # ── Timer de grabación ────────────────────────────────
        period = 1.0 / self.record_hz
        self.record_timer = self.create_timer(period, self._timer_record)

        self.get_logger().info(
            f"DemoRecorder listo. Output: {self.output_dir}\n"
            f"  Episodio siguiente: episode_{self.episode_idx:04d}\n"
            f"  Frecuencia: {self.record_hz} Hz | Imagen: {self.img_w}x{self.img_h}\n"
            f"  Servicios: ~/start_episode, ~/stop_episode, ~/discard_episode"
        )

    # ══════════════════════════════════════════════════════════
    # Callbacks de subscripción
    # ══════════════════════════════════════════════════════════

    def _cb_image(self, msg: Image):
        try:
            cv_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as e:
            self.get_logger().warn(f"Error convirtiendo imagen: {e}")
            return
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        with self.lock:
            self.latest_image = cv_img
            self.latest_image_stamp = stamp

    def _cb_joint_states(self, msg: JointState):
        # Extraer posiciones en el orden configurado
        try:
            name_to_pos = dict(zip(msg.name, msg.position))
            q = np.array(
                [name_to_pos[n] for n in self.arm_joint_names], dtype=np.float64
            )
        except KeyError as e:
            self.get_logger().warn(
                f"Joint no encontrado en /joint_states: {e}. "
                f"Recibidos: {msg.name}"
            )
            return
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        with self.lock:
            self.latest_arm_q = q
            self.latest_arm_stamp = stamp

    def _cb_gripper(self, msg: JointState):
        try:
            name_to_pos = dict(zip(msg.name, msg.position))
            if self.gripper_mode == "width":
                g = sum(name_to_pos[n] for n in self.gripper_joint_names)
            else:
                g = name_to_pos[self.gripper_joint_names[0]]
        except KeyError as e:
            self.get_logger().warn(
                f"Joint de gripper no encontrado: {e}. Recibidos: {msg.name}"
            )
            return
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        with self.lock:
            self.latest_gripper = float(g)
            self.latest_gripper_stamp = stamp

    def _cb_camera_info(self, msg: CameraInfo):
        info = {
            "width": msg.width,
            "height": msg.height,
            "K": np.array(msg.k).reshape(3, 3),
            "D": np.array(msg.d),
            "R": np.array(msg.r).reshape(3, 3),
            "P": np.array(msg.p).reshape(3, 4),
            "distortion_model": msg.distortion_model,
            "frame_id": msg.header.frame_id,
        }
        with self.lock:
            self.latest_camera_info = info

    # ══════════════════════════════════════════════════════════
    # Timer de grabación
    # ══════════════════════════════════════════════════════════

    def _timer_record(self):
        if not self.recording:
            return

        with self.lock:
            img = self.latest_image
            arm_q = self.latest_arm_q
            gripper = self.latest_gripper
            cam_info = self.latest_camera_info
            stamp = self.latest_image_stamp

        # Verificar que tenemos todos los datos
        if img is None or arm_q is None or gripper is None:
            return

        # Usar timestamp de la imagen como referencia
        if stamp is None:
            stamp = self.get_clock().now().nanoseconds * 1e-9

        # Redimensionar imagen
        resized = cv2.resize(img, (self.img_w, self.img_h), interpolation=cv2.INTER_AREA)

        # Guardar en buffers
        self.buf_images.append(resized)
        self.buf_q.append(arm_q.copy())
        self.buf_gripper.append(gripper)
        self.buf_timestamps.append(stamp)
        if cam_info is not None and self.buf_camera_info is None:
            self.buf_camera_info = cam_info

        frame_num = len(self.buf_images)
        if frame_num % 50 == 0:
            self.get_logger().info(f"  Grabando... frame {frame_num}")

    # ══════════════════════════════════════════════════════════
    # Servicios
    # ══════════════════════════════════════════════════════════

    def _srv_start(self, request, response):
        if self.recording:
            response.success = False
            response.message = "Ya se está grabando un episodio."
            return response

        self._reset_buffers()
        self.recording = True
        msg = f"Grabación iniciada → episode_{self.episode_idx:04d}"
        self.get_logger().info(msg)
        response.success = True
        response.message = msg
        return response

    def _srv_stop(self, request, response):
        if not self.recording:
            response.success = False
            response.message = "No hay grabación en curso."
            return response

        self.recording = False
        n_frames = len(self.buf_images)

        if n_frames < 2:
            response.success = False
            response.message = f"Solo {n_frames} frames. Descartando (mínimo 2)."
            self._reset_buffers()
            return response

        # Guardar episodio
        ep_name = f"episode_{self.episode_idx:04d}"
        ep_dir = self.output_dir / "episodes" / ep_name
        cam_dir = ep_dir / "cam0_256"
        cam_dir.mkdir(parents=True, exist_ok=True)

        # ── Guardar imágenes como JPG ──
        encode_params = [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality]
        for i, img in enumerate(self.buf_images):
            img_path = cam_dir / f"{i:06d}.jpg"
            cv2.imwrite(str(img_path), img, encode_params)

        # ── Guardar traj.npz ──
        # Formato esperado por convert_dataset:
        #   q:       (T, 7) float64  – posiciones articulares del brazo
        #   gripper: (T,)   float64  – apertura del gripper
        #   timestamps: (T,) float64 – timestamps en segundos
        q_array = np.array(self.buf_q, dtype=np.float64)           # (T, 7)
        gripper_array = np.array(self.buf_gripper, dtype=np.float64)  # (T,)
        timestamps_array = np.array(self.buf_timestamps, dtype=np.float64)

        save_dict = {
            "q": q_array,
            "gripper": gripper_array,
            "timestamps": timestamps_array,
        }

        # Añadir camera_info si disponible
        if self.buf_camera_info is not None:
            for key, val in self.buf_camera_info.items():
                save_dict[f"camera_info_{key}"] = val

        np.savez(ep_dir / "traj.npz", **save_dict)

        msg = (
            f"Episodio {ep_name} guardado: {n_frames} frames, "
            f"{n_frames / self.record_hz:.1f}s @ {self.record_hz}Hz\n"
            f"  → {ep_dir}"
        )
        self.get_logger().info(msg)

        self.episode_idx += 1
        self._reset_buffers()

        response.success = True
        response.message = msg
        return response

    def _srv_discard(self, request, response):
        was_recording = self.recording
        self.recording = False
        n = len(self.buf_images)
        self._reset_buffers()

        msg = f"Episodio descartado ({n} frames)."
        if not was_recording:
            msg = "No había grabación en curso, buffers limpiados."
        self.get_logger().info(msg)
        response.success = True
        response.message = msg
        return response

    # ══════════════════════════════════════════════════════════
    # Utilidades
    # ══════════════════════════════════════════════════════════

    def _reset_buffers(self):
        self.buf_images = []
        self.buf_q = []
        self.buf_gripper = []
        self.buf_timestamps = []
        self.buf_camera_info = None

    def _get_next_episode_idx(self):
        """Busca el siguiente índice de episodio disponible."""
        episodes_dir = self.output_dir / "episodes"
        if not episodes_dir.exists():
            return 0
        existing = sorted(episodes_dir.glob("episode_*"))
        if not existing:
            return 0
        last = existing[-1].name  # episode_XXXX
        try:
            return int(last.split("_")[-1]) + 1
        except ValueError:
            return len(existing)


def main(args=None):
    rclpy.init(args=args)
    node = DemoRecorderNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
