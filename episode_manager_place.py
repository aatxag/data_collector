#!/usr/bin/env python3
"""
episode_manager_place.py – Control interactivo para grabar tareas de PLACE.

El gripper empieza CERRADO (objeto ya en mano).
La acción clave es [o] para abrir (place).

Teclas:
  [SPACE] o [s]  → Iniciar / Detener grabación (toggle)
  [o]            → Abrir gripper  (Place — acción principal)
  [g]            → Cerrar gripper (recuperar objeto si es necesario)
  [d]            → Descartar episodio actual
  [q]            → Salir
"""

import sys
import termios
import threading
import time
import tty

import rclpy
from action_msgs.msg import GoalStatus
from franka_msgs.action import Grasp, Move
from rclpy.action import ActionClient
from rclpy.node import Node
from std_msgs.msg import Int8
from std_srvs.srv import Trigger


class EpisodeManagerPlace(Node):
    def __init__(self):
        super().__init__("episode_manager")

        # ── Parámetros del gripper ────────────────────────────
        self.declare_parameter("gripper_grasp_width", 0.0)
        self.declare_parameter("gripper_grasp_speed", 0.1)
        self.declare_parameter("gripper_grasp_force", 800.0)
        self.declare_parameter("gripper_epsilon_inner", 0.01)
        self.declare_parameter("gripper_epsilon_outer", 0.01)
        self.declare_parameter("gripper_open_width", 0.08)

        self.declare_parameter(
            "grasp_action_name", "/franka_gripper/franka_gripper/grasp"
        )
        self.declare_parameter(
            "move_action_name", "/franka_gripper/franka_gripper/move"
        )

        # ── Lectura de parámetros ─────────────────────────────
        self.grasp_width = float(self.get_parameter("gripper_grasp_width").value)
        self.grasp_speed = float(self.get_parameter("gripper_grasp_speed").value)
        self.grasp_force = float(self.get_parameter("gripper_grasp_force").value)
        self.eps_inner = float(self.get_parameter("gripper_epsilon_inner").value)
        self.eps_outer = float(self.get_parameter("gripper_epsilon_outer").value)
        self.open_width = float(self.get_parameter("gripper_open_width").value)

        grasp_action_name = str(self.get_parameter("grasp_action_name").value)
        move_action_name = str(self.get_parameter("move_action_name").value)

        # ── Servicios del recorder ────────────────────────────
        self.cli_start = self.create_client(Trigger, "/recorder_node/start_episode")
        self.cli_stop = self.create_client(Trigger, "/recorder_node/stop_episode")
        self.cli_discard = self.create_client(Trigger, "/recorder_node/discard_episode")

        # ── Action clients del gripper ────────────────────────
        self._grasp_client = ActionClient(self, Grasp, grasp_action_name)
        self._move_client = ActionClient(self, Move, move_action_name)

        # ── Publisher estado lógico del gripper ───────────────
        self.gripper_cmd_pub = self.create_publisher(Int8, "/demo/gripper_cmd", 10)

        # ── Estado interno — empieza CERRADO ──────────────────
        self.recording = False
        self.gripper_busy = False
        self.current_gripper_cmd = -1  # starts CLOSED

        # ── Esperar servicios y action servers ────────────────
        self.get_logger().info("Esperando servicios del recorder_node...")
        for cli in [self.cli_start, self.cli_stop, self.cli_discard]:
            while not cli.wait_for_service(timeout_sec=2.0):
                self.get_logger().info(f"  Esperando {cli.srv_name}...")

        self.get_logger().info("Esperando action servers del gripper...")
        while not self._grasp_client.wait_for_server(timeout_sec=2.0):
            self.get_logger().info(f"  Esperando {grasp_action_name}...")
        while not self._move_client.wait_for_server(timeout_sec=2.0):
            self.get_logger().info(f"  Esperando {move_action_name}...")

        # Publicar estado inicial: gripper cerrado
        self._publish_gripper_cmd(-1)

        self.get_logger().info(
            "\n"
            "╔══════════════════════════════════════════════════════╗\n"
            "║     FRANKA DEMO RECORDER – PLACE Control            ║\n"
            "╠══════════════════════════════════════════════════════╣\n"
            "║  [SPACE] o [s]  →  Iniciar / Detener grabación      ║\n"
            "║  [o]            →  Abrir gripper  (PLACE ← acción)  ║\n"
            "║  [g]            →  Cerrar gripper (recuperar)        ║\n"
            "║  [d]            →  Descartar episodio actual        ║\n"
            "║  [q]            →  Salir                            ║\n"
            "╠══════════════════════════════════════════════════════╣\n"
            f"║  Grasp: width={self.grasp_width}, force={self.grasp_force}N\n"
            f"║  Open:  width={self.open_width}, speed={self.grasp_speed}\n"
            "║  Gripper inicial: CERRADO (objeto en mano)          ║\n"
            "╚══════════════════════════════════════════════════════╝\n"
        )

    # ══════════════════════════════════════════════════════════
    # Helpers
    # ══════════════════════════════════════════════════════════

    def _publish_gripper_cmd(self, value: int):
        msg = Int8()
        msg.data = int(value)
        self.gripper_cmd_pub.publish(msg)
        self.current_gripper_cmd = int(value)

    def call_service(self, client, name: str, timeout_sec: float = 5.0) -> bool:
        req = Trigger.Request()
        future = client.call_async(req)

        t0 = time.time()
        while not future.done():
            if time.time() - t0 > timeout_sec:
                self.get_logger().error(f"Timeout esperando respuesta de {name}.")
                return False
            time.sleep(0.01)

        try:
            result = future.result()
        except Exception as e:
            self.get_logger().error(f"Servicio {name} falló: {e}")
            return False

        status = "OK" if result.success else "WARN"
        self.get_logger().info(f"[{status}] {name}: {result.message}")
        return bool(result.success)

    # ══════════════════════════════════════════════════════════
    # Servicios del recorder
    # ══════════════════════════════════════════════════════════

    def toggle_recording(self):
        if not self.recording:
            success = self.call_service(self.cli_start, "start_episode")
            if success:
                self.recording = True
        else:
            success = self.call_service(self.cli_stop, "stop_episode")
            if success:
                self.recording = False

    def discard(self):
        self.call_service(self.cli_discard, "discard_episode")
        self.recording = False

    # ══════════════════════════════════════════════════════════
    # Control del gripper
    # ══════════════════════════════════════════════════════════

    def gripper_grasp(self):
        if self.gripper_busy:
            self.get_logger().warn("Gripper ocupado, esperando...")
            return

        goal = Grasp.Goal()
        goal.width = float(self.grasp_width)
        goal.speed = float(self.grasp_speed)
        goal.force = float(self.grasp_force)
        goal.epsilon.inner = float(self.eps_inner)
        goal.epsilon.outer = float(self.eps_outer)

        self.gripper_busy = True
        self._publish_gripper_cmd(-1)
        self.get_logger().info(
            f"Gripper GRASP → width={goal.width}, force={goal.force}N"
        )

        future = self._grasp_client.send_goal_async(goal)
        future.add_done_callback(self._on_gripper_goal_accepted)

    def gripper_open(self):
        if self.gripper_busy:
            self.get_logger().warn("Gripper ocupado, esperando...")
            return

        goal = Move.Goal()
        goal.width = float(self.open_width)
        goal.speed = float(self.grasp_speed)

        self.gripper_busy = True
        self._publish_gripper_cmd(1)
        self.get_logger().info(
            f"Gripper OPEN (PLACE) → width={goal.width}, speed={goal.speed}"
        )

        future = self._move_client.send_goal_async(goal)
        future.add_done_callback(self._on_gripper_goal_accepted)

    def _on_gripper_goal_accepted(self, future):
        try:
            goal_handle = future.result()
        except Exception as e:
            self.get_logger().error(f"Error enviando goal al gripper: {e}")
            self.gripper_busy = False
            return

        if not goal_handle.accepted:
            self.get_logger().warn("Gripper goal RECHAZADO.")
            self.gripper_busy = False
            return

        self.get_logger().info("Gripper goal aceptado, ejecutando...")
        result_future = goal_handle.get_result_async()
        result_future.add_done_callback(self._on_gripper_result)

    def _on_gripper_result(self, future):
        try:
            result = future.result()
            status = result.status
        except Exception as e:
            self.get_logger().error(f"Error obteniendo resultado del gripper: {e}")
            self.gripper_busy = False
            return

        if status == GoalStatus.STATUS_SUCCEEDED:
            self.get_logger().info("Gripper: acción completada OK.")
        elif status == GoalStatus.STATUS_ABORTED:
            self.get_logger().warn("Gripper: acción abortada.")
        elif status == GoalStatus.STATUS_CANCELED:
            self.get_logger().warn("Gripper: acción cancelada.")
        else:
            self.get_logger().warn(f"Gripper: acción terminó con status={status}")

        self.gripper_busy = False

    # ══════════════════════════════════════════════════════════
    # Bucle de teclado
    # ══════════════════════════════════════════════════════════

    def run_keyboard_loop(self):
        spin_thread = threading.Thread(target=rclpy.spin, args=(self,), daemon=True)
        spin_thread.start()

        old_settings = termios.tcgetattr(sys.stdin)
        try:
            tty.setraw(sys.stdin.fileno())
            while True:
                ch = sys.stdin.read(1)

                if ch in (" ", "s", "S"):
                    self.toggle_recording()
                elif ch in ("o", "O"):
                    self.gripper_open()
                elif ch in ("g", "G"):
                    self.gripper_grasp()
                elif ch in ("d", "D"):
                    self.discard()
                elif ch in ("q", "Q", "\x03"):
                    if self.recording:
                        self.get_logger().info("Deteniendo grabación antes de salir...")
                        self.call_service(self.cli_stop, "stop_episode")
                        self.recording = False
                    self.get_logger().info("Saliendo...")
                    break

        finally:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_settings)


def main(args=None):
    rclpy.init(args=args)
    node = EpisodeManagerPlace()
    try:
        node.run_keyboard_loop()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.destroy_node()
        except Exception:
            pass
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
