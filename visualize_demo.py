#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path
import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.animation import FuncAnimation

# ── Configuración Estética ──────────────────────────────────────────────────
JOINT_COLORS = plt.cm.viridis(np.linspace(0, 1, 7))
plt.style.use('dark_background') # Estilo moderno

def load_frames_from_dir(dir_path: Path):
    """Carga imágenes .jpg de una carpeta y las devuelve como lista de arrays RGB."""
    if not dir_path.exists():
        return []
    img_paths = sorted(dir_path.glob("*.jpg"))
    frames = []
    for p in img_paths:
        img = cv2.imread(str(p))
        if img is not None:
            frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    return frames

def visualize(task_dir: Path, episode_idx: int):
    task_dir = Path(task_dir).expanduser()
    ep_dir = task_dir / "episodes" / f"episode_{episode_idx:04d}"

    if not ep_dir.exists():
        sys.exit(f"Error: No existe el episodio {episode_idx} en {task_dir}")

    # 1. Cargar Datos
    traj_path = ep_dir / "traj.npz"
    data = np.load(traj_path, allow_pickle=True)

    timestamps = data['timestamps']
    q = data['q']          # (T, 7)
    gripper = data['gripper'] # (T,)
    T = len(timestamps)

    # 2. Cargar Imágenes (Tu recorder guarda en 'cam0_256')
    frames = load_frames_from_dir(ep_dir / "cam0_256")
    if not frames:
        sys.exit(f"No se encontraron imágenes en {ep_dir / 'cam0_256'}")

    # 3. Configurar Layout (Dashboard)
    fig = plt.figure(figsize=(16, 9), constrained_layout=True)
    gs = gridspec.GridSpec(2, 2, figure=fig, width_ratios=[1, 1.2])

    # --- Columna Izquierda: Video ---
    ax_video = fig.add_subplot(gs[:, 0])
    ax_video.axis("off")
    im_video = ax_video.imshow(frames[0])
    txt_time = ax_video.text(0.02, 0.95, "", transform=ax_video.transAxes,
                            bbox=dict(facecolor='black', alpha=0.5))

    # --- Columna Derecha: Gráficas ---
    # Joints
    ax_q = fig.add_subplot(gs[0, 1])
    lines_q = []
    for i in range(7):
        l, = ax_q.plot(timestamps - timestamps[0], np.degrees(q[:, i]),
                       color=JOINT_COLORS[i], label=f"q{i+1}", lw=1.5)
        lines_q.append(l)
    ax_q.set_title("Articulaciones del Brazo", color='white')
    ax_q.set_ylabel("Grados (°)")
    ax_q.legend(loc='upper right', ncol=4, fontsize='x-small')
    ax_q.grid(True, alpha=0.2)
    vline_q = ax_q.axvline(0, color='red', linestyle='--')

    # Gripper
    ax_g = fig.add_subplot(gs[1, 1])
    ax_g.plot(timestamps - timestamps[0], gripper, color='cyan', lw=2)
    ax_g.set_title("Apertura Gripper", color='white')
    ax_g.set_ylabel("Metros / Apertura")
    ax_g.set_xlabel("Tiempo (s)")
    ax_g.grid(True, alpha=0.2)
    vline_g = ax_g.axvline(0, color='red', linestyle='--')

    # 4. Función de Animación
    def update(frame_idx):
        # Sincronizar índice (por si los arrays tienen longitudes ligeramente distintas)
        idx = min(frame_idx, T - 1)
        rel_time = timestamps[idx] - timestamps[0]

        # Actualizar Imagen
        im_video.set_data(frames[min(frame_idx, len(frames)-1)])
        txt_time.set_text(f"Tiempo: {rel_time:.2f}s | Frame: {frame_idx}")

        # Actualizar Líneas de progreso
        vline_q.set_xdata([rel_time, rel_time])
        vline_g.set_xdata([rel_time, rel_time])

        return [im_video, vline_q, vline_g, txt_time]

    # Calcular intervalo basado en el recorder (10Hz por defecto = 100ms)
    hz = 10.0 # Puedes intentar leer esto de traj.npz si lo guardaste
    anim = FuncAnimation(fig, update, frames=max(T, len(frames)),
                         interval=1000/hz, blit=True)

    plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task_dir", help="Directorio base de la tarea")
    parser.add_argument("--episode", "-e", type=int, default=0, help="ID del episodio")
    args = parser.parse_args()

    visualize(args.task_dir, args.episode)