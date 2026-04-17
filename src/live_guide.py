"""
Módulo de comparación en tiempo real:
  1. preview_guide()   → reproduce el video guía completo con skeleton antes de empezar
  2. run_live_comparison() → split-screen cámara vs guía con score de similitud
     Opcionalmente graba la sesión en video + CSV de similitud por frame.
"""
import csv
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from .comparator import DANCE_JOINTS, compare_poses
from .rotoscopy import apply_rotoscopy, SKELETON_CONNECTIONS
from .pose_extractor import landmark_to_pixel

# Colores BGR
_GREEN = (0, 220, 80)
_RED = (0, 60, 220)
_YELLOW = (0, 200, 220)
_WHITE = (255, 255, 255)
_BLACK = (0, 0, 0)
_CYAN = (220, 220, 0)


# ---------------------------------------------------------------------------
# FASE 1 — Preview: reproduce el video guía completo
# ---------------------------------------------------------------------------

def preview_guide(guide_video_path: str, model_complexity: int = 1) -> None:
    """
    Reproduce el video guía completo con skeleton en pantalla.
    Presiona ESPACIO o ENTER para avanzar. ESC o Q para salir.
    """
    cap = cv2.VideoCapture(str(guide_video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"No se encontró el video: {guide_video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    delay_ms = max(1, int(1000 / fps))

    mp_pose = mp.solutions.pose
    window = "GUIA DE BAILE — Presiona ESC para empezar a practicar"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=model_complexity,
        smooth_landmarks=True,
        enable_segmentation=True,
        smooth_segmentation=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as pose:
        frame_idx = 0
        while True:
            ret, bgr = cap.read()
            if not ret:
                # Video terminado — mostrar mensaje final
                end_frame = np.zeros((height, width, 3), dtype=np.uint8)
                _put_centered(end_frame, "Video completado", height // 2 - 30, 1.2, _GREEN)
                _put_centered(end_frame, "Presiona ESC para practicar o Q para salir", height // 2 + 20, 0.7, _WHITE)
                cv2.imshow(window, end_frame)
                k = cv2.waitKey(0) & 0xFF
                break

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb)

            landmarks = None
            seg_mask = None
            if results.pose_landmarks:
                landmarks = [
                    {"x": lm.x, "y": lm.y, "z": lm.z, "visibility": lm.visibility}
                    for lm in results.pose_landmarks.landmark
                ]
            if results.segmentation_mask is not None:
                seg_mask = results.segmentation_mask

            annotated = apply_rotoscopy(bgr, landmarks, seg_mask, width, height, style="full")

            # Barra de progreso
            prog = int((frame_idx / max(total - 1, 1)) * width)
            cv2.rectangle(annotated, (0, height - 8), (prog, height), _CYAN, -1)

            # HUD
            secs = frame_idx / fps
            m, s = int(secs // 60), int(secs % 60)
            cv2.putText(annotated, f"{m:02d}:{s:02d} / {int(total/fps)//60:02d}:{int(total/fps)%60:02d}",
                        (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, _BLACK, 3, cv2.LINE_AA)
            cv2.putText(annotated, f"{m:02d}:{s:02d} / {int(total/fps)//60:02d}:{int(total/fps)%60:02d}",
                        (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, _WHITE, 1, cv2.LINE_AA)
            cv2.putText(annotated, "ESC = empezar a practicar",
                        (12, height - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, _YELLOW, 1, cv2.LINE_AA)

            cv2.imshow(window, annotated)
            k = cv2.waitKey(delay_ms) & 0xFF
            if k == 27 or k == ord('q'):
                break

            frame_idx += 1

    cap.release()
    cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
# FASE 2 — Comparación en tiempo real: split-screen guía | cámara
# ---------------------------------------------------------------------------

def run_live_comparison(
    guide_video_path: str,
    camera_index: int = 0,
    model_complexity: int = 1,
    loop_guide: bool = True,
    record_path: str | None = None,
) -> None:
    """
    Split-screen en tiempo real:
      Izquierda  = video guía con esqueleto
      Derecha    = cámara con esqueleto coloreado por similitud
      Centro     = score de similitud y barra de feedback

    Si record_path está definido, graba el split-screen completo en MP4
    y guarda un CSV con el score de similitud por frame.

    Controles:
      ESC / Q  → salir
      ESPACIO  → pausar / reanudar la guía
      R        → reiniciar el video guía
    """
    guide_path = Path(guide_video_path)
    if not guide_path.exists():
        raise FileNotFoundError(f"Video guía no encontrado: {guide_path}")

    cap_guide = cv2.VideoCapture(str(guide_path))
    cap_cam = cv2.VideoCapture(camera_index)

    if not cap_guide.isOpened():
        raise RuntimeError("No se pudo abrir el video guía.")
    if not cap_cam.isOpened():
        raise RuntimeError(f"No se pudo abrir la cámara (índice {camera_index}). "
                           "Verifica que esté conectada y no usada por otra app.")

    g_fps = cap_guide.get(cv2.CAP_PROP_FPS) or 30.0
    g_w = int(cap_guide.get(cv2.CAP_PROP_FRAME_WIDTH))
    g_h = int(cap_guide.get(cv2.CAP_PROP_FRAME_HEIGHT))
    g_total = int(cap_guide.get(cv2.CAP_PROP_FRAME_COUNT))
    delay_ms = max(1, int(1000 / g_fps))

    # Panel: cada mitad tiene el mismo tamaño; usamos el alto de la guía
    panel_w = g_w
    panel_h = g_h
    window_w = panel_w * 2
    window_h = panel_h + 80  # +80px para el HUD inferior

    window = "PRACTICA DE BAILE — ESC para salir | ESPACIO pausa | R reiniciar"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, min(window_w, 1600), min(window_h, 600))

    # ---- Configurar grabación ----
    writer = None
    csv_path = None
    score_log: list[dict] = []

    if record_path is not None:
        rec_path = Path(record_path)
        rec_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(rec_path), fourcc, g_fps, (window_w, window_h))
        if not writer.isOpened():
            print(f"Advertencia: no se pudo crear el archivo de grabación: {rec_path}")
            writer = None
        else:
            csv_path = rec_path.with_suffix(".csv")
            print(f"Grabando sesión en: {rec_path}")
            print(f"CSV de similitud en: {csv_path}\n")

    mp_pose = mp.solutions.pose
    paused = False
    g_frame_idx = 0
    session_frame = 0  # contador global de frames grabados
    last_guide_frame = np.zeros((panel_h, panel_w, 3), dtype=np.uint8)
    last_guide_landmarks = None

    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=model_complexity,
        smooth_landmarks=True,
        enable_segmentation=True,
        smooth_segmentation=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as pose_guide, mp_pose.Pose(
        static_image_mode=False,
        model_complexity=model_complexity,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as pose_cam:

        while True:
            # ---- Leer frame de la guía (solo si no está pausado) ----
            if not paused:
                ret_g, bgr_guide = cap_guide.read()
                if not ret_g:
                    if loop_guide:
                        cap_guide.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        g_frame_idx = 0
                        ret_g, bgr_guide = cap_guide.read()
                    else:
                        bgr_guide = last_guide_frame.copy()

                if ret_g:
                    bgr_guide = cv2.resize(bgr_guide, (panel_w, panel_h))
                    rgb_g = cv2.cvtColor(bgr_guide, cv2.COLOR_BGR2RGB)
                    res_g = pose_guide.process(rgb_g)

                    guide_landmarks = None
                    guide_mask = None
                    if res_g.pose_landmarks:
                        guide_landmarks = [
                            {"x": lm.x, "y": lm.y, "z": lm.z, "visibility": lm.visibility}
                            for lm in res_g.pose_landmarks.landmark
                        ]
                    if res_g.segmentation_mask is not None:
                        guide_mask = res_g.segmentation_mask

                    last_guide_frame = apply_rotoscopy(
                        bgr_guide, guide_landmarks, guide_mask,
                        panel_w, panel_h, style="full"
                    )
                    last_guide_landmarks = guide_landmarks
                    g_frame_idx += 1

            guide_panel = last_guide_frame.copy()

            # ---- Leer frame de la cámara ----
            ret_c, bgr_cam = cap_cam.read()
            if not ret_c:
                cam_panel = _placeholder(panel_w, panel_h, "Sin señal de cámara")
                cam_landmarks = None
            else:
                bgr_cam = cv2.resize(bgr_cam, (panel_w, panel_h))
                bgr_cam = cv2.flip(bgr_cam, 1)  # espejo para que sea más intuitivo
                rgb_c = cv2.cvtColor(bgr_cam, cv2.COLOR_BGR2RGB)
                res_c = pose_cam.process(rgb_c)

                cam_landmarks = None
                if res_c.pose_landmarks:
                    cam_landmarks = [
                        {"x": lm.x, "y": lm.y, "z": lm.z, "visibility": lm.visibility}
                        for lm in res_c.pose_landmarks.landmark
                    ]

                # Comparar poses
                comparison = compare_poses(last_guide_landmarks, cam_landmarks)

                # Registrar score para CSV
                score_log.append({
                    "session_frame": session_frame,
                    "guide_frame": g_frame_idx,
                    "time_s": round(session_frame / g_fps, 3),
                    "score": round(comparison["score"], 4),
                    "valid": comparison["valid"],
                })

                # Dibujar esqueleto de la cámara con colores de feedback
                cam_panel = _draw_feedback_skeleton(
                    bgr_cam, cam_landmarks, panel_w, panel_h, comparison
                )

                # Score en el panel de cámara
                _draw_score_overlay(cam_panel, comparison["score"], comparison["valid"])

            # ---- Construir frame completo ----
            # Etiquetas superiores
            _label_panel(guide_panel, "GUIA", _CYAN)
            _label_panel(cam_panel, "TU", _GREEN)

            # Barra de progreso en el panel guía
            if g_total > 0:
                prog = int((g_frame_idx / g_total) * panel_w)
                cv2.rectangle(guide_panel, (0, panel_h - 6), (prog, panel_h), _CYAN, -1)

            top_row = np.hstack([guide_panel, cam_panel])

            # HUD inferior
            hud = _build_hud(window_w, 80, g_frame_idx, g_total, g_fps, paused)

            frame_out = np.vstack([top_row, hud])

            # Indicador REC en la esquina inferior derecha
            if writer is not None:
                _draw_rec_indicator(frame_out, session_frame)
                writer.write(frame_out)

            cv2.imshow(window, frame_out)
            session_frame += 1

            k = cv2.waitKey(delay_ms) & 0xFF
            if k == 27 or k == ord('q'):
                break
            elif k == ord(' '):
                paused = not paused
            elif k == ord('r'):
                cap_guide.set(cv2.CAP_PROP_POS_FRAMES, 0)
                g_frame_idx = 0

    cap_guide.release()
    cap_cam.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()

    # Guardar CSV
    if csv_path is not None and score_log:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer_csv = csv.DictWriter(f, fieldnames=["session_frame", "guide_frame", "time_s", "score", "valid"])
            writer_csv.writeheader()
            writer_csv.writerows(score_log)
        avg = sum(r["score"] for r in score_log if r["valid"]) / max(1, sum(1 for r in score_log if r["valid"]))
        print(f"\nSesión guardada. Similitud promedio: {avg * 100:.1f}%")
        print(f"Video: {record_path}")
        print(f"CSV  : {csv_path}")


# ---------------------------------------------------------------------------
# Helpers de renderizado
# ---------------------------------------------------------------------------

def _draw_feedback_skeleton(
    frame: np.ndarray,
    landmarks: list[dict] | None,
    width: int,
    height: int,
    comparison: dict,
) -> np.ndarray:
    """Dibuja el esqueleto con colores verde/rojo según la similitud por joint."""
    result = frame.copy()
    if landmarks is None:
        return result

    joint_status = comparison.get("joint_status", {})
    visibility_threshold = 0.4

    # Huesos
    for start_idx, end_idx in SKELETON_CONNECTIONS:
        if start_idx >= len(landmarks) or end_idx >= len(landmarks):
            continue
        lm_s = landmarks[start_idx]
        lm_e = landmarks[end_idx]
        if lm_s["visibility"] < visibility_threshold or lm_e["visibility"] < visibility_threshold:
            continue

        s_ok = joint_status.get(start_idx, "hidden") == "ok"
        e_ok = joint_status.get(end_idx, "hidden") == "ok"
        color = _GREEN if (s_ok and e_ok) else (_RED if not s_ok or not e_ok else _YELLOW)

        pt_s = landmark_to_pixel(lm_s, width, height)
        pt_e = landmark_to_pixel(lm_e, width, height)
        cv2.line(result, pt_s, pt_e, color, 3, cv2.LINE_AA)

    # Joints
    for idx, lm in enumerate(landmarks):
        if lm["visibility"] < visibility_threshold:
            continue
        status = joint_status.get(idx, "hidden")
        color = _GREEN if status == "ok" else (_RED if status == "off" else _YELLOW)
        pt = landmark_to_pixel(lm, width, height)
        cv2.circle(result, pt, 6, color, -1, cv2.LINE_AA)

    return result


def _draw_score_overlay(frame: np.ndarray, score: float, valid: bool) -> None:
    """Dibuja el porcentaje de similitud en la esquina superior derecha del panel."""
    h, w = frame.shape[:2]
    if not valid:
        text = "Sin pose"
        color = _YELLOW
    else:
        pct = int(score * 100)
        text = f"{pct}%"
        color = _GREEN if pct >= 70 else (_YELLOW if pct >= 40 else _RED)

    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 1.4, 2)
    x = w - tw - 14
    cv2.putText(frame, text, (x, 45), cv2.FONT_HERSHEY_DUPLEX, 1.4, _BLACK, 4, cv2.LINE_AA)
    cv2.putText(frame, text, (x, 45), cv2.FONT_HERSHEY_DUPLEX, 1.4, color, 2, cv2.LINE_AA)


def _label_panel(frame: np.ndarray, text: str, color: tuple) -> None:
    cv2.putText(frame, text, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.0, _BLACK, 4, cv2.LINE_AA)
    cv2.putText(frame, text, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2, cv2.LINE_AA)


def _build_hud(width: int, height: int, frame_idx: int, total: int, fps: float, paused: bool) -> np.ndarray:
    hud = np.full((height, width, 3), 30, dtype=np.uint8)
    secs = frame_idx / fps if fps > 0 else 0
    m, s = int(secs // 60), int(secs % 60)
    dur_s = total / fps if fps > 0 else 0
    dm, ds = int(dur_s // 60), int(dur_s % 60)

    estado = "PAUSADO — ESPACIO para reanudar" if paused else "ESPACIO = pausar | R = reiniciar | ESC = salir"
    cv2.putText(hud, f"Guia: {m:02d}:{s:02d} / {dm:02d}:{ds:02d}",
                (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, _WHITE, 1, cv2.LINE_AA)
    cv2.putText(hud, estado,
                (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.6, _YELLOW, 1, cv2.LINE_AA)

    # Mini barra de progreso
    if total > 0:
        bar_w = width - 40
        prog = int((frame_idx / total) * bar_w)
        cv2.rectangle(hud, (20, 48), (20 + bar_w, 54), (80, 80, 80), -1)
        cv2.rectangle(hud, (20, 48), (20 + prog, 54), _CYAN, -1)

    return hud


def _draw_rec_indicator(frame: np.ndarray, frame_idx: int) -> None:
    """Dibuja un punto rojo parpadeante con 'REC' en la esquina inferior derecha."""
    h, w = frame.shape[:2]
    # Parpadea cada 15 frames (~0.5 s a 30fps)
    if (frame_idx // 15) % 2 == 0:
        cx, cy = w - 24, h - 20
        cv2.circle(frame, (cx, cy), 7, (0, 0, 220), -1, cv2.LINE_AA)
        cv2.putText(frame, "REC", (w - 60, h - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 220), 2, cv2.LINE_AA)


def _placeholder(w: int, h: int, msg: str) -> np.ndarray:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    _put_centered(img, msg, h // 2, 0.8, _RED)
    return img


def _put_centered(frame: np.ndarray, text: str, y: int, scale: float, color: tuple) -> None:
    h, w = frame.shape[:2]
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    x = max(0, (w - tw) // 2)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, _BLACK, 4, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)
