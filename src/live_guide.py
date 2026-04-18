"""
Módulo de comparación en tiempo real.

Flujo recomendado:
  1. Primero pre-computar poses: python main.py precompute -i video.mp4
  2. Luego practicar:           python main.py live -i video.mp4

Si existe el cache (.poses.pkl), solo corre MediaPipe en la cámara.
Si no existe, avisa y corre MediaPipe en ambos (más lento).
"""
import csv
import time
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from .comparator import PoseComparator
from .pose_cache import has_cache, load as load_cache
from .rotoscopy import apply_rotoscopy, SKELETON_CONNECTIONS
from .pose_extractor import landmark_to_pixel

_GREEN  = (0, 220, 80)
_RED    = (0, 60, 220)
_YELLOW = (0, 200, 220)
_WHITE  = (255, 255, 255)
_BLACK  = (0, 0, 0)
_CYAN   = (220, 220, 0)


# ---------------------------------------------------------------------------
# FASE 1 — Preview con velocidad real
# ---------------------------------------------------------------------------

def preview_guide(guide_video_path: str, model_complexity: int = 1) -> None:
    """
    Reproduce el video guía a velocidad real.
    Si hay cache de poses, dibuja el skeleton sin correr MediaPipe → velocidad original.
    Si no hay cache, corre MediaPipe en tiempo real (más lento).
    """
    cap = cv2.VideoCapture(str(guide_video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"No se encontró el video: {guide_video_path}")

    fps   = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    delay_ms = max(1, int(1000 / fps))

    cached = load_cache(guide_video_path)
    use_cache = cached is not None
    cached_poses = cached[0] if use_cache else None

    if not use_cache:
        print("  Aviso: sin cache de poses. Preview será más lento.")
        print("  Ejecuta: python main.py precompute -i <video> para acelerar.")

    window = "GUIA — ESC para empezar a practicar"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    mp_pose = mp.solutions.pose
    pose_ctx = mp_pose.Pose(
        static_image_mode=False, model_complexity=model_complexity,
        smooth_landmarks=True, enable_segmentation=True,
        smooth_segmentation=True,
        min_detection_confidence=0.5, min_tracking_confidence=0.5,
    ) if not use_cache else None

    frame_idx = 0
    t_start = time.time()

    try:
        while True:
            ret, bgr = cap.read()
            if not ret:
                end = np.zeros((height, width, 3), dtype=np.uint8)
                _put_centered(end, "Video completado", height // 2 - 20, 1.1, _GREEN)
                _put_centered(end, "Presiona ESC para practicar", height // 2 + 30, 0.7, _WHITE)
                cv2.imshow(window, end)
                cv2.waitKey(0)
                break

            if use_cache and frame_idx < len(cached_poses):
                lms = cached_poses[frame_idx]["landmarks"]
                annotated = bgr.copy()
                if lms:
                    from .rotoscopy import draw_skeleton
                    annotated = draw_skeleton(annotated, lms, width, height)
            else:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                results = pose_ctx.process(rgb)
                lms, seg = None, None
                if results.pose_landmarks:
                    lms = [{"x": lm.x, "y": lm.y, "z": lm.z, "visibility": lm.visibility}
                           for lm in results.pose_landmarks.landmark]
                if results.segmentation_mask is not None:
                    seg = results.segmentation_mask
                annotated = apply_rotoscopy(bgr, lms, seg, width, height, style="full")

            # Barra de progreso
            prog = int((frame_idx / max(total - 1, 1)) * width)
            cv2.rectangle(annotated, (0, height - 8), (prog, height), _CYAN, -1)

            secs = frame_idx / fps
            m, s = int(secs // 60), int(secs % 60)
            label = f"{'CACHE' if use_cache else 'LIVE'}  {m:02d}:{s:02d}  ESC=practicar"
            cv2.putText(annotated, label, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, _BLACK, 3, cv2.LINE_AA)
            cv2.putText(annotated, label, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, _WHITE, 1, cv2.LINE_AA)

            cv2.imshow(window, annotated)

            # Mantener velocidad real: dormir el tiempo restante del frame
            elapsed = time.time() - t_start
            target  = (frame_idx + 1) / fps
            wait = max(1, int((target - elapsed) * 1000))
            k = cv2.waitKey(wait) & 0xFF
            if k == 27 or k == ord('q'):
                break

            frame_idx += 1

    finally:
        cap.release()
        if pose_ctx:
            pose_ctx.close()
        cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
# FASE 2 — Comparación en tiempo real
# ---------------------------------------------------------------------------

def run_live_comparison(
    guide_video_path: str,
    camera_index: int = 0,
    model_complexity: int = 1,
    loop_guide: bool = True,
    record_path: str | None = None,
) -> None:
    """
    Split-screen en tiempo real: guía (izq) vs cámara (der).

    Con cache: solo 1 instancia de MediaPipe (cámara). Mucho más rápido.
    Sin cache: 2 instancias. Más lento pero funcional.

    Controles: ESPACIO = pausar | R = reiniciar | ESC / Q = salir
    """
    guide_path = Path(guide_video_path)
    if not guide_path.exists():
        raise FileNotFoundError(f"Video guía no encontrado: {guide_path}")

    # ---- Intentar cargar cache ----
    cached = load_cache(guide_video_path)
    use_cache = cached is not None
    if use_cache:
        cached_poses, guide_meta = cached
        g_fps    = guide_meta["fps"]
        g_w      = guide_meta["width"]
        g_h      = guide_meta["height"]
        g_total  = guide_meta["total_frames"]
        print(f"  Cache cargado: {len(cached_poses)} frames — solo 1 MediaPipe activo.")
    else:
        print("  Sin cache. Corriendo MediaPipe en guía Y cámara (más lento).")
        print("  Recomendado: python main.py precompute -i", guide_video_path)

    cap_guide = cv2.VideoCapture(str(guide_path))
    cap_cam   = cv2.VideoCapture(camera_index)

    if not cap_guide.isOpened():
        raise RuntimeError("No se pudo abrir el video guía.")
    if not cap_cam.isOpened():
        raise RuntimeError(f"No se pudo abrir la cámara {camera_index}.")

    if not use_cache:
        g_fps   = cap_guide.get(cv2.CAP_PROP_FPS) or 30.0
        g_w     = int(cap_guide.get(cv2.CAP_PROP_FRAME_WIDTH))
        g_h     = int(cap_guide.get(cv2.CAP_PROP_FRAME_HEIGHT))
        g_total = int(cap_guide.get(cv2.CAP_PROP_FRAME_COUNT))

    delay_ms = max(1, int(1000 / g_fps))
    panel_w, panel_h = g_w, g_h
    window_w, window_h = panel_w * 2, panel_h + 80

    # ---- Grabación ----
    writer = None
    csv_path = None
    score_log: list[dict] = []

    if record_path is not None:
        rec = Path(record_path)
        rec.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(rec), fourcc, g_fps, (window_w, window_h))
        if not writer.isOpened():
            print(f"  Advertencia: no se pudo crear {rec}")
            writer = None
        else:
            csv_path = rec.with_suffix(".csv")
            print(f"  Grabando en: {rec}")

    window = "PRACTICA — ESPACIO pausar | R reiniciar | ESC salir"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, min(window_w, 1600), min(window_h, 640))

    mp_pose = mp.solutions.pose
    comparator = PoseComparator(window=8)

    paused = False
    g_frame_idx = 0
    session_frame = 0
    t_session_start = time.time()

    last_guide_bgr   = np.zeros((panel_h, panel_w, 3), dtype=np.uint8)
    last_guide_lms   = None
    last_guide_frame = last_guide_bgr.copy()

    # Abrir contexto de MediaPipe (solo cámara si hay cache)
    cam_pose = mp_pose.Pose(
        static_image_mode=False, model_complexity=model_complexity,
        smooth_landmarks=True, enable_segmentation=False,
        min_detection_confidence=0.5, min_tracking_confidence=0.5,
    )
    guide_pose = None if use_cache else mp_pose.Pose(
        static_image_mode=False, model_complexity=model_complexity,
        smooth_landmarks=True, enable_segmentation=True,
        smooth_segmentation=True,
        min_detection_confidence=0.5, min_tracking_confidence=0.5,
    )

    try:
        while True:
            loop_t = time.time()

            # ---- Frame de la guía ----
            if not paused:
                if use_cache:
                    # Sincronizar por tiempo real transcurrido
                    elapsed = time.time() - t_session_start
                    target_idx = min(int(elapsed * g_fps), g_total - 1)
                    if target_idx != g_frame_idx:
                        cap_guide.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
                        g_frame_idx = target_idx

                    ret_g, bgr_guide = cap_guide.read()
                    if not ret_g:
                        if loop_guide:
                            t_session_start = time.time()
                            cap_guide.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            g_frame_idx = 0
                            comparator.reset()
                            ret_g, bgr_guide = cap_guide.read()
                        else:
                            bgr_guide = last_guide_bgr

                    if ret_g:
                        bgr_guide = cv2.resize(bgr_guide, (panel_w, panel_h))
                        lms = cached_poses[g_frame_idx]["landmarks"] if g_frame_idx < len(cached_poses) else None
                        last_guide_bgr = bgr_guide
                        last_guide_lms = lms
                        # Dibujar skeleton desde cache (sin MediaPipe)
                        if lms:
                            from .rotoscopy import draw_skeleton
                            last_guide_frame = draw_skeleton(bgr_guide.copy(), lms, panel_w, panel_h)
                        else:
                            last_guide_frame = bgr_guide.copy()
                        g_frame_idx += 1

                else:
                    # Sin cache: MediaPipe en la guía también
                    ret_g, bgr_guide = cap_guide.read()
                    if not ret_g:
                        if loop_guide:
                            cap_guide.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            g_frame_idx = 0
                            comparator.reset()
                            ret_g, bgr_guide = cap_guide.read()
                        else:
                            bgr_guide = last_guide_bgr

                    if ret_g:
                        bgr_guide = cv2.resize(bgr_guide, (panel_w, panel_h))
                        rgb_g = cv2.cvtColor(bgr_guide, cv2.COLOR_BGR2RGB)
                        res_g = guide_pose.process(rgb_g)
                        lms, seg = None, None
                        if res_g.pose_landmarks:
                            lms = [{"x": lm.x, "y": lm.y, "z": lm.z, "visibility": lm.visibility}
                                   for lm in res_g.pose_landmarks.landmark]
                        if res_g.segmentation_mask is not None:
                            seg = res_g.segmentation_mask
                        last_guide_bgr = bgr_guide
                        last_guide_lms = lms
                        last_guide_frame = apply_rotoscopy(bgr_guide, lms, seg, panel_w, panel_h, style="full")
                        g_frame_idx += 1

            guide_panel = last_guide_frame.copy()

            # ---- Frame de la cámara ----
            ret_c, bgr_cam = cap_cam.read()
            comparison = comparator.compare(None, None)

            if ret_c:
                bgr_cam = cv2.resize(bgr_cam, (panel_w, panel_h))
                bgr_cam = cv2.flip(bgr_cam, 1)
                rgb_c = cv2.cvtColor(bgr_cam, cv2.COLOR_BGR2RGB)
                res_c = cam_pose.process(rgb_c)
                cam_lms = None
                if res_c.pose_landmarks:
                    cam_lms = [{"x": lm.x, "y": lm.y, "z": lm.z, "visibility": lm.visibility}
                               for lm in res_c.pose_landmarks.landmark]

                comparison = comparator.compare(last_guide_lms, cam_lms)
                score_log.append({
                    "session_frame": session_frame,
                    "guide_frame":   g_frame_idx,
                    "time_s":        round(session_frame / g_fps, 3),
                    "score":         round(comparison["score"], 4),
                    "instant_score": round(comparison.get("instant_score", 0), 4),
                    "valid":         comparison["valid"],
                })

                cam_panel = _draw_feedback_skeleton(bgr_cam, cam_lms, panel_w, panel_h, comparison)
                _draw_score_overlay(cam_panel, comparison["score"], comparison["valid"])
            else:
                cam_panel = _placeholder(panel_w, panel_h, "Sin señal de cámara")

            # ---- Construir frame completo ----
            _label_panel(guide_panel, "GUIA", _CYAN)
            _label_panel(cam_panel, "TU", _GREEN)

            if g_total > 0:
                prog = int((g_frame_idx / g_total) * panel_w)
                cv2.rectangle(guide_panel, (0, panel_h - 6), (prog, panel_h), _CYAN, -1)

            top = np.hstack([guide_panel, cam_panel])
            hud = _build_hud(window_w, 80, g_frame_idx, g_total, g_fps, paused, use_cache)
            frame_out = np.vstack([top, hud])

            if writer is not None:
                _draw_rec_indicator(frame_out, session_frame)
                writer.write(frame_out)

            cv2.imshow(window, frame_out)
            session_frame += 1

            # Dormir el tiempo restante para mantener velocidad real
            spent = (time.time() - loop_t) * 1000
            k = cv2.waitKey(max(1, int(delay_ms - spent))) & 0xFF
            if k == 27 or k == ord('q'):
                break
            elif k == ord(' '):
                paused = not paused
                if not paused:
                    t_session_start = time.time() - (g_frame_idx / g_fps)
            elif k == ord('r'):
                cap_guide.set(cv2.CAP_PROP_POS_FRAMES, 0)
                g_frame_idx = 0
                t_session_start = time.time()
                comparator.reset()

    finally:
        cap_guide.release()
        cap_cam.release()
        cam_pose.close()
        if guide_pose:
            guide_pose.close()
        if writer:
            writer.release()
        cv2.destroyAllWindows()

    # Guardar CSV
    if csv_path and score_log:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["session_frame", "guide_frame", "time_s",
                                               "score", "instant_score", "valid"])
            w.writeheader()
            w.writerows(score_log)
        valid_scores = [r["score"] for r in score_log if r["valid"]]
        avg = sum(valid_scores) / len(valid_scores) if valid_scores else 0
        print(f"\nSesión guardada. Similitud promedio: {avg * 100:.1f}%")
        print(f"Video : {record_path}")
        print(f"CSV   : {csv_path}")


# ---------------------------------------------------------------------------
# Helpers de renderizado
# ---------------------------------------------------------------------------

def _draw_feedback_skeleton(frame, landmarks, width, height, comparison):
    result = frame.copy()
    if landmarks is None:
        return result
    joint_status = comparison.get("joint_status", {})
    thresh = 0.4
    for s, e in SKELETON_CONNECTIONS:
        if s >= len(landmarks) or e >= len(landmarks):
            continue
        if landmarks[s]["visibility"] < thresh or landmarks[e]["visibility"] < thresh:
            continue
        s_ok = joint_status.get(s, "hidden") == "ok"
        e_ok = joint_status.get(e, "hidden") == "ok"
        color = _GREEN if (s_ok and e_ok) else (_RED if not (s_ok or e_ok) else _YELLOW)
        cv2.line(result, landmark_to_pixel(landmarks[s], width, height),
                 landmark_to_pixel(landmarks[e], width, height), color, 3, cv2.LINE_AA)
    for i, lm in enumerate(landmarks):
        if lm["visibility"] < thresh:
            continue
        status = joint_status.get(i, "hidden")
        color = _GREEN if status == "ok" else (_RED if status == "off" else _YELLOW)
        cv2.circle(result, landmark_to_pixel(lm, width, height), 6, color, -1, cv2.LINE_AA)
    return result


def _draw_score_overlay(frame, score, valid):
    h, w = frame.shape[:2]
    if not valid:
        text, color = "Sin pose", _YELLOW
    else:
        pct = int(score * 100)
        text = f"{pct}%"
        color = _GREEN if pct >= 70 else (_YELLOW if pct >= 40 else _RED)
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 1.4, 2)
    x = w - tw - 14
    cv2.putText(frame, text, (x, 45), cv2.FONT_HERSHEY_DUPLEX, 1.4, _BLACK, 4, cv2.LINE_AA)
    cv2.putText(frame, text, (x, 45), cv2.FONT_HERSHEY_DUPLEX, 1.4, color, 2, cv2.LINE_AA)


def _label_panel(frame, text, color):
    cv2.putText(frame, text, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.0, _BLACK, 4, cv2.LINE_AA)
    cv2.putText(frame, text, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2, cv2.LINE_AA)


def _build_hud(width, height, frame_idx, total, fps, paused, cached):
    hud = np.full((height, width, 3), 30, dtype=np.uint8)
    secs = frame_idx / fps if fps > 0 else 0
    m, s = int(secs // 60), int(secs % 60)
    dur  = total / fps if fps > 0 else 0
    dm, ds = int(dur // 60), int(dur % 60)
    mode = "CACHE ⚡" if cached else "LIVE (sin cache)"
    estado = "PAUSADO — ESPACIO reanudar" if paused else "ESPACIO=pausar | R=reiniciar | ESC=salir"
    cv2.putText(hud, f"Guia: {m:02d}:{s:02d}/{dm:02d}:{ds:02d}  [{mode}]",
                (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, _WHITE, 1, cv2.LINE_AA)
    cv2.putText(hud, estado, (20, 58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, _YELLOW, 1, cv2.LINE_AA)
    if total > 0:
        bar_w = width - 40
        prog = int((frame_idx / total) * bar_w)
        cv2.rectangle(hud, (20, 66), (20 + bar_w, 72), (80, 80, 80), -1)
        cv2.rectangle(hud, (20, 66), (20 + prog, 72), _CYAN, -1)
    return hud


def _draw_rec_indicator(frame, frame_idx):
    h, w = frame.shape[:2]
    if (frame_idx // 15) % 2 == 0:
        cv2.circle(frame, (w - 24, h - 20), 7, (0, 0, 220), -1, cv2.LINE_AA)
        cv2.putText(frame, "REC", (w - 60, h - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 220), 2, cv2.LINE_AA)


def _placeholder(w, h, msg):
    img = np.zeros((h, w, 3), dtype=np.uint8)
    _put_centered(img, msg, h // 2, 0.8, _RED)
    return img


def _put_centered(frame, text, y, scale, color):
    h, w = frame.shape[:2]
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    x = max(0, (w - tw) // 2)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, _BLACK, 4, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)
