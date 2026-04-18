"""
Menú principal visual — Guía de Baile con IA.

Ejecutar con:
  python menu.py
"""
import csv
import subprocess
import sys
import threading
from pathlib import Path

import customtkinter as ctk
from tkinter import filedialog, messagebox

# ── Tema global ────────────────────────────────────────────────────────────
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

_PYTHON = Path("venv/Scripts/python.exe")
if not _PYTHON.exists():
    _PYTHON = Path(sys.executable)

_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


# ── Helpers ────────────────────────────────────────────────────────────────

def _videos_in(folder: str) -> list[Path]:
    p = Path(folder)
    if not p.exists():
        return []
    return sorted(v for v in p.rglob("*") if v.suffix.lower() in _VIDEO_EXTS)


_active_proc: subprocess.Popen | None = None


def _run_bg(args: list[str], on_done=None) -> subprocess.Popen | None:
    """Lanza main.py en un hilo separado. Guarda el proceso en _active_proc."""
    global _active_proc
    if _active_proc is not None and _active_proc.poll() is None:
        return None  # ya hay uno corriendo
    proc = subprocess.Popen([str(_PYTHON), "main.py"] + args)
    _active_proc = proc

    def _watch():
        proc.wait()
        global _active_proc
        if _active_proc is proc:
            _active_proc = None
        if on_done:
            on_done()
    threading.Thread(target=_watch, daemon=True).start()
    return proc


def _kill_active() -> bool:
    """Termina el proceso activo si existe. Retorna True si había uno."""
    global _active_proc
    if _active_proc is not None and _active_proc.poll() is None:
        _active_proc.terminate()
        try:
            _active_proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            _active_proc.kill()
        _active_proc = None
        return True
    return False


def _is_busy() -> bool:
    return _active_proc is not None and _active_proc.poll() is None


def _has_pose_cache(video_path: Path) -> bool:
    cache = video_path.parent / (video_path.stem + ".poses.pkl")
    return cache.exists()


def _dataset_size_mb(path: str) -> float | None:
    p = Path(path)
    if not p.exists():
        return None
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e6


# ══════════════════════════════════════════════════════════════════════════
# Ventana principal
# ══════════════════════════════════════════════════════════════════════════

class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Guía de Baile con IA")
        self.geometry("900x640")
        self.minsize(820, 580)
        self.resizable(True, True)

        self._selected_video: str | None = None
        self._build_ui()
        self._refresh_videos()
        self._refresh_datasets()
        self._refresh_replays()

    # ── Layout ────────────────────────────────────────────────────────────

    def _build_ui(self):
        self.grid_columnconfigure(0, weight=2)
        self.grid_columnconfigure(1, weight=3)
        self.grid_rowconfigure(1, weight=1)

        # ── Header ──
        hdr = ctk.CTkFrame(self, corner_radius=0, fg_color="#1a1a2e")
        hdr.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 2))
        ctk.CTkLabel(
            hdr, text="🎭  GUÍA DE BAILE CON IA",
            font=ctk.CTkFont(size=22, weight="bold"),
            text_color="#e0e0ff",
        ).pack(side="left", padx=20, pady=12)
        ctk.CTkLabel(
            hdr, text="MediaPipe Pose · Rotoscopía · Comparación en tiempo real",
            font=ctk.CTkFont(size=12), text_color="#888899",
        ).pack(side="left", padx=4, pady=12)

        # ── Panel izquierdo ──
        left = ctk.CTkFrame(self, corner_radius=10)
        left.grid(row=1, column=0, sticky="nsew", padx=(12, 6), pady=6)
        left.grid_rowconfigure(1, weight=2)
        left.grid_rowconfigure(3, weight=1)
        left.grid_columnconfigure(0, weight=1)

        self._build_video_panel(left)
        self._build_dataset_panel(left)

        # ── Panel derecho ──
        right = ctk.CTkFrame(self, corner_radius=10)
        right.grid(row=1, column=1, sticky="nsew", padx=(6, 12), pady=6)
        right.grid_rowconfigure(0, weight=1)
        right.grid_columnconfigure(0, weight=1)

        self._build_actions_panel(right)

        # ── Barra de progreso + Cancelar ──
        prog_bar = ctk.CTkFrame(self, corner_radius=0, fg_color="transparent")
        prog_bar.grid(row=2, column=0, columnspan=2, sticky="ew", padx=12, pady=(2, 0))
        prog_bar.grid_columnconfigure(1, weight=1)

        self._status_var = ctk.StringVar(value="Listo.")
        ctk.CTkLabel(
            prog_bar, textvariable=self._status_var,
            font=ctk.CTkFont(size=11), text_color="#888899",
            anchor="w",
        ).grid(row=0, column=0, sticky="w")

        self._progress = ctk.CTkProgressBar(prog_bar, mode="indeterminate", height=8)
        self._progress.grid(row=0, column=1, sticky="ew", padx=(8, 6))
        self._progress.set(0)

        self._cancel_btn = ctk.CTkButton(
            prog_bar, text="✕ Cancelar", width=90, height=24,
            font=ctk.CTkFont(size=11), fg_color="#7f1d1d",
            hover_color="#991b1b", command=self._cancel,
            state="disabled",
        )
        self._cancel_btn.grid(row=0, column=2, pady=(0, 4))

    def _build_video_panel(self, parent):
        ctk.CTkLabel(
            parent, text="📁  Videos disponibles",
            font=ctk.CTkFont(size=13, weight="bold"),
        ).grid(row=0, column=0, sticky="w", padx=12, pady=(10, 4))

        self._video_list = ctk.CTkScrollableFrame(parent, corner_radius=8, height=180)
        self._video_list.grid(row=1, column=0, sticky="nsew", padx=10, pady=(0, 4))
        self._video_list.grid_columnconfigure(0, weight=1)

        btn_row = ctk.CTkFrame(parent, fg_color="transparent")
        btn_row.grid(row=2, column=0, sticky="ew", padx=10, pady=(0, 6))
        ctk.CTkButton(
            btn_row, text="+ Agregar video", width=130, height=28,
            font=ctk.CTkFont(size=12),
            command=self._browse_video,
        ).pack(side="left")
        ctk.CTkButton(
            btn_row, text="↺ Actualizar", width=110, height=28,
            font=ctk.CTkFont(size=12), fg_color="transparent",
            border_width=1, text_color="#aaaacc",
            command=self._refresh_videos,
        ).pack(side="left", padx=6)

    def _build_dataset_panel(self, parent):
        ctk.CTkLabel(
            parent, text="🗄  Datasets descargados",
            font=ctk.CTkFont(size=13, weight="bold"),
        ).grid(row=3, column=0, sticky="w", padx=12, pady=(6, 4))

        self._dataset_frame = ctk.CTkScrollableFrame(parent, corner_radius=8, height=120)
        self._dataset_frame.grid(row=4, column=0, sticky="nsew", padx=10, pady=(0, 4))
        self._dataset_frame.grid_columnconfigure(0, weight=1)

        ctk.CTkButton(
            parent, text="⬇  Descargar datasets", height=30,
            font=ctk.CTkFont(size=12),
            command=self._open_downloader,
        ).grid(row=5, column=0, sticky="ew", padx=10, pady=(0, 10))

    def _build_actions_panel(self, parent):
        parent.grid_columnconfigure(0, weight=1)
        for i in range(20):
            parent.grid_rowconfigure(i, weight=0)
        parent.grid_rowconfigure(99, weight=1)  # spacer

        ctk.CTkLabel(
            parent, text="⚡  Acciones",
            font=ctk.CTkFont(size=13, weight="bold"),
        ).grid(row=0, column=0, sticky="w", padx=16, pady=(12, 8))

        # ── Acción 1: Generar guía ──
        self._build_action_card(
            parent, row=1,
            icon="🎬", title="Generar video guía",
            desc="Crea un MP4 con esqueleto/silueta superpuesto",
            btn_text="Generar", btn_color="#2563eb",
            command=self._action_generar,
        )

        # ── Acción 2: Pre-calcular poses ──
        self._build_action_card(
            parent, row=2,
            icon="⚡", title="Pre-calcular poses",
            desc="Extrae poses del video una sola vez — hace el modo live más rápido",
            btn_text="Pre-calcular", btn_color="#7c3aed",
            command=self._action_precalcular,
        )

        # ── Acción 3: Preview ──
        self._build_action_card(
            parent, row=3,
            icon="▶", title="Ver video guía completo",
            desc="Reproduce el video con skeleton para estudiar los pasos",
            btn_text="Ver preview", btn_color="#0369a1",
            command=self._action_preview,
        )

        # ── Acción 4: Practicar ──
        self._build_action_card(
            parent, row=4,
            icon="🤸", title="Practicar en tiempo real",
            desc="Cámara vs guía — muestra la diferencia por articulación",
            btn_text="Practicar", btn_color="#059669",
            command=self._action_practicar,
        )

        # ── Repeticiones ──
        ctk.CTkLabel(
            parent, text="📹  Repeticiones grabadas",
            font=ctk.CTkFont(size=13, weight="bold"),
        ).grid(row=5, column=0, sticky="w", padx=16, pady=(14, 4))

        self._replay_frame = ctk.CTkScrollableFrame(parent, corner_radius=8, height=120)
        self._replay_frame.grid(row=6, column=0, sticky="ew", padx=12, pady=(0, 8))
        self._replay_frame.grid_columnconfigure(0, weight=1)

        # ── Opciones de práctica ──
        opts = ctk.CTkFrame(parent, fg_color="#1e1e2e", corner_radius=8)
        opts.grid(row=7, column=0, sticky="ew", padx=12, pady=(0, 10))
        opts.grid_columnconfigure((0, 1), weight=1)

        ctk.CTkLabel(opts, text="Opciones de práctica",
                     font=ctk.CTkFont(size=11, weight="bold"),
                     text_color="#8888aa").grid(
            row=0, column=0, columnspan=2, sticky="w", padx=10, pady=(6, 2))

        self._opt_preview = ctk.CTkCheckBox(opts, text="Ver video antes de practicar",
                                            font=ctk.CTkFont(size=11))
        self._opt_preview.select()
        self._opt_preview.grid(row=1, column=0, sticky="w", padx=10, pady=2)

        self._opt_record = ctk.CTkCheckBox(opts, text="Grabar la sesión",
                                           font=ctk.CTkFont(size=11))
        self._opt_record.select()
        self._opt_record.grid(row=1, column=1, sticky="w", padx=10, pady=2)

        self._opt_loop = ctk.CTkCheckBox(opts, text="Repetir guía en bucle",
                                         font=ctk.CTkFont(size=11))
        self._opt_loop.select()
        self._opt_loop.grid(row=2, column=0, sticky="w", padx=10, pady=(2, 6))

        # estilo y fondo en la misma fila
        style_row = ctk.CTkFrame(opts, fg_color="transparent")
        style_row.grid(row=3, column=0, columnspan=2, sticky="ew", padx=10, pady=(0, 6))
        ctk.CTkLabel(style_row, text="Estilo:", font=ctk.CTkFont(size=11)).pack(side="left")
        self._opt_style = ctk.CTkOptionMenu(
            style_row, values=["full", "skeleton_only", "silhouette_only"],
            width=140, font=ctk.CTkFont(size=11))
        self._opt_style.pack(side="left", padx=6)
        ctk.CTkLabel(style_row, text="Fondo:", font=ctk.CTkFont(size=11)).pack(side="left", padx=(8, 0))
        self._opt_bg = ctk.CTkOptionMenu(
            style_row, values=["black", "original", "blur"],
            width=100, font=ctk.CTkFont(size=11))
        self._opt_bg.pack(side="left", padx=6)

    # Hover colors más oscuros para cada color de botón
    _HOVER = {
        "#2563eb": "#1d4ed8",
        "#0369a1": "#075985",
        "#059669": "#047857",
        "#7c3aed": "#6d28d9",
    }

    def _build_action_card(self, parent, row, icon, title, desc, btn_text, btn_color, command):
        card = ctk.CTkFrame(parent, corner_radius=8, fg_color="#1e1e2e")
        card.grid(row=row, column=0, sticky="ew", padx=12, pady=3)
        card.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(card, text=icon, font=ctk.CTkFont(size=22)).grid(
            row=0, column=0, rowspan=2, padx=(12, 8), pady=8)
        ctk.CTkLabel(card, text=title, font=ctk.CTkFont(size=13, weight="bold"),
                     anchor="w").grid(row=0, column=1, sticky="w", pady=(8, 0))
        ctk.CTkLabel(card, text=desc, font=ctk.CTkFont(size=11),
                     text_color="#888899", anchor="w", wraplength=320).grid(
            row=1, column=1, sticky="w", pady=(0, 8))
        ctk.CTkButton(
            card, text=btn_text, width=110, height=30,
            font=ctk.CTkFont(size=12, weight="bold"),
            fg_color=btn_color,
            hover_color=self._HOVER.get(btn_color, "#1d4ed8"),
            command=command,
        ).grid(row=0, column=2, rowspan=2, padx=12)

    # ── Datos ──────────────────────────────────────────────────────────────

    def _refresh_videos(self):
        for w in self._video_list.winfo_children():
            w.destroy()
        videos = _videos_in("assets")
        if not videos:
            ctk.CTkLabel(self._video_list,
                         text="Sin videos en assets/\nAgrega un MP4 para empezar.",
                         text_color="#666677", font=ctk.CTkFont(size=11),
                         justify="center").pack(pady=20)
            return
        for v in videos:
            self._add_video_row(v)

    def _add_video_row(self, v: Path):
        row = ctk.CTkFrame(self._video_list, corner_radius=6, fg_color="#16213e")
        row.pack(fill="x", pady=2, padx=2)
        row.grid_columnconfigure(1, weight=1)

        # Indicador de selección
        sel_dot = ctk.CTkLabel(row, text="●", font=ctk.CTkFont(size=10),
                               text_color="#2563eb", width=16)
        sel_dot.grid(row=0, column=0, padx=(6, 0))
        sel_dot.configure(text_color="#333355")  # apagado por defecto

        size_mb = v.stat().st_size / 1_048_576
        ctk.CTkLabel(row, text=v.name, font=ctk.CTkFont(size=12),
                     anchor="w").grid(row=0, column=1, sticky="w", padx=6, pady=4)
        ctk.CTkLabel(row, text=f"{size_mb:.1f} MB",
                     font=ctk.CTkFont(size=10), text_color="#555566",
                     anchor="e").grid(row=0, column=2, padx=4)

        cached = _has_pose_cache(v)
        ctk.CTkLabel(
            row,
            text="⚡" if cached else "◌",
            font=ctk.CTkFont(size=11),
            text_color="#22c55e" if cached else "#444455",
            width=18,
        ).grid(row=0, column=3, padx=(0, 6))

        def _select(path=str(v), dot=sel_dot, r=row):
            self._selected_video = path
            # Resetear todos los dots
            for child in self._video_list.winfo_children():
                for w in child.winfo_children():
                    if isinstance(w, ctk.CTkLabel) and w.cget("text") == "●":
                        w.configure(text_color="#333355")
                        child.configure(fg_color="#16213e")
            dot.configure(text_color="#2563eb")
            r.configure(fg_color="#1a2a4e")
            self._set_status(f"Video seleccionado: {Path(path).name}")

        row.bind("<Button-1>", lambda e, s=_select: s())
        for child in row.winfo_children():
            child.bind("<Button-1>", lambda e, s=_select: s())

    def _refresh_datasets(self):
        for w in self._dataset_frame.winfo_children():
            w.destroy()
        datasets = [
            ("AIST++", "datasets/aist_plusplus", "CC BY 4.0"),
            ("Let's Dance", "datasets/lets_dance", "Academic"),
            ("Everybody Dance Now", "datasets/everybody_dance_now", "Consent"),
        ]
        for name, path, lic in datasets:
            mb = _dataset_size_mb(path)
            row = ctk.CTkFrame(self._dataset_frame, corner_radius=4, fg_color="#0d1b2a")
            row.pack(fill="x", pady=1, padx=2)
            if mb is not None:
                icon, color = "✓", "#22c55e"
                info = f"{mb:.0f} MB"
            else:
                icon, color = "✗", "#ef4444"
                info = "No descargado"
            ctk.CTkLabel(row, text=icon, text_color=color,
                         font=ctk.CTkFont(size=12, weight="bold"), width=20).pack(side="left", padx=6)
            ctk.CTkLabel(row, text=name, font=ctk.CTkFont(size=11),
                         anchor="w").pack(side="left")
            ctk.CTkLabel(row, text=f"  {lic}", font=ctk.CTkFont(size=10),
                         text_color="#555566").pack(side="left")
            ctk.CTkLabel(row, text=info, font=ctk.CTkFont(size=10),
                         text_color="#888899", anchor="e").pack(side="right", padx=8)

    def _refresh_replays(self):
        for w in self._replay_frame.winfo_children():
            w.destroy()
        replays = [v for v in _videos_in("output") if v.stem.startswith("replay_")]
        if not replays:
            ctk.CTkLabel(self._replay_frame,
                         text="Sin repeticiones grabadas todavía.",
                         text_color="#666677", font=ctk.CTkFont(size=11)).pack(pady=16)
            return
        for v in sorted(replays, reverse=True):  # más recientes primero
            self._add_replay_row(v)

    def _add_replay_row(self, v: Path):
        row = ctk.CTkFrame(self._replay_frame, corner_radius=6, fg_color="#0d1b2a")
        row.pack(fill="x", pady=2, padx=2)
        row.grid_columnconfigure(1, weight=1)

        # Leer score del CSV
        csv_path = v.with_suffix(".csv")
        avg_text = ""
        avg_color = "#888899"
        if csv_path.exists():
            try:
                with open(csv_path) as f:
                    rows = list(csv.DictReader(f))
                vals = [float(r["score"]) for r in rows if r.get("valid") == "True"]
                if vals:
                    avg = sum(vals) / len(vals)
                    avg_text = f"{avg * 100:.0f}%"
                    avg_color = "#22c55e" if avg >= 0.7 else ("#eab308" if avg >= 0.4 else "#ef4444")
            except Exception:
                pass

        ctk.CTkLabel(row, text="📹", font=ctk.CTkFont(size=13)).grid(
            row=0, column=0, padx=(8, 4), pady=4)
        # Nombre: replay_YYYYMMDD_HHMMSS → "DD/MM/YYYY HH:MM"
        name = v.stem
        try:
            parts = name.split("_")
            d, t = parts[1], parts[2]
            display = f"{d[6:8]}/{d[4:6]}/{d[:4]}  {t[:2]}:{t[2:4]}"
        except Exception:
            display = name
        ctk.CTkLabel(row, text=display, font=ctk.CTkFont(size=11),
                     anchor="w").grid(row=0, column=1, sticky="w", padx=4)

        if avg_text:
            ctk.CTkLabel(row, text=avg_text, font=ctk.CTkFont(size=12, weight="bold"),
                         text_color=avg_color, width=44).grid(row=0, column=2, padx=4)

        ctk.CTkButton(
            row, text="▶", width=32, height=26,
            font=ctk.CTkFont(size=11),
            fg_color="#1d4ed8", hover_color="#2563eb",
            command=lambda p=str(v): self._play_replay(p),
        ).grid(row=0, column=3, padx=(4, 8))

    # ── Acciones ──────────────────────────────────────────────────────────

    def _require_video(self) -> str | None:
        if self._selected_video and Path(self._selected_video).exists():
            return self._selected_video
        # intentar seleccionar automáticamente el primero
        videos = _videos_in("assets")
        if videos:
            self._selected_video = str(videos[0])
            return self._selected_video
        messagebox.showwarning(
            "Sin video",
            "Selecciona un video de la lista o agrégalo en assets/",
        )
        return None

    # ── Estado ocupado / libre ────────────────────────────────────────────

    def _set_busy(self, msg: str) -> None:
        self._set_status(msg)
        self._progress.start()
        self._cancel_btn.configure(state="normal")

    def _set_idle(self, msg: str = "Listo.") -> None:
        self._set_status(msg)
        self._progress.stop()
        self._progress.set(0)
        self._cancel_btn.configure(state="disabled")

    def _cancel(self) -> None:
        if _kill_active():
            self.after(100, lambda: self._set_idle("Proceso cancelado."))

    # ── Acciones ──────────────────────────────────────────────────────────

    def _action_generar(self):
        if _is_busy():
            messagebox.showinfo("En progreso", "Espera a que termine el proceso actual\no presiona Cancelar.")
            return
        video = self._require_video()
        if not video:
            return
        out = Path("output") / (Path(video).stem + "_guia.mp4")
        style = self._opt_style.get()
        bg = self._opt_bg.get()
        self._set_busy(f"Generando guía de '{Path(video).name}'…  (puede tardar varios minutos)")
        _run_bg(
            ["generate", "-i", video, "-o", str(out), "--style", style, "--background", bg],
            on_done=lambda: self.after(100, lambda: (
                self._set_idle(f"Guía guardada en {out}"),
                self._refresh_replays(),
            )),
        )

    def _action_precalcular(self):
        if _is_busy():
            messagebox.showinfo("En progreso", "Espera a que termine el proceso actual\no presiona Cancelar.")
            return
        video = self._require_video()
        if not video:
            return
        self._set_busy(f"Pre-calculando poses de '{Path(video).name}'…  (puede tardar varios minutos)")
        _run_bg(
            ["precompute", "-i", video],
            on_done=lambda: self.after(100, lambda: (
                self._set_idle("Poses pre-calculadas. ¡El modo live será más rápido!"),
                self._refresh_videos(),
            )),
        )

    def _action_preview(self):
        if _is_busy():
            messagebox.showinfo("En progreso", "Espera a que termine el proceso actual\no presiona Cancelar.")
            return
        video = self._require_video()
        if not video:
            return
        self._set_busy(f"Reproduciendo '{Path(video).name}'…  (cierra la ventana del video para terminar)")
        _run_bg(
            ["preview", "-i", video],
            on_done=lambda: self.after(100, lambda: self._set_idle()),
        )

    def _action_practicar(self):
        if _is_busy():
            messagebox.showinfo("En progreso", "Espera a que termine el proceso actual\no presiona Cancelar.")
            return
        video = self._require_video()
        if not video:
            return
        args = ["live", "-i", video]
        if self._opt_preview.get():
            args.append("--with-preview")
        if self._opt_record.get():
            args.append("--record")
        if not self._opt_loop.get():
            args.append("--no-loop")
        self._set_busy("Práctica en tiempo real activa…  (ESC en la ventana del video para terminar)")
        _run_bg(args, on_done=lambda: self.after(100, lambda: (
            self._set_idle("Sesión finalizada."),
            self._refresh_replays(),
        )))

    def _play_replay(self, path: str):
        self._set_status(f"Reproduciendo {Path(path).name}…")
        threading.Thread(
            target=lambda: subprocess.run([
                str(_PYTHON), "-c",
                f"import cv2; cap=cv2.VideoCapture(r'{path}'); "
                "cv2.namedWindow('Repeticion - ESC para cerrar', cv2.WINDOW_NORMAL);\n"
                "fps=cap.get(cv2.CAP_PROP_FPS) or 30\n"
                "while True:\n"
                "    r,f=cap.read()\n"
                "    if not r: break\n"
                "    cv2.imshow('Repeticion - ESC para cerrar', f)\n"
                "    if cv2.waitKey(int(1000/fps))&0xFF==27: break\n"
                "cap.release(); cv2.destroyAllWindows()"
            ]),
            daemon=True,
        ).start()

    def _browse_video(self):
        path = filedialog.askopenfilename(
            title="Seleccionar video de baile",
            filetypes=[("Videos", "*.mp4 *.avi *.mov *.mkv"), ("Todos", "*.*")],
        )
        if not path:
            return
        import shutil
        dest = Path("assets") / Path(path).name
        dest.parent.mkdir(exist_ok=True)
        if not dest.exists():
            shutil.copy2(path, dest)
        self._refresh_videos()
        self._selected_video = str(dest)
        self._set_status(f"Video agregado: {dest.name}")

    def _open_downloader(self):
        self._set_status("Abriendo descargador de datasets…")
        threading.Thread(
            target=lambda: subprocess.run([str(_PYTHON), "download_datasets.py"]),
            daemon=True,
        ).start()

    def _set_status(self, msg: str) -> None:
        self._status_var.set(f"  {msg}")


# ══════════════════════════════════════════════════════════════════════════

def main():
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()
