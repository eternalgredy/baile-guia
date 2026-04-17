"""
Menú principal de la aplicación Guía de Baile con IA.

Ejecutar con:
  python menu.py
"""
import os
import subprocess
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# Helpers de terminal
# ---------------------------------------------------------------------------

def _clear() -> None:
    os.system("cls" if os.name == "nt" else "clear")


def _header() -> None:
    print("╔══════════════════════════════════════════════════════════════╗")
    print("║          GUÍA DE BAILE CON IA — MediaPipe Pose               ║")
    print("║          Rotoscopía · Comparación en tiempo real             ║")
    print("╚══════════════════════════════════════════════════════════════╝")
    print()


def _run(args: list[str]) -> None:
    """Llama a main.py con los argumentos dados usando el Python del venv."""
    python = Path("venv/Scripts/python.exe")
    if not python.exists():
        python = Path(sys.executable)
    subprocess.run([str(python), "main.py"] + args)


def _input_video(label: str = "video") -> str | None:
    """Pide al usuario una ruta a un archivo de video y la valida."""
    ruta = input(f"  Ruta al {label} (o ENTER para volver): ").strip()
    if not ruta:
        return None
    p = Path(ruta)
    if not p.exists():
        print(f"\n  Error: no se encontró el archivo '{ruta}'")
        input("  Presiona Enter para continuar...")
        return None
    return str(p)


def _list_videos(folder: str) -> list[Path]:
    exts = {".mp4", ".avi", ".mov", ".mkv"}
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in exts)


def _pick_video(folder: str, label: str) -> str | None:
    """Muestra los videos disponibles en una carpeta y deja elegir."""
    videos = _list_videos(folder)
    if not videos:
        print(f"\n  No hay videos en '{folder}'.")
        print("  Coloca un video MP4 en esa carpeta o ingresa una ruta manual.")
        return _input_video(label)

    print(f"\n  Videos disponibles en {folder}/:")
    for i, v in enumerate(videos, 1):
        size_mb = v.stat().st_size / 1_048_576
        print(f"    [{i}] {v.name}  ({size_mb:.1f} MB)")
    print(f"    [0] Ingresar ruta manualmente")

    choice = input("\n  Selecciona número: ").strip()
    if choice == "0":
        return _input_video(label)
    try:
        idx = int(choice) - 1
        if 0 <= idx < len(videos):
            return str(videos[idx])
    except ValueError:
        pass
    print("  Opción no válida.")
    input("  Presiona Enter para continuar...")
    return None


# ---------------------------------------------------------------------------
# Submenús
# ---------------------------------------------------------------------------

def menu_generar() -> None:
    _clear()
    _header()
    print("  ┌─────────────────────────────────────────┐")
    print("  │  GENERAR VIDEO GUÍA con esqueleto        │")
    print("  └─────────────────────────────────────────┘\n")

    video = _pick_video("assets", "video de baile de entrada")
    if not video:
        return

    salida = input("  Nombre del archivo de salida [output/guia.mp4]: ").strip()
    if not salida:
        salida = "output/guia.mp4"

    print("\n  Estilo visual:")
    print("    [1] Completo (silueta + esqueleto)  ← recomendado")
    print("    [2] Solo esqueleto")
    print("    [3] Solo silueta")
    estilo_map = {"1": "full", "2": "skeleton_only", "3": "silhouette_only"}
    e = input("  Selecciona [1]: ").strip() or "1"
    estilo = estilo_map.get(e, "full")

    print("\n  Fondo:")
    print("    [1] Original")
    print("    [2] Negro  ← mejor para guía clara")
    print("    [3] Difuminado")
    fondo_map = {"1": "original", "2": "black", "3": "blur"}
    f = input("  Selecciona [2]: ").strip() or "2"
    fondo = fondo_map.get(f, "black")

    print()
    _run(["generate", "-i", video, "-o", salida,
          "--style", estilo, "--background", fondo])
    input("\n  Presiona Enter para continuar...")


def menu_preview() -> None:
    _clear()
    _header()
    print("  ┌─────────────────────────────────────────┐")
    print("  │  VER VIDEO GUÍA completo con esqueleto   │")
    print("  └─────────────────────────────────────────┘\n")

    video = _pick_video("assets", "video guía")
    if not video:
        return

    print("\n  Abriendo preview... (ESC o Q para cerrar)")
    _run(["preview", "-i", video])
    input("\n  Presiona Enter para continuar...")


def menu_practicar() -> None:
    _clear()
    _header()
    print("  ┌─────────────────────────────────────────┐")
    print("  │  PRACTICAR — Cámara vs Video Guía        │")
    print("  └─────────────────────────────────────────┘\n")

    video = _pick_video("assets", "video guía de referencia")
    if not video:
        return

    args = ["live", "-i", video]

    ver_primero = input("\n  ¿Ver el video completo antes de practicar? (S/n): ").strip().lower()
    if ver_primero not in ("n", "no"):
        args.append("--with-preview")

    grabar = input("  ¿Grabar la sesión en video? (S/n): ").strip().lower()
    if grabar not in ("n", "no"):
        args.append("--record")  # nombre automático con timestamp

    camara = input("  Índice de cámara [0]: ").strip()
    if camara and camara != "0":
        args += ["--camera", camara]

    print("\n  Iniciando práctica...")
    print("  Controles: ESPACIO = pausar | R = reiniciar | ESC = salir\n")
    _run(args)
    input("\n  Presiona Enter para continuar...")


def menu_repeticiones() -> None:
    _clear()
    _header()
    print("  ┌─────────────────────────────────────────┐")
    print("  │  VER REPETICIONES grabadas               │")
    print("  └─────────────────────────────────────────┘\n")

    replays = _list_videos("output")
    replays = [v for v in replays if v.stem.startswith("replay_")]

    if not replays:
        print("  No hay repeticiones grabadas todavía.")
        print("  Usa 'Practicar' con la opción de grabación activada.")
        input("\n  Presiona Enter para volver...")
        return

    print("  Repeticiones disponibles:")
    for i, v in enumerate(replays, 1):
        size_mb = v.stat().st_size / 1_048_576
        # intentar mostrar CSV de similitud si existe
        csv = v.with_suffix(".csv")
        avg = ""
        if csv.exists():
            import csv as csv_mod
            with open(csv) as f:
                rows = list(csv_mod.DictReader(f))
            validos = [float(r["score"]) for r in rows if r["valid"] == "True"]
            if validos:
                avg = f" — similitud promedio: {sum(validos)/len(validos)*100:.1f}%"
        print(f"    [{i}] {v.name}  ({size_mb:.1f} MB){avg}")

    choice = input("\n  Número para reproducir (o Enter para volver): ").strip()
    try:
        idx = int(choice) - 1
        if 0 <= idx < len(replays):
            video = str(replays[idx])
            print(f"\n  Reproduciendo: {replays[idx].name}")
            python = Path("venv/Scripts/python.exe")
            if not python.exists():
                python = Path(sys.executable)
            subprocess.run([str(python), "-c",
                f"import cv2; cap=cv2.VideoCapture(r'{video}'); "
                "cv2.namedWindow('Repeticion',cv2.WINDOW_NORMAL);\n"
                "fps=cap.get(cv2.CAP_PROP_FPS) or 30;\n"
                "[cv2.imshow('Repeticion',f) or (cv2.waitKey(int(1000/fps)) & 0xFF) for r,f in iter(lambda:(cap.read()),None) if r];\n"
                "cap.release(); cv2.destroyAllWindows()"
            ])
    except (ValueError, IndexError):
        pass
    input("\n  Presiona Enter para continuar...")


def menu_datasets() -> None:
    _clear()
    _header()
    print("  ┌─────────────────────────────────────────┐")
    print("  │  DESCARGAR DATASETS de baile             │")
    print("  └─────────────────────────────────────────┘\n")

    # Mostrar estado de cada dataset
    datasets_info = [
        ("AIST++  (CC BY 4.0 — Google)", "datasets/aist_plusplus"),
        ("Let's Dance (Academic — Georgia Tech)", "datasets/lets_dance"),
        ("Everybody Dance Now (Consent)", "datasets/everybody_dance_now"),
    ]
    print("  Estado actual:")
    for nombre, ruta in datasets_info:
        p = Path(ruta)
        if p.exists():
            size = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
            print(f"    ✓ {nombre:<42} {size/1e6:>7.0f} MB")
        else:
            print(f"    ✗ {nombre:<42}   No descargado")

    print()
    print("  [1] Abrir menú de descarga interactivo")
    print("  [2] Descargar AIST++ (solo anotaciones — 834 MB)")
    print("  [3] Descargar Let's Dance (skeleton JSON — 754 MB)")
    print("  [4] Descargar Everybody Dance Now (5 videos solo)")
    print("  [0] Volver")

    choice = input("\n  Selecciona: ").strip()
    python = Path("venv/Scripts/python.exe")
    if not python.exists():
        python = Path(sys.executable)

    cmd_map = {
        "1": [str(python), "download_datasets.py"],
        "2": [str(python), "download_datasets.py", "--dataset", "aist-annotations"],
        "3": [str(python), "download_datasets.py", "--dataset", "lets"],
        "4": [str(python), "download_datasets.py", "--dataset", "edn"],
    }
    if choice in cmd_map:
        subprocess.run(cmd_map[choice])
        input("\n  Presiona Enter para continuar...")


# ---------------------------------------------------------------------------
# Menú principal
# ---------------------------------------------------------------------------

def main() -> None:
    while True:
        _clear()
        _header()

        # Resumen rápido de lo disponible
        n_assets = len(_list_videos("assets"))
        n_replays = len([v for v in _list_videos("output") if v.stem.startswith("replay_")])
        datasets_ok = sum(1 for _, r in [
            ("", "datasets/aist_plusplus"),
            ("", "datasets/lets_dance"),
            ("", "datasets/everybody_dance_now"),
        ] if Path(r).exists())

        print(f"  Videos en assets/: {n_assets}   "
              f"Repeticiones: {n_replays}   "
              f"Datasets: {datasets_ok}/3\n")

        print("  ┌─────────────────────────────────────────────────┐")
        print("  │  ¿Qué quieres hacer?                            │")
        print("  ├─────────────────────────────────────────────────┤")
        print("  │  [1] Generar video guía desde un video          │")
        print("  │  [2] Ver video guía completo (preview)          │")
        print("  │  [3] Practicar en tiempo real (cámara vs guía)  │")
        print("  │  [4] Ver repeticiones grabadas                  │")
        print("  │  [5] Descargar datasets de baile                │")
        print("  │  [0] Salir                                      │")
        print("  └─────────────────────────────────────────────────┘")

        choice = input("\n  Selecciona una opción: ").strip()

        if choice == "1":
            menu_generar()
        elif choice == "2":
            menu_preview()
        elif choice == "3":
            menu_practicar()
        elif choice == "4":
            menu_repeticiones()
        elif choice == "5":
            menu_datasets()
        elif choice == "0":
            print("\n  ¡Hasta luego!\n")
            break
        else:
            print("  Opción no válida.")
            import time
            time.sleep(0.8)


if __name__ == "__main__":
    main()
