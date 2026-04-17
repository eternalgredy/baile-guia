"""
Descargador de datasets de baile open-source.

Datasets disponibles:
  1. AIST++        — Google, CC BY 4.0 — 1,408 secuencias, 10 estilos, keypoints 3D
  2. Let's Dance   — Georgia Tech, Academic — 1,000 videos, 10 géneros, skeleton JSON
  3. Everybody Dance Now — Consent — 5 videos de bailarín solo, alta resolución

Uso:
  python download_datasets.py                  # menú interactivo
  python download_datasets.py --all            # descarga todos
  python download_datasets.py --dataset aist   # solo AIST++
  python download_datasets.py --dataset lets   # solo Let's Dance
  python download_datasets.py --dataset edn    # solo Everybody Dance Now
  python download_datasets.py --dest mi/ruta   # carpeta destino personalizada
"""
import argparse
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path


# ---------------------------------------------------------------------------
# Dependencias opcionales — se instalan automáticamente si faltan
# ---------------------------------------------------------------------------

def _ensure(package: str, import_name: str | None = None) -> None:
    name = import_name or package
    try:
        __import__(name)
    except ImportError:
        print(f"  Instalando {package}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", package, "-q"])


def _imports():
    _ensure("requests")
    _ensure("tqdm")
    _ensure("gdown")
    import gdown  # noqa: F401 — validar que quedó instalado
    print("  Dependencias OK.\n")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _progress_hook(block_num: int, block_size: int, total_size: int) -> None:
    downloaded = block_num * block_size
    if total_size > 0:
        pct = min(100, downloaded * 100 // total_size)
        bar = "#" * (pct // 2) + "-" * (50 - pct // 2)
        mb = downloaded / 1_048_576
        total_mb = total_size / 1_048_576
        print(f"\r  [{bar}] {pct:3d}%  {mb:.1f}/{total_mb:.1f} MB", end="", flush=True)
    else:
        mb = downloaded / 1_048_576
        print(f"\r  Descargado: {mb:.1f} MB", end="", flush=True)


def _download_url(url: str, dest: Path, label: str) -> Path:
    """Descarga un archivo con barra de progreso. Omite si ya existe."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"  Ya existe: {dest.name} — omitido.")
        return dest
    print(f"  Descargando {label}...")
    urllib.request.urlretrieve(url, dest, reporthook=_progress_hook)
    print()
    return dest


def _extract_zip(zip_path: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"  Extrayendo {zip_path.name}...")
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(dest_dir)
    zip_path.unlink()  # borrar ZIP tras extraer


def _gdown_file(file_id: str, dest: Path, label: str) -> Path:
    import gdown
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"  Ya existe: {dest.name} — omitido.")
        return dest
    print(f"  Descargando {label} desde Google Drive...")
    url = f"https://drive.google.com/uc?id={file_id}"
    gdown.download(id=file_id, output=str(dest), quiet=False)
    return dest


def _gdown_folder(folder_id: str, dest: Path, label: str) -> None:
    import gdown
    dest.mkdir(parents=True, exist_ok=True)
    existing = list(dest.glob("*"))
    if existing:
        print(f"  Carpeta ya existe con {len(existing)} archivos: {dest} — omitido.")
        return
    print(f"  Descargando carpeta {label} desde Google Drive...")
    url = f"https://drive.google.com/drive/folders/{folder_id}"
    gdown.download_folder(url, output=str(dest), quiet=False)


# ---------------------------------------------------------------------------
# DATASET 1 — AIST++
# ---------------------------------------------------------------------------
# Licencia: CC BY 4.0 (Google LLC)
# ToS: https://aistdancedb.ongaaccel.jp/terms_of_use/
# API/downloader: https://github.com/google/aistplusplus_api
# ---------------------------------------------------------------------------

_AIST_VIDEO_LIST_URL = (
    "https://storage.googleapis.com/aist_plusplus_public/20121228/video_list.txt"
)
_AIST_VIDEO_BASE_URL = "https://aistdancedb.ongaaccel.jp/v1.0.0/video/10M/"
_AIST_DOWNLOADER_URL = (
    "https://raw.githubusercontent.com/google/aistplusplus_api/main/downloader.py"
)

# Anotaciones (GitHub Releases del repo aistplusplus_dataset)
_AIST_ANNOTATIONS = {
    "keypoints2d": (
        "https://github.com/google/aistplusplus_dataset/releases/download/"
        "v1.0/keypoints2d.zip",
        "Keypoints 2D (1.2 GB)",
    ),
    "keypoints3d": (
        "https://github.com/google/aistplusplus_dataset/releases/download/"
        "v1.0/keypoints3d.zip",
        "Keypoints 3D (834 MB)",
    ),
    "motions": (
        "https://github.com/google/aistplusplus_dataset/releases/download/"
        "v1.0/motions.zip",
        "Motions SMPL (306 MB)",
    ),
    "cameras": (
        "https://github.com/google/aistplusplus_dataset/releases/download/"
        "v1.0/cameras.zip",
        "Datos de cámara (19 KB)",
    ),
}

# Géneros de baile disponibles en AIST++
_AIST_GENRES = ["gBR", "gPO", "gLO", "gMH", "gLH", "gHO", "gWA", "gKR", "gJS", "gJB"]
_AIST_GENRE_NAMES = {
    "gBR": "Break",
    "gPO": "Pop",
    "gLO": "Lock",
    "gMH": "Middle Hip-hop",
    "gLH": "LA Hip-hop",
    "gHO": "House",
    "gWA": "Waack",
    "gKR": "Krump",
    "gJS": "Street Jazz",
    "gJB": "Ballet Jazz",
}


def download_aist(dest_root: Path, annotations_only: bool = False,
                  max_videos_per_genre: int = 3) -> None:
    """
    Descarga AIST++:
      - Anotaciones (keypoints3d, cameras) — siempre
      - Videos de muestra: max_videos_per_genre por género (default: 3)

    Si annotations_only=True, omite los videos.
    """
    dest = dest_root / "aist_plusplus"
    dest.mkdir(parents=True, exist_ok=True)

    print("\n" + "═" * 60)
    print("  AIST++ Dataset  (CC BY 4.0 — Google LLC)")
    print("  ToS: https://aistdancedb.ongaaccel.jp/terms_of_use/")
    print("═" * 60)

    # Confirmar ToS
    resp = input("\n  ¿Aceptas los Términos de Uso de AIST++? (s/N): ").strip().lower()
    if resp not in ("s", "si", "sí", "y", "yes"):
        print("  Descarga cancelada — no se aceptaron los términos.")
        return

    # 1. Anotaciones ligeras (siempre)
    ann_dest = dest / "annotations"
    for key in ("keypoints3d", "cameras"):
        url, label = _AIST_ANNOTATIONS[key]
        zip_path = ann_dest / f"{key}.zip"
        try:
            _download_url(url, zip_path, label)
            _extract_zip(zip_path, ann_dest / key)
        except Exception as e:
            print(f"\n  Advertencia: no se pudo descargar {key}: {e}")
            print(f"  Descarga manual: {url}")

    if annotations_only:
        print("\n  Anotaciones AIST++ descargadas.")
        return

    # 2. Lista de videos
    print("\n  Descargando lista de videos...")
    try:
        list_path = _download_url(_AIST_VIDEO_LIST_URL, dest / "video_list.txt", "lista de videos")
        video_list = list_path.read_text().strip().splitlines()
        print(f"  Total videos disponibles: {len(video_list)}")
    except Exception as e:
        print(f"  No se pudo obtener la lista de videos: {e}")
        video_list = []

    if not video_list:
        return

    # 3. Muestra de videos por género
    import requests
    videos_dest = dest / "videos"
    videos_dest.mkdir(parents=True, exist_ok=True)
    downloaded = 0

    for genre_code in _AIST_GENRES:
        genre_videos = [v for v in video_list if genre_code in v][:max_videos_per_genre]
        genre_name = _AIST_GENRE_NAMES.get(genre_code, genre_code)
        print(f"\n  Género: {genre_name} ({len(genre_videos)} videos)")

        for video_name in genre_videos:
            out_path = videos_dest / video_name
            if out_path.exists():
                print(f"    Existe: {video_name}")
                continue
            url = _AIST_VIDEO_BASE_URL + video_name
            try:
                r = requests.get(url, stream=True, timeout=30)
                r.raise_for_status()
                total = int(r.headers.get("content-length", 0))
                with open(out_path, "wb") as f:
                    for chunk in r.iter_content(chunk_size=65536):
                        f.write(chunk)
                size_mb = out_path.stat().st_size / 1_048_576
                print(f"    ✓ {video_name}  ({size_mb:.1f} MB)")
                downloaded += 1
            except Exception as e:
                print(f"    ✗ {video_name}: {e}")

    print(f"\n  AIST++ completado — {downloaded} videos nuevos en {videos_dest}")


# ---------------------------------------------------------------------------
# DATASET 2 — Let's Dance (Georgia Tech)
# ---------------------------------------------------------------------------
# Licencia: Academic use
# Datos reales en Google Drive (verificado):
#   Skeleton JSON : https://drive.google.com/file/d/193OSLLHG4JGm6cbwEGQC51dYPeIemiNg/view
#   Frames/imgs   : https://drive.google.com/file/d/13MOsofHbTihPRWv70eAhTDGK_DrzkeB5/view
# ---------------------------------------------------------------------------

_LETS_DANCE_PARTS = {
    "skeletons_json": (
        "193OSLLHG4JGm6cbwEGQC51dYPeIemiNg",
        "Skeleton JSON — datos de pose (recomendado)",
        False,   # es archivo, no carpeta
    ),
    "frames": (
        "13MOsofHbTihPRWv70eAhTDGK_DrzkeB5",
        "Frames / imágenes (varios GB)",
        False,
    ),
}


def download_lets_dance(dest_root: Path, parts: list[str] | None = None) -> None:
    """
    Descarga Let's Dance desde Google Drive.
    parts: lista de claves. None = solo skeleton JSON (recomendado).
    """
    dest = dest_root / "lets_dance"
    dest.mkdir(parents=True, exist_ok=True)

    print("\n" + "═" * 60)
    print("  Let's Dance Dataset  (Georgia Tech — Academic Use)")
    print("═" * 60)

    targets = parts or ["skeletons_json"]

    for part in targets:
        if part not in _LETS_DANCE_PARTS:
            print(f"  Partición desconocida: {part}")
            continue
        file_id, label, is_folder = _LETS_DANCE_PARTS[part]
        out_dir = dest / part
        zip_path = dest / f"{part}.zip"
        try:
            if is_folder:
                _gdown_folder(file_id, out_dir, label)
            else:
                _gdown_file(file_id, zip_path, label)
                if zip_path.exists() and zipfile.is_zipfile(zip_path):
                    _extract_zip(zip_path, out_dir)
                elif zip_path.exists():
                    # Puede ser un tar.gz u otro formato
                    zip_path.rename(out_dir.with_suffix(".bin"))
        except Exception as e:
            print(f"  ✗ Error descargando {part}: {e}")
            print(f"  Descarga manual: https://drive.google.com/file/d/{file_id}/view")

    if not parts:
        print("\n  Let's Dance (skeleton JSON) completado.")
        print("  Tip: usa --full-lets para descargar también los frames.")
    else:
        print(f"\n  Let's Dance completado en {dest}")


# ---------------------------------------------------------------------------
# DATASET 3 — Everybody Dance Now
# ---------------------------------------------------------------------------
# Licencia: Consent-based research
# GitHub: https://github.com/carolineec/EverybodyDanceNow
# ---------------------------------------------------------------------------

_EDN_FOLDER_ID = "1rvhzpitXWEN27RD528072mKZ-oyQcyek"


def download_everybody_dance_now(dest_root: Path) -> None:
    dest = dest_root / "everybody_dance_now"
    dest.mkdir(parents=True, exist_ok=True)

    print("\n" + "═" * 60)
    print("  Everybody Dance Now  (Consent-based — Research Use)")
    print("  GitHub: https://github.com/carolineec/EverybodyDanceNow")
    print("═" * 60)

    try:
        _gdown_folder(_EDN_FOLDER_ID, dest, "5 videos de bailarín solo")
        count = len(list(dest.rglob("*.mp4")))
        print(f"\n  ✓ Everybody Dance Now: {count} videos en {dest}")
    except Exception as e:
        print(f"\n  ✗ Error: {e}")
        print("  Descarga manual:")
        print(f"  https://drive.google.com/drive/folders/{_EDN_FOLDER_ID}")


# ---------------------------------------------------------------------------
# Menú interactivo
# ---------------------------------------------------------------------------

def _print_menu(dest: Path) -> None:
    print("\n" + "╔" + "═" * 58 + "╗")
    print("║  Descargador de Datasets de Baile                       ║")
    print("╠" + "═" * 58 + "╣")
    print("║  Destino: {:<48}║".format(str(dest)[:48]))
    print("╠" + "═" * 58 + "╣")
    print("║  [1] AIST++              — CC BY 4.0 — 1,408 videos     ║")
    print("║      Muestra (3 vid/género) + keypoints3D                ║")
    print("║  [2] AIST++ (solo anot.) — CC BY 4.0 — keypoints3D      ║")
    print("║  [3] Let's Dance         — Academic  — skeleton JSON     ║")
    print("║  [4] Let's Dance (todo)  — Academic  — JSON + frames     ║")
    print("║  [5] Everybody Dance Now — Consent   — 5 videos solo     ║")
    print("║  [6] TODO (recomendado para empezar rápido)              ║")
    print("║  [0] Salir                                               ║")
    print("╚" + "═" * 58 + "╝")


def _run_menu(dest: Path) -> None:
    while True:
        _print_menu(dest)
        choice = input("\n  Selecciona una opción: ").strip()

        if choice == "0":
            print("  Saliendo.")
            break
        elif choice == "1":
            download_aist(dest)
        elif choice == "2":
            download_aist(dest, annotations_only=True)
        elif choice == "3":
            download_lets_dance(dest)
        elif choice == "4":
            download_lets_dance(dest, parts=["frames", "skeletons_viz"])
        elif choice == "5":
            download_everybody_dance_now(dest)
        elif choice == "6":
            download_aist(dest, annotations_only=True)
            download_lets_dance(dest)
            download_everybody_dance_now(dest)
        else:
            print("  Opción no válida.")

        input("\n  Presiona Enter para continuar...")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Descarga datasets open-source de baile",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--dataset", choices=["aist", "aist-annotations", "lets", "lets-full", "edn", "all"],
        help="Dataset a descargar (sin menú interactivo)",
    )
    parser.add_argument(
        "--dest", default="datasets",
        help="Carpeta destino para los datasets (default: datasets/)",
    )
    parser.add_argument(
        "--max-videos", type=int, default=3,
        help="Máximo de videos por género en AIST++ (default: 3)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dest = Path(args.dest).resolve()
    dest.mkdir(parents=True, exist_ok=True)

    print(f"\nInstalando dependencias de descarga...")
    _imports()

    if args.dataset is None:
        _run_menu(dest)
        return

    ds = args.dataset
    if ds in ("aist", "all"):
        download_aist(dest, annotations_only=False, max_videos_per_genre=args.max_videos)
    elif ds == "aist-annotations":
        download_aist(dest, annotations_only=True)
    if ds in ("lets", "all"):
        download_lets_dance(dest)
    elif ds == "lets-full":
        download_lets_dance(dest, parts=["frames", "skeletons_viz"])
    if ds in ("edn", "all"):
        download_everybody_dance_now(dest)

    print("\nDescarga completada.")


if __name__ == "__main__":
    main()
