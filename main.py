import argparse
import sys
from datetime import datetime
from pathlib import Path

from src import pose_cache
from src.guide_generator import generate_guide
from src.live_guide import preview_guide, run_live_comparison


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Guía de Baile con IA — rotoscopía, preview y comparación en tiempo real",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Modos de uso:

  Generar video guía:
    python main.py generate -i assets/salsa.mp4 -o output/salsa_guia.mp4

  Ver video guía completo (con esqueleto):
    python main.py preview -i assets/salsa.mp4

  Practicar en tiempo real (cámara vs guía):
    python main.py live -i assets/salsa.mp4

  Pre-calcular poses (acelera el modo live):
    python main.py precompute -i assets/salsa.mp4

  Preview completo + práctica en tiempo real (flujo recomendado):
    python main.py live -i assets/salsa.mp4 --with-preview
        """,
    )

    sub = parser.add_subparsers(dest="mode", required=True)

    # ---- generate ----
    gen = sub.add_parser("generate", help="Genera un video guía con rotoscopía")
    gen.add_argument("-i", "--input", required=True, help="Video de baile de entrada")
    gen.add_argument("-o", "--output", default="output/guia.mp4", help="Video guía de salida")
    gen.add_argument("--style", choices=["full", "skeleton_only", "silhouette_only"], default="full")
    gen.add_argument("--background", choices=["original", "black", "blur"], default="original")
    gen.add_argument("--complexity", type=int, choices=[0, 1, 2], default=1)
    gen.add_argument("--no-counter", action="store_true", help="Ocultar contador de frames")
    gen.add_argument("--debug", action="store_true", help="Mostrar índices de landmarks")

    # ---- preview ----
    pre = sub.add_parser("preview", help="Reproduce el video guía completo con esqueleto")
    pre.add_argument("-i", "--input", required=True, help="Video de baile de entrada")
    pre.add_argument("--complexity", type=int, choices=[0, 1, 2], default=1)

    # ---- live ----
    liv = sub.add_parser("live", help="Comparación en tiempo real: cámara vs video guía")
    liv.add_argument("-i", "--input", required=True, help="Video guía de referencia")
    liv.add_argument("--camera", type=int, default=0, help="Índice de la cámara (default: 0)")
    liv.add_argument("--complexity", type=int, choices=[0, 1, 2], default=1)
    liv.add_argument("--no-loop", action="store_true", help="No repetir el video guía al terminar")
    liv.add_argument(
        "--with-preview", action="store_true",
        help="Reproducir el video guía completo antes de empezar la práctica"
    )
    liv.add_argument(
        "--record", metavar="RUTA",
        nargs="?",          # opcional: --record sin valor usa nombre automático
        const="__auto__",   # centinela para nombre automático
        default=None,
        help="Graba la sesión en video MP4 + CSV de similitud. "
             "Si no se da ruta, se guarda en output/replay_YYYYMMDD_HHMMSS.mp4"
    )

    # ---- precompute ----
    pre_c = sub.add_parser(
        "precompute",
        help="Pre-extrae y guarda poses del video guía en caché (.poses.pkl)"
    )
    pre_c.add_argument("-i", "--input", required=True, help="Video de baile de entrada")
    pre_c.add_argument("--complexity", type=int, choices=[0, 1, 2], default=1)

    return parser.parse_args()


def _require_input(path_str: str) -> Path:
    p = Path(path_str)
    if not p.exists():
        print(f"Error: no se encontró el archivo: {p}", file=sys.stderr)
        sys.exit(1)
    return p


def main() -> None:
    args = parse_args()

    if args.mode == "generate":
        input_path = _require_input(args.input)
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        print(f"Entrada  : {input_path}")
        print(f"Salida   : {output_path}")
        print(f"Estilo   : {args.style}  |  Fondo: {args.background}  |  Complejidad: {args.complexity}\n")

        generate_guide(
            input_video_path=str(input_path),
            output_video_path=str(output_path),
            style=args.style,
            background=args.background,
            model_complexity=args.complexity,
            show_frame_counter=not args.no_counter,
            show_landmark_indices=args.debug,
        )

    elif args.mode == "preview":
        input_path = _require_input(args.input)
        print(f"Reproduciendo guía: {input_path}")
        print("Controles: ESC / Q para salir\n")
        preview_guide(str(input_path), model_complexity=args.complexity)

    elif args.mode == "precompute":
        input_path = _require_input(args.input)
        print(f"Pre-calculando poses de: {input_path}")
        poses, meta = pose_cache.compute_and_save(str(input_path), model_complexity=args.complexity)
        print(
            f"Listo. {len(poses)} frames procesados "
            f"({meta['fps']:.1f} fps, {meta['width']}×{meta['height']})"
        )

    elif args.mode == "live":
        input_path = _require_input(args.input)

        if args.with_preview:
            print(f"[1/2] Mostrando video guía completo: {input_path}")
            print("      Presiona ESC cuando estés listo para practicar.\n")
            preview_guide(str(input_path), model_complexity=args.complexity)

        record_path = None
        if args.record == "__auto__":
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            record_path = str(Path("output") / f"replay_{stamp}.mp4")
        elif args.record:
            record_path = args.record

        print(f"[{'2/2' if args.with_preview else '1/1'}] Iniciando comparación en tiempo real...")
        print("Controles: ESPACIO = pausar guía | R = reiniciar | ESC / Q = salir\n")
        run_live_comparison(
            guide_video_path=str(input_path),
            camera_index=args.camera,
            model_complexity=args.complexity,
            loop_guide=not args.no_loop,
            record_path=record_path,
        )


if __name__ == "__main__":
    main()
