import argparse
import sys
from pathlib import Path

from src.guide_generator import generate_guide


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Guía de Baile con IA — genera un video con rotoscopía usando MediaPipe Pose",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  python main.py -i assets/salsa.mp4 -o output/salsa_guia.mp4
  python main.py -i baile.mp4 --style skeleton_only --background black
  python main.py -i baile.mp4 --complexity 2 --debug
        """,
    )

    parser.add_argument("-i", "--input", required=True, help="Ruta al video de baile de entrada")
    parser.add_argument(
        "-o", "--output", default="output/guia.mp4",
        help="Ruta del video guía generado (default: output/guia.mp4)"
    )
    parser.add_argument(
        "--style", choices=["full", "skeleton_only", "silhouette_only"], default="full",
        help="Estilo visual: full | skeleton_only | silhouette_only (default: full)"
    )
    parser.add_argument(
        "--background", choices=["original", "black", "blur"], default="original",
        help="Fondo: original | black | blur (default: original)"
    )
    parser.add_argument(
        "--complexity", type=int, choices=[0, 1, 2], default=1,
        help="Complejidad del modelo MediaPipe: 0=rápido, 1=normal, 2=preciso (default: 1)"
    )
    parser.add_argument(
        "--no-counter", action="store_true",
        help="Ocultar el contador de frames en el video"
    )
    parser.add_argument(
        "--debug", action="store_true",
        help="Mostrar índices numéricos de los landmarks sobre el esqueleto"
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: no se encontró el archivo de entrada: {input_path}", file=sys.stderr)
        sys.exit(1)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Video de entrada : {input_path}")
    print(f"Video de salida  : {output_path}")
    print(f"Estilo           : {args.style}")
    print(f"Fondo            : {args.background}")
    print(f"Complejidad      : {args.complexity}")
    print()

    generate_guide(
        input_video_path=str(input_path),
        output_video_path=str(output_path),
        style=args.style,
        background=args.background,
        model_complexity=args.complexity,
        show_frame_counter=not args.no_counter,
        show_landmark_indices=args.debug,
    )


if __name__ == "__main__":
    main()
