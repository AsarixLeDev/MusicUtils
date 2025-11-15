import sys
from pathlib import Path

from audio_separator.separator import Separator


def main():
    if len(sys.argv) != 2:
        print(f"Usage: {Path(sys.argv[0]).name} input_audio_file")
        sys.exit(1)

    input_path = Path(sys.argv[1])
    if not input_path.is_file():
        print(f"Error: {input_path} does not exist or is not a file.")
        sys.exit(1)

    # Init separator
    separator = Separator()

    # This loads the default Mel-Band RoFormer 2-stem model
    # (Instrumental + Vocals).
    separator.load_model()

    # Name outputs: <stem>_vocals.<ext>, <stem>_instrumental.<ext>
    stem = input_path.stem
    output_names = {
        "Vocals": f"{stem}_vocals",
        "Instrumental": f"{stem}_instrumental",
    }

    output_files = separator.separate(str(input_path), output_names)

    print("Separation complete. Created:")
    for f in output_files:
        print("  ", f)


if __name__ == "__main__":
    main()