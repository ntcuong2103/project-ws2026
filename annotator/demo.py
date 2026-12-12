"""Create a tiny review workspace using only assets bundled in this repository."""

import argparse
from pathlib import Path
import shlex

from PIL import Image, ImageDraw, ImageFont


def create_demo(output: Path) -> Path:
    output = output.expanduser().resolve()
    if output.is_relative_to(Path('/data/shared/project2026')):
        raise ValueError('Choose an output outside the read-only shared dataset')
    if output.is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError('Choose an output outside the course repository')
    # Never replace an existing review workspace, including its saved edits.
    output.mkdir(parents=True, exist_ok=False)
    for directory in ('images/demo', 'original/demo'):
        (output / directory).mkdir(parents=True)
    image = Image.new('RGB', (600, 800), '#fffdf5')
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(
        str(Path(__file__).parent / 'frontend/src/assets/fonts/NomNaTong-Regular.otf'),
        size=90,
    )
    # Three isolated characters, with a correct, wrong, and empty prediction.
    for character, y in zip(('明', '林', '字'), (200, 400, 600)):
        draw.text((300, y), character, font=font, anchor='mm', fill='#222222')
    image.save(output / 'images/demo/page-01.jpg')
    (output / 'original/demo/page-01.txt').write_text(
        '明 0.5 0.25 0.2 0.15 1.0 0\n'
        '休 0.5 0.50 0.2 0.15 0.6 1\n'
        ' 0.5 0.75 0.2 0.15 0.0 2\n',
        encoding='utf-8',
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True,
                        help='New external directory; existing directories are never overwritten')
    args = parser.parse_args()
    try:
        output = create_demo(args.output)
    except (OSError, ValueError) as exc:
        parser.exit(1, f'Cannot create demo: {exc}\n')
    print('Demo created. Page characters from top to bottom: 明 林 字.')
    print('Copy these exports into the shell that launches the backend:')
    for name, directory in [('IMAGE', 'images'), ('LABELS', 'original'), ('LABELS_EDITED', 'edited')]:
        print(f'export ANNOTATOR_{name}_ROOT={shlex.quote(str(output / directory))}')


if __name__ == '__main__':
    main()
