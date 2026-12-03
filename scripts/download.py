"""Download CVDF objects for one manifest. Existing images must fully decode."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import urllib.request

from PIL import Image


def verify(path):
    with Image.open(path) as image:
        image.convert('RGB').load()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--root', type=Path, default=Path(os.environ.get('OI_DATA_ROOT', 'local_data')))
    args = parser.parse_args()
    for line in args.manifest.open():
        row = json.loads(line)
        split, key = row['split'], row['id']
        if split not in ('train', 'validation') or not re.fullmatch('[0-9a-f]{16}', key):
            raise ValueError(f'Unexpected split or ID: {split}, {key}')
        dest = args.root/'images'/split/(key+'.jpg')
        if dest.exists():
            verify(dest)
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            part = Path(tmp)/'image'
            url = f'https://open-images-dataset.s3.amazonaws.com/{split}/{key}.jpg'
            with urllib.request.urlopen(url,timeout=60) as response, part.open('wb') as out:
                shutil.copyfileobj(response,out)
            verify(part)
            part.replace(dest)


if __name__ == '__main__':
    main()
