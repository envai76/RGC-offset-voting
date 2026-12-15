"""Pack the image data and the network weights for upload to Zenodo (the GitHub repository does not hold them).

Example (PowerShell, one line):
  python package_for_zenodo.py --images-structured-2 D:\\data\\test_images --images-structured D:\\data\\train_images
      --regions-structured D:\\data\\train_regions --weights-main D:\\w\\main.pth --weights-stage1 D:\\w\\stage1.pth --out zenodo_upload

Creates, in --out:
    RGC-Structured-2.zip   images (TIFF), dots (PNG), count tables, expert-review labels of the 264 test frames
    RGC-Structured.zip     images (TIFF), dots (PNG), region masks, count tables of the training data
    weights.zip            main network (52 + 40 epochs) and its stage-1 starting point
    SHA256SUMS.txt         checksums of the three files
Dots, count tables and review files are taken from this repository folder (--release, default: the folder of this script).
Nothing is uploaded; upload the files yourself on zenodo.org. Existing files in --out are overwritten.
"""
import argparse
import hashlib
import zipfile
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('--images-structured-2', required=True, help='folder with the 264 TIFF images of RGC-Structured-2')
ap.add_argument('--images-structured', required=True, help='folder with the 791 TIFF images of RGC-Structured')
ap.add_argument('--regions-structured', required=True, help='folder with the region masks (PNG) of RGC-Structured')
ap.add_argument('--weights-main', required=True, help='latest.pth of the 40-epoch fine-tune (main network)')
ap.add_argument('--weights-stage1', required=True, help='checkpoint_epoch_052.pth of stage 1')
ap.add_argument('--release', default=str(Path(__file__).resolve().parent))
ap.add_argument('--out', default='zenodo_upload')
a = ap.parse_args()
R, OUT = Path(a.release), Path(a.out)
OUT.mkdir(parents=True, exist_ok=True)


def add_dir(z, top, folder, pattern, sub):
    n = 0
    for f in sorted(Path(folder).glob(pattern)):
        if f.is_file():
            z.write(f, f'{top}/{sub}/{f.name}'); n += 1
    return n


def pack(name, parts):
    top = Path(name).stem
    with zipfile.ZipFile(OUT / name, 'w', zipfile.ZIP_STORED) as z:   # TIFF, PNG and .pth are not compressible
        counts = {sub: add_dir(z, top, folder, pat, sub) for folder, pat, sub in parts}
    print(name, counts)


pack('RGC-Structured-2.zip', [(a.images_structured_2, '*.tif', 'images'), (R / 'RGC_Structured_2' / 'dots', '*.png', 'dots'),
                              (R / 'RGC_Structured_2', '*.csv', '.'), (R / 'RGC_Structured_2' / 'expert_review', '*', 'expert_review')])
pack('RGC-Structured.zip', [(a.images_structured, '*.tif', 'images'), (a.regions_structured, '*.png', 'Regions'),
                            (R / 'RGC_Structured' / 'dots', '*.png', 'dots'), (R / 'RGC_Structured', '*.csv', '.')])
with zipfile.ZipFile(OUT / 'weights.zip', 'w', zipfile.ZIP_STORED) as z:
    z.write(a.weights_main, 'weights/main_network_52_plus_40_epochs.pth')
    z.write(a.weights_stage1, 'weights/stage1_epoch_052.pth')
print('weights.zip 2 files')
with open(OUT / 'SHA256SUMS.txt', 'w') as fh:
    for name in ('RGC-Structured-2.zip', 'RGC-Structured.zip', 'weights.zip'):
        h = hashlib.sha256()
        with open(OUT / name, 'rb') as f:
            for chunk in iter(lambda: f.read(1 << 24), b''):
                h.update(chunk)
        fh.write(f'{h.hexdigest()}  {name}\n')
print('done; checksums in', OUT / 'SHA256SUMS.txt')
