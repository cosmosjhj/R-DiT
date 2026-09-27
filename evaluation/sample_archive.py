"""Pack lossless RGB exports without a duplicate full-size temporary NPY file."""
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image


def pack_images(images, target, count):
    images, target = Path(images), Path(target)
    temporary = Path(str(target) + '.tmp')
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        with archive.open('arr_0.npy', 'w', force_zip64=True) as handle:
            np.lib.format.write_array_header_1_0(handle, dict(
                descr=np.dtype('uint8').str, fortran_order=False, shape=(count, 256, 256, 3)))
            for index in range(count):
                with Image.open(images / f'{index:06d}.png') as im:
                    pixels = np.asarray(im.convert('RGB'), dtype=np.uint8)
                    if pixels.shape != (256, 256, 3):
                        raise ValueError('Sample image has an unexpected shape')
                    handle.write(pixels.tobytes(order='C'))
    temporary.replace(target)
