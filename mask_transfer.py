"""Versioned internal mask transport; canonical stored masks remain PNG."""
import base64
import zlib
import numpy as np

ENCODING = "bits-zlib-v1"


def pack_mask(mask):
    height, width = mask.shape
    packed = np.packbits(mask.astype(bool), bitorder="big").tobytes()
    return {"mask_bits_zlib_base64": base64.b64encode(zlib.compress(packed, level=1)).decode(),
            "mask_shape": [height, width]}
