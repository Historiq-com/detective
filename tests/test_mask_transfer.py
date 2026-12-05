import base64
import unittest
import zlib

import numpy as np

from mask_transfer import pack_mask


class MaskTransferTests(unittest.TestCase):
    def test_non_byte_aligned_mask_has_stable_bit_order_and_shape(self):
        mask = (np.arange(15) % 2 == 0).reshape(3, 5)
        payload = pack_mask(mask)
        self.assertEqual(payload["mask_shape"], [3, 5])
        self.assertEqual(zlib.decompress(base64.b64decode(payload["mask_bits_zlib_base64"])), b"\xaa\xaa")
