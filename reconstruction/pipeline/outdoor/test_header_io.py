"""Metadata reads must release the source handle immediately, including on error."""
from io import BytesIO
from pathlib import Path
import unittest
from unittest.mock import patch

from ingest import dji_meta


class HeaderIO(unittest.TestCase):
    def test_release_before_parsing_finishes(self):
        stream = BytesIO(b'')
        with patch.object(Path, 'open', return_value=stream), \
                patch.object(dji_meta, '_xmp_all', side_effect=ValueError('invalid metadata')):
            with self.assertRaisesRegex(ValueError, 'invalid metadata'):
                dji_meta.parse_one(Path('example.jpg'), Path('.'))
        self.assertTrue(stream.closed)
