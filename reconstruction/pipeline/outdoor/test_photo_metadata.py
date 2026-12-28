"""Real JPEG headers and synthetic coordinates only. No flight data required."""
from pathlib import Path
import struct
import tempfile
import unittest

from PIL import Image
from PIL.TiffImagePlugin import IFDRational as R

import ingest
from ingest import dji_meta


class PhotoMetadata(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def photo(self, lat='23.5', lon='11.23', *, endian='>', gps=None):
        path = self.root / 'frame.JPG'
        exif = Image.Exif()
        exif.endian = endian
        exif[271], exif[272] = 'Test Make', 'M1'  # offset and inline strings
        exif[34665] = {41989: 24}
        if gps is not None:
            exif[34853] = gps
        Image.new('RGB', (24, 20)).save(path, exif=exif)
        jpeg = path.read_bytes()
        xmp = (f'http://ns.adobe.com/xap/1.0/\0<rdf:Description '
               f'drone-dji:GpsLatitude="{lat}" drone-dji:GpsLongitude="{lon}"/>').encode()
        path.write_bytes(jpeg[:2] + b'\xff\xe1' + struct.pack('>H', len(xmp) + 2) + xmp + jpeg[2:])
        return path

    def test_direct_and_indexed_camera_fields_in_both_byte_orders(self):
        for endian in ('<', '>'):
            path = self.photo(endian=endian)
            for reader in (dji_meta.parse_one, ingest.index_one):
                with self.subTest(endian=endian, reader=reader.__name__):
                    row = reader(path, self.root)
                    self.assertEqual((row['make'], row['model'], row['f35']), ('Test Make', 'M1', 24))

    def test_directory_offset_is_relative_to_tiff_header(self):
        # Non-default first directory. Ignore a bad ExifIFD pointer and a cyclic next pointer.
        tiff = b'II' + struct.pack('<HI', 42, 16) + bytes(8) + struct.pack('<H', 2)
        tiff += struct.pack('<HHI4s', 271, 2, 4, b'Cam\0')
        tiff += struct.pack('<HHII', 34665, 4, 1, 0xffffffff) + struct.pack('<I', 16)
        self.assertEqual(dji_meta._walk_tiff(tiff), {'make': 'Cam'})

    def test_invalid_tiff_does_not_invent_metadata_or_raise_struct_error(self):
        header = b'MM' + struct.pack('>HI', 42, 8)
        bad_offset = struct.pack('>HHHIII', 1, 271, 2, 12, 0xffffffff, 0)
        for tiff in (b'II', header[:7], header, header + b'\x00\x01', header + bad_offset):
            with self.subTest(tiff=tiff):
                self.assertEqual(dji_meta._walk_tiff(tiff), {})

    def test_bad_xmp_is_neither_a_fix_nor_an_exif_observation(self):
        bad = ('bad', '', 'NaN', 'inf', '-inf', '1e900', '181', '-181')
        for lat, lon in ([(x, '11') for x in bad] + [('22', x) for x in bad]
                         + [('90.01', '10'), ('-90.01', '10'), ('0', '0')]):
            with self.subTest(lat=lat, lon=lon):
                path = self.photo(lat, lon)
                raw = dji_meta.parse_one(path, self.root)
                self.assertFalse(raw['ok'])
                self.assertEqual((raw['lat'], raw['lon']), (None, None))
                row = ingest.index_one(path, self.root)
                self.assertFalse(row['old_ok'])
                self.assertEqual((row['lat'], row['lon'], row['method']), (None, None, 'missing'))

    def test_valid_xmp_takes_priority_and_invalid_xmp_falls_back_as_a_pair(self):
        gps = {1: 'S', 2: (R(31), R(30), R(0)), 3: 'W', 4: (R(45), R(15), R(0))}
        for lat, lon in (('0', '180'), ('-12.5', '0'), ('90', '-180')):
            with self.subTest(lat=lat, lon=lon):
                row = ingest.index_one(self.photo(lat, lon, gps=gps), self.root)
                self.assertTrue(row['old_ok'])
                self.assertEqual((row['lat'], row['lon'], row['method']), (float(lat), float(lon), 'XMP'))
        row = ingest.index_one(self.photo('NaN', '99', gps=gps), self.root)
        self.assertFalse(row['old_ok'])
        self.assertEqual((row['lat'], row['lon'], row['method']), (-31.5, -45.25, 'EXIF'))

    def test_invalid_exif_fallback_does_not_claim_a_position(self):
        for ref, degrees, minutes in (('W', 31, 0), ('N', 90, 1), ('S', 30, 60)):
            with self.subTest(ref=ref, degrees=degrees, minutes=minutes):
                gps = {1: ref, 2: (R(degrees), R(minutes), R(0)), 3: 'E', 4: (R(45), R(0), R(0))}
                row = ingest.index_one(self.photo('bad', gps=gps), self.root)
                self.assertEqual((row['lat'], row['lon'], row['method']), (None, None, 'missing'))
