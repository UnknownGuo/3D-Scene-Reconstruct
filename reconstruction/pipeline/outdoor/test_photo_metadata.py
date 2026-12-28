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

    def timed_photo(self, xmp, *, original=None, modified=None):
        path = self.root / "timed.JPG"
        exif = Image.Exif()
        if modified is not None:
            exif[306] = modified
        if original is not None:
            exif[34665] = {36867: original}
        Image.new("RGB", (24, 20)).save(path, exif=exif)
        data = path.read_bytes()
        packet = (f'http://ns.adobe.com/xap/1.0/\0<rdf:Description '
                  f'drone-dji:CreateDate="{xmp}"/>').encode()
        path.write_bytes(data[:2] + b"\xff\xe1" + struct.pack(">H", len(packet)+2)
                         + packet + data[2:])
        return path

    def test_capture_source_survives_header_index_and_csv(self):
        import csv
        instant = "2026:01:02 03:59:59"
        path = self.timed_photo(instant)
        for reader in (dji_meta.parse_one, ingest.index_one):
            with self.subTest(reader=reader.__name__):
                row = reader(path, self.root)
                self.assertEqual(row["dt"], instant)
                self.assertEqual(row["dji_dt"], instant)
                self.assertEqual(row["dt_source"], "drone-dji:CreateDate")
        dji_meta.build_index(self.root, self.root / "index.csv", workers=1)
        with (self.root / "index.csv").open() as stream:
            row = next(csv.DictReader(stream))
        self.assertEqual(row["dji_dt"], row["dt"])
        self.assertEqual(row["dt_source"], "drone-dji:CreateDate")

    def test_preserve_exif_priority_and_missing_state(self):
        original, modified = "2026:01:02 03:59:59", "2026:01:02 04:00:01"
        for x, orig, mod, result, source in (
            ("2026-01-02T04:00:00", original, modified, original, "EXIF:DateTimeOriginal"),
            (original, None, modified, modified, "EXIF:DateTime"),
            (original, "invalid", None, original, "drone-dji:CreateDate"),
            ("2026:02:30 09:00:00", None, None, "", "missing"),
            ("", None, None, "", "missing"),
        ):
            with self.subTest(x=x, orig=orig):
                p = self.timed_photo(x, original=orig, modified=mod)
                row = ingest.index_one(p, self.root)
                self.assertEqual((row["dt"], row["dt_source"]), (result, source))
                self.assertEqual(row["dji_dt"], x)

    def test_chronological_pairs_do_not_move_check_images_into_modeling(self):
        rows = []
        for i in range(18):
            stamp = f"2026-01-02T04:00:{17-i:02d}" if i != 17 else "2026:01:02 03:59:59"
            row = ingest.index_one(self.timed_photo(stamp), self.root)
            row["rel_path"] = f"{i:02d}.JPG"
            rows.append(row)
        expected = ingest.split([r.copy() for r in rows])
        ordered = ingest.chronological_split(rows)
        self.assertEqual([q["rel_path"] for q in ordered],
                         [q["rel_path"] for q in expected[::-1]])
        for k in ("name", "role", "camera"):
            self.assertEqual({r["rel_path"]:r[k] for r in expected},
                             {r["rel_path"]:r[k] for r in ordered})

    def test_offset_precision_and_duplicate_identity(self):
        rows = []
        for i, value in enumerate(["2026-01-02T04:00:00.5Z", "2026-01-02T05:00:00.125+01:00",
                                   "2026-01-02T04:00:00.5Z"]):
            row = ingest.index_one(self.timed_photo(value), self.root)
            row["rel_path"] = f"{i}.JPG"
            rows.append(row)
        ordered = ingest.chronological_split(rows)
        self.assertEqual([r["rel_path"] for r in ordered], ["1.JPG", "0.JPG", "2.JPG"])
        self.assertEqual(ordered[2]["role"], "duplicate")
        self.assertEqual(ordered[2]["duplicate_of"], ordered[1]["name"])

    def test_check_zone_cannot_reorder_model_pairs(self):
        import sfm
        raw = self.root / 'raw'
        raw.mkdir()

        def write(i, zone):
            stamp = f'2026-01-02T04:{i // 60:02d}:{i % 60:02d}{zone}'
            data = self.timed_photo(stamp).read_bytes()
            # Only generated frames. Keep the camera positions fixed per filename.
            packet = (f'drone-dji:GpsLatitude="22" drone-dji:GpsLongitude="{12+i/10000}" '
                      'drone-dji:RelativeAltitude="30"').encode()
            (raw / f'{i:03d}.JPG').write_bytes(
                data[:2] + b'\xff\xe1' + struct.pack('>H', len(packet)+2) + packet + data[2:])

        def run(name):
            target = self.root / name
            target.mkdir()
            ingest.stage(name, raw, target)
            src, model = ingest.verified(target)
            self.assertEqual(len(model), 188)
            return src, model, set(sfm.pairs(model))

        for i in range(200):
            write(i, '+01:00' if i % 2 else 'Z')
        before, models, pairs = run('zoned')
        check = next(t for t in before['files'] if t['role'] == 'check' and t['dt'].endswith('Z'))
        write(int(Path(check['filename']).stem), '')
        after, other, changed = run('mixed')
        roles = lambda r: {q['name']: (q['rel_path'], q['role']) for q in r['files']}
        self.assertEqual(roles(before), roles(after))
        self.assertEqual({q['name']: q for q in models}, {q['name']: q for q in other})
        self.assertEqual((len(pairs - changed), len(changed - pairs)), (0, 0))
        self.assertEqual(models, other)

    def test_exif_offset_and_subseconds_have_distinct_sources(self):
        stamp = '2026:01:02 05:00:00'
        for endian in ('>', '<'):
            for original in (True, False):
                exif = Image.Exif()
                exif.endian = endian
                if original:
                    exif[34665] = {36867: stamp, 36881: '+02:00', 37521: '251',
                                   36880: '+01:00', 37520: '000001'}
                else:
                    exif[34665] = {36880: '+02:00', 37520: '251129'}
                exif[306] = stamp
                path = self.root / 'clock.JPG'
                Image.new('RGB', (24, 20)).save(path, exif=exif)
                for reader in (dji_meta.parse_one, ingest.index_one):
                    with self.subTest(endian=endian, original=original, reader=reader.__name__):
                        row = reader(path, self.root)
                        fraction = '251000' if original else '251129'
                        self.assertEqual(row['dt_sort'], '2026-01-02T03:00:00.' + fraction)
                        self.assertEqual(row['dt_basis'], 'UTC')
                        self.assertLess(row['dt_sort'], '2026-01-02T04:00:00')
                        if reader is ingest.index_one:
                            self.assertEqual(row['split_dt'], stamp)

    def test_invalid_zone_is_not_implicitly_normalised(self):
        for zone in ('+01:60', '-0061', '+24:00', '+0060', '+99:99'):
            with self.subTest(zone=zone):
                result = dji_meta.capture_time(None, None, '2026-01-02T04:00:00' + zone)
                self.assertEqual(result['dt_source'], 'missing')
        exif = Image.Exif()
        exif[34665] = {36867: '2026:01:02 05:00:00', 36881: '+01:60'}
        path = self.root / 'invalid.JPG'
        Image.new('RGB', (24, 20)).save(path, exif=exif)
        for reader in (dji_meta.parse_one, ingest.index_one):
            self.assertEqual(reader(path, self.root)['dt_source'], 'missing')
