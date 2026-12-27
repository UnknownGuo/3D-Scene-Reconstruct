import unittest,importlib.util
from pathlib import Path
import json

class Report(unittest.TestCase):
    def test_all_sites_and_counts(self):
        self.assertIsNotNone(importlib.util.find_spec('report_fx'),'no fallback report')
        from report_fx import summarize
        data=json.loads(Path('pilot3/validation.json').read_text())
        md=summarize(data)
        self.assertIn(str(data['frames']),md)
        for p in data['sites']:
            self.assertIn('| '+p['site']+' |',md)
        for name in ['gate','picnic_table','bench','pole','lamp','fence']:
            self.assertIn(name,md)
        self.assertIn('非独立',md)
        self.assertIn('inferred',md)
