import errno
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from Question_generation.B2.json_io import write_json


class CheckpointWriterTests(unittest.TestCase):
    def test_disk_full_keeps_original_and_removes_incomplete_temp(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'checkpoint.json'
            write_json(path, {'saved': True})
            original = path.read_bytes()
            path.with_suffix('.json.tmp').write_text('partial', encoding='utf8')
            with patch.object(Path, 'write_text', side_effect=OSError(errno.ENOSPC, 'Disk full')):
                with self.assertRaises(OSError) as caught:
                    write_json(path, {'saved': False})
            self.assertEqual(caught.exception.errno, errno.ENOSPC)
            self.assertEqual(path.read_bytes(), original)
            self.assertFalse(path.with_suffix('.json.tmp').exists())
