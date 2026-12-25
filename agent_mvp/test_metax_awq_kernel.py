import re
import unittest
from pathlib import Path


class TestMetaXAWQKernelSource(unittest.TestCase):
    def test_dynamic_zero_point_lookup_uses_group_size(self):
        source = (Path(__file__).parent / "infinilm_patch" / "metax_provider" / "provider.maca")
        text = source.read_text(encoding="utf-8")
        self.assertRegex(text, r"const uint64_t group_size\s*=\s*K\s*/\s*G;")
        self.assertRegex(
            text,
            r"const uint64_t g\s*=\s*\(i\s*/\s*\(group_size\s*\*\s*N\)\)\s*\*\s*N\s*\+\s*n;",
        )
        self.assertNotIn("i / (uint64_t(G) * N)", text)


if __name__ == "__main__":
    unittest.main()
