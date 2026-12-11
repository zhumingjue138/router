"""Offline checks of the Router version gate; no model, NPU or network use."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parent / 'start_pd_baseline_router.sh'


class VersionGateTests(unittest.TestCase):
    def invoke(self, version):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        fake = root / 'router executable'
        marker = root / 'launched'
        fake.write_text(
            '#!/usr/bin/env bash\n'
            'if [[ "${1:-}" == --version ]]; then\n'
            '  echo "DEBUG: Main function started"\n'
            '  printf "%s\\n" "$FAKE_ROUTER_VERSION"\n'
            '  exit 0\n'
            'fi\n'
            'touch "$LAUNCH_MARKER"\n', encoding='utf-8')
        fake.chmod(0o755)
        environment = dict(os.environ, BLOG_ROOT=str(root), CH_ROUTER_BIN=str(fake),
                           BASELINE_RUN_DIR=str(root / 'run'), FAKE_ROUTER_VERSION=version,
                           LAUNCH_MARKER=str(marker))
        result = subprocess.run(['bash', str(SCRIPT), '--dry-run'], env=environment,
                                text=True, capture_output=True, timeout=10)
        self.assertFalse(marker.exists())
        return result

    def test_debug_output_before_exact_baseline_version_is_accepted(self):
        result = self.invoke('vllm-router 0.1.15')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--kv-connector nixl', result.stdout)

    def test_personal_branch_version_is_rejected_before_launch(self):
        result = self.invoke('vllm-router 0.1.17')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Expected official baseline version', result.stderr)

    def test_version_suffix_or_debug_path_cannot_pass_as_exact_tag_version(self):
        for version in ('vllm-router 0.1.15-custom', 'DEBUG: /tmp/vllm-router 0.1.15'):
            with self.subTest(version=version):
                self.assertNotEqual(self.invoke(version).returncode, 0)


if __name__ == '__main__':
    unittest.main()
