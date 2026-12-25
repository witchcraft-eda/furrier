"""Exercise release controls without contacting crates.io or starting Cargo."""

from contextlib import ExitStack, redirect_stderr, redirect_stdout
import io
import json
import subprocess
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

import publish


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        self.packages = [
            {"name": name, "version": "0.1.0", "publish": None, "dependencies": []}
            for name in ("furrier-core", "furrier")
        ]
        self.git_status = ""

        stack = ExitStack()
        self.addCleanup(stack.close)

        self.check_output = stack.enter_context(
            patch("publish.subprocess.check_output", side_effect=self._fake_check_output)
        )
        self.run_command = stack.enter_context(patch("publish.subprocess.run"))
        self.index = stack.enter_context(patch("publish.urlopen"))
        stack.enter_context(redirect_stdout(io.StringIO()))
        self.errors = stack.enter_context(redirect_stderr(io.StringIO()))

    def _fake_check_output(self, cmd, **kwargs):
        if cmd[:2] == ["git", "status"]:
            return self.git_status
        return json.dumps({"packages": self.packages})

    def test_default_checks_then_dry_runs_the_workspace(self):
        self.git_status = " M README.md\n"  # dry-run allows dirty tree
        self.assertEqual(publish.main([]), 0)

        commands = [call.args[0] for call in self.run_command.call_args_list]
        self.assertEqual(
            commands[0],
            ["cargo", "fmt", "--check", "-p", "furrier-core", "-p", "furrier"],
        )
        self.assertIn(["cargo", "test", "--workspace", "--all-features"], commands[:-1])
        self.assertTrue(all(call.kwargs["check"] for call in self.run_command.call_args_list))
        self.assertEqual([cmd for cmd in commands if cmd[1] == "publish"], [commands[-1]])
        self.assertEqual(commands[-1], [
            "cargo", "publish", "--workspace", "--registry", "crates-io",
            "--all-features", "--dry-run", "--allow-dirty",
        ])

    def test_publish_rejects_dirty_worktree(self):
        self.git_status = " M Cargo.toml\n"
        self.assertEqual(publish.main(["--publish"]), 1)
        self.assertIn("uncommitted changes", self.errors.getvalue())
        self.run_command.assert_not_called()

    def test_failed_checks_stop_publication(self):
        self.run_command.side_effect = subprocess.CalledProcessError(1, "cargo fmt")
        self.assertEqual(publish.main(["--publish"]), 1)
        self.run_command.assert_called_once_with(
            ["cargo", "fmt", "--check", "-p", "furrier-core", "-p", "furrier"],
            cwd=publish.ROOT,
            check=True,
        )

    def test_interrupted_upload_suggests_resuming(self):
        with patch("publish.check_workspace"):
            self.run_command.side_effect = subprocess.CalledProcessError(101, "cargo publish")
            self.assertEqual(publish.main(["--publish"]), 101)

        self.assertIn("--resume --publish", self.errors.getvalue())
        self.run_command.assert_called_once()

    def test_skips_private_registry_and_non_publishable_packages(self):
        self.packages.extend([
            {"name": "internal-only", "version": "0.1.0", "publish": ["corp-reg"], "dependencies": []},
            {"name": "unpublishable", "version": "0.1.0", "publish": [], "dependencies": []},
            {"name": "explicit-crates-io", "version": "0.1.0", "publish": ["crates-io"], "dependencies": []},
        ])

        self.assertTrue(publish.is_crates_io_publishable(self.packages[0]))
        self.assertFalse(publish.is_crates_io_publishable(self.packages[2]))
        self.assertFalse(publish.is_crates_io_publishable(self.packages[3]))
        self.assertTrue(publish.is_crates_io_publishable(self.packages[4]))

        self.index.side_effect = [
            io.BytesIO(b'{"vers":"0.1.0","yanked":false}'),
            io.BytesIO(b'{"vers":"0.1.0","yanked":false}'),
            io.BytesIO(b'{"vers":"0.1.0","yanked":false}'),
        ]

        # Only the 3 crates-io-publishable crates are queried on --resume.
        self.assertEqual(publish.main(["--resume"]), 0)
        self.assertEqual(self.index.call_count, 3)
        self.run_command.assert_not_called()

    def test_publish_verifies_external_path_dependencies_on_crates_io(self):
        self.packages[0]["dependencies"] = [
            {
                "name": "gemmstone-scheduler",
                "req": "^0.2.0",
                "kind": None,
                "registry": None,
                "path": "/workspace/gemmstone/crates/gemmstone-scheduler",
            }
        ]

        # Older 0.1.0 release does not satisfy ^0.2.0 and blocks --publish before Cargo runs.
        self.index.return_value = io.BytesIO(b'{"vers":"0.1.0","yanked":false}')
        self.assertEqual(publish.main(["--publish"]), 1)
        self.assertIn("gemmstone-scheduler ^0.2.0", self.errors.getvalue())
        self.run_command.assert_not_called()

        # Published 0.2.0 dependency allows --publish to proceed.
        self.index.return_value = io.BytesIO(b'{"vers":"0.2.0","yanked":false}')
        self.assertEqual(publish.main(["--publish"]), 0)
        self.assertEqual(
            self.index.call_args.args[0].full_url,
            "https://index.crates.io/ge/mm/gemmstone-scheduler",
        )
        self.assertTrue(self.run_command.called)

    def test_resume_skips_only_exact_versions(self):
        self.index.side_effect = [
            io.BytesIO(b'{"vers":"0.1.0","yanked":false}'),
            io.BytesIO(b'{"vers":"0.0.1","yanked":false}'),
        ]

        self.assertEqual(publish.main(["--publish", "--resume"]), 0)
        self.assertEqual(
            self.index.call_args_list[0].args[0].full_url,
            "https://index.crates.io/fu/rr/furrier-core",
        )
        command = self.run_command.call_args.args[0]
        self.assertEqual(command[-2:], ["--exclude", "furrier-core"])
        self.assertNotIn("--dry-run", command)
        self.assertNotIn("--allow-dirty", command)

    def test_resume_alone_only_previews(self):
        self.index.side_effect = [
            io.BytesIO(b'{"vers":"0.1.0","yanked":false}'),
            HTTPError("url", 404, "Not Found", {}, None),
        ]

        self.assertEqual(publish.main(["--resume"]), 0)
        command = self.run_command.call_args.args[0]
        self.assertIn("--dry-run", command)
        self.assertEqual(command[-2:], ["--exclude", "furrier-core"])

    def test_finished_release_is_a_no_op(self):
        self.index.side_effect = [io.BytesIO(b'{"vers":"0.1.0","yanked":false}') for _ in range(2)]
        self.assertEqual(publish.main(["--resume", "--publish"]), 0)
        self.run_command.assert_not_called()

    def test_resume_rejects_yanked_versions(self):
        self.index.return_value = io.BytesIO(b'{"vers":"0.1.0","yanked":true}')
        self.assertEqual(publish.main(["--resume", "--publish"]), 1)
        self.assertIn("yanked", self.errors.getvalue())
        self.run_command.assert_not_called()

    def test_index_failure_stops_publication(self):
        self.index.side_effect = HTTPError("url", 429, "Too Many Requests", {}, None)
        self.assertEqual(publish.main(["--resume", "--publish"]), 1)
        self.run_command.assert_not_called()
