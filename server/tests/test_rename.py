import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException

from server import main, store, sweeps
from server.schemas import RenameRequest


def manifest() -> dict:
    return {"params": {}, "runs": []}


class FakeManager:
    def __init__(self, busy=()):
        self.busy = set(busy)

    def active_or_queued_names(self):
        return self.busy


class RenameRunTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.experiments = self.root / "Experiments"
        self.sweep_root = self.experiments / "_sweeps"
        self.experiments.mkdir()
        self.patches = [
            patch.object(store, "EXPERIMENTS_ROOT", self.experiments),
            patch.object(sweeps, "EXPERIMENTS_ROOT", self.experiments),
            patch.object(sweeps, "SWEEPS_ROOT", self.sweep_root),
            patch.object(main, "manager", FakeManager()),
        ]
        for active_patch in self.patches:
            active_patch.start()

    def tearDown(self):
        for active_patch in reversed(self.patches):
            active_patch.stop()
        self.temp.cleanup()

    def make_run(self, name: str):
        directory = self.experiments / name
        directory.mkdir()
        (directory / "run.json").write_text(json.dumps(manifest()))
        (directory / "artifact.txt").write_text("preserved")

    def test_rename_moves_directory_and_updates_all_sweep_members(self):
        self.make_run("old")
        self.sweep_root.mkdir()
        for slug in ("one", "two"):
            (self.sweep_root / f"{slug}.json").write_text(json.dumps({
                "slug": slug, "members": [{"run": "old"}, {"run": "other"}],
            }))

        result = main.rename_run("old", RenameRequest(name=" New run "))

        self.assertEqual({"old_name": "old", "name": "New_run"}, result)
        self.assertFalse((self.experiments / "old").exists())
        self.assertEqual("preserved", (self.experiments / "New_run" / "artifact.txt").read_text())
        for slug in ("one", "two"):
            index = json.loads((self.sweep_root / f"{slug}.json").read_text())
            self.assertEqual(["New_run", "other"], [m["run"] for m in index["members"]])

    def test_rejects_missing_empty_collision_and_busy_names(self):
        self.make_run("old")
        self.make_run("taken")
        cases = [
            ("missing", "new", 404, ()),
            ("old", "!!!", 422, ()),
            ("old", "taken", 409, ()),
            ("old", "new", 409, ("old",)),
            ("old", "new", 409, ("new",)),
        ]
        for old, new, status, busy in cases:
            with self.subTest(old=old, new=new, busy=busy), \
                    patch.object(main, "manager", FakeManager(busy)):
                with self.assertRaises(HTTPException) as ctx:
                    main.rename_run(old, RenameRequest(name=new))
                self.assertEqual(status, ctx.exception.status_code)

    def test_sweep_write_failure_rolls_back_directory_and_indexes(self):
        self.make_run("old")
        self.sweep_root.mkdir()
        paths = []
        for slug in ("one", "two"):
            path = self.sweep_root / f"{slug}.json"
            path.write_text(json.dumps({"slug": slug, "members": [{"run": "old"}]}))
            paths.append(path)
        originals = [path.read_text() for path in paths]
        real_write = sweeps._write_index
        calls = 0

        def fail_second(slug, index):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError("disk full")
            real_write(slug, index)

        with patch.object(sweeps, "_write_index", side_effect=fail_second):
            with self.assertRaises(HTTPException) as ctx:
                main.rename_run("old", RenameRequest(name="new"))

        self.assertEqual(500, ctx.exception.status_code)
        self.assertTrue((self.experiments / "old" / "run.json").exists())
        self.assertFalse((self.experiments / "new").exists())
        self.assertEqual(originals, [path.read_text() for path in paths])

    def test_malformed_sweep_rejects_rename_and_restores_directory(self):
        self.make_run("old")
        self.sweep_root.mkdir()
        (self.sweep_root / "broken.json").write_text("not json")

        with self.assertRaises(HTTPException) as ctx:
            main.rename_run("old", RenameRequest(name="new"))

        self.assertEqual(500, ctx.exception.status_code)
        self.assertTrue((self.experiments / "old" / "run.json").exists())
        self.assertFalse((self.experiments / "new").exists())


if __name__ == "__main__":
    unittest.main()
