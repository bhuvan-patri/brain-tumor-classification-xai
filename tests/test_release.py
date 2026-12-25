"""Run with python -m unittest discover -s tests from the project root."""

import os
import shutil
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from verify_results import LABELS, TEST_CSV, read_predictions


class SavedPredictions(unittest.TestCase):
    def test_saved_counts_and_errors(self):
        counts = read_predictions(TEST_CSV)
        self.assertEqual(sum(counts.values()), 1311)
        self.assertEqual(sum(counts[label, label] for label in LABELS), 1307)
        errors = {(a, b): count for (a, b), count in counts.items() if a != b}
        self.assertEqual(errors, {
            ("Glioma", "Meningioma"): 1,
            ("No Tumor", "Glioma"): 1,
            ("Pituitary", "Meningioma"): 2,
        })

    def test_reject_invalid_results(self):
        header = "filename,true_class,predicted_class\n"
        row = "one.png,Glioma,Glioma\n"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.csv"
            for bad in ("missing\n", header, header + row * 2, header + "x.png,Glioma,Unknown\n"):
                with self.subTest(csv=bad), self.assertRaises(ValueError):
                    path.write_text(bad, encoding="utf-8")
                    read_predictions(path)


class Dashboard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # app1 creates reports and a local database. Isolate them from user data.
        workspace = tempfile.TemporaryDirectory()
        cls.addClassCleanup(workspace.cleanup)
        cls.addClassCleanup(os.chdir, Path.cwd())
        for split in ("train", "test"):
            shutil.copy(TEST_CSV.with_name(f"results_{split}.csv"), workspace.name)
        os.chdir(workspace.name)
        import app1
        cls.service = app1

    def setUp(self):
        self.client = self.service.app.test_client()

    def test_dashboard_without_checkpoint(self):
        self.assertEqual(self.client.get("/health").get_json(), {"ok": True})
        self.assertEqual(self.client.get("/dashboard").location, "/login")
        account = {"username": "local-test", "password": os.urandom(16).hex()}
        self.assertEqual(self.client.post("/register", data=account).location, "/login")
        self.assertEqual(self.client.post("/login", data=account).location, "/dashboard")
        with patch.object(self.service, "get_model") as loader:
            page = self.client.get("/dashboard")
            self.assertEqual(page.status_code, 200)
            self.assertIn(b"Test Report", page.data)
            self.assertAlmostEqual(self.service.test_accuracy_row, 1307 / 1311)
            loader.assert_not_called()

    def test_unavailable_download_leaves_no_upload(self):
        with self.client.session_transaction() as session:
            session["user"] = "local-test"
        with patch.object(self.service.gdown, "download", side_effect=OSError("offline")):
            response = self.client.post(
                "/dashboard",
                data={"file": (BytesIO(b"test input"), "example.png")},
                follow_redirects=True,
            )
        self.assertEqual(response.status_code, 200)
        self.assertIn(self.service.MODEL_PATH.encode(), response.data)
        self.assertIn(b"Test Report", response.data)
        self.assertFalse(Path("uploads/example.png").exists())
        self.assertIsNone(self.service.model)
