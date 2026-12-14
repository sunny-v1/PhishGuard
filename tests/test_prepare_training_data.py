import csv
import io
import tempfile
import unittest
import zipfile
from pathlib import Path

import pandas as pd

from phishguard.prepare_training_data import prepare_dataset, write_dataset


class PrepareTrainingDataTests(unittest.TestCase):
    def test_builds_balanced_url_label_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            phishtank_path = root / "phishtank.csv"
            pd.DataFrame({
                "phish_id": [1, 2],
                "url": [
                    "http://bad.example/login",
                    "https://phish.example/verify",
                ],
            }).to_csv(phishtank_path, index=False)
            tranco_path = root / "tranco.zip"
            with zipfile.ZipFile(tranco_path, "w") as archive:
                buffer = io.StringIO()
                writer = csv.writer(buffer)
                writer.writerows([
                    ["1", "good.example"],
                    ["2", "another.example"],
                    ["3", "not a domain"],
                ])
                archive.writestr("top-1m.csv", buffer.getvalue())

            dataset = prepare_dataset(phishtank_path, tranco_path, max_per_class=2)
            output_path = root / "data" / "urls.csv"
            write_dataset(dataset, output_path)
            written = pd.read_csv(output_path)

        self.assertEqual(list(written.columns), ["url", "label"])
        self.assertEqual(written["label"].value_counts().to_dict(), {0: 2, 1: 2})
        self.assertTrue(written["url"].str.startswith(("http://", "https://")).all())
        self.assertNotIn("not a domain", written["url"].tolist())

    def test_phishing_url_is_not_relabelled_as_benign(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            phishtank_path = root / "phishtank.csv"
            pd.DataFrame({"url": ["https://good.example"]}).to_csv(
                phishtank_path, index=False
            )
            tranco_path = root / "tranco.zip"
            with zipfile.ZipFile(tranco_path, "w") as archive:
                archive.writestr(
                    "top-1m.csv",
                    "1,good.example\n2,benign.example\n",
                )

            dataset = prepare_dataset(phishtank_path, tranco_path)

        self.assertEqual(dataset["label"].value_counts().to_dict(), {0: 1, 1: 1})
        self.assertEqual(
            dataset.loc[dataset["url"] == "https://good.example", "label"].item(),
            1,
        )

    def test_rejects_non_positive_sample_limit(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least 1"):
            prepare_dataset(Path("unused.csv"), Path("unused.zip"), max_per_class=0)


if __name__ == "__main__":
    unittest.main()
