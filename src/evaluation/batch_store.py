"""Stamped, atomic checkpoints for Phase 6A."""

import json
from hashlib import sha256
import platform
from pathlib import Path

import numpy as np

from src.evaluation.scenarios import N, PROFILE, RESERVE, SCHEMA, scenario_manifest
from src.evaluation.smoke import input_hashes
from src.evaluation.stamping import output_label
from src.world.model import ROOT


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def validate_manifest(manifest, stamp, hashes, *, n=N, reserve=RESERVE):
    if (manifest.get("output_label") != stamp or manifest.get("input_sha256") != hashes
            or manifest.get("schema") != SCHEMA or digest(manifest.get("profile")) != digest(PROFILE)):
        raise ValueError("Scenario manifest stamp, input hashes or frozen profile disagree")
    expected = {"full": n, "compact": n, "train": n, "holdout": n, "reserve": reserve}
    keys, worlds = set(), set()
    for group, count in expected.items():
        definitions = manifest["groups"].get(group, [])
        if len(definitions) != count:
            raise ValueError(f"Scenario group {group} needs {count} definitions")
        for definition in definitions:
            key = definition["id"]
            placement = digest([definition["grid"], definition["depot"], sorted(definition["stops"])])
            if key in keys or placement in worlds:
                raise ValueError("Duplicate scenario ID or physical placement")
            keys.add(key)
            worlds.add(placement)
    if [row["scenario"] for row in manifest["request_oracles"]] != [
        row["id"] for row in manifest["groups"]["full"]
    ]:
        raise ValueError("Request oracles and full scenario identifiers disagree")


class BatchStore:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.stamp = output_label(False)
        self.hashes = input_hashes()
        self.path = self.folder / "scenario_manifest.json"
        self.manifest = None

    def prepare(self, official):
        if not self.path.exists():
            members = read_json(ROOT / "config" / "members.json")
            manifest = scenario_manifest(official, [cms for _, cms in members])
            write_json(self.path, {**manifest, "output_label": self.stamp, "input_sha256": self.hashes,
                                  "environment": {"python": platform.python_version(), "numpy": np.__version__,
                                                  "os": platform.platform(), "cpu": platform.processor()}})
        return self.load()

    def load(self):
        if not self.path.is_file():
            raise ValueError(f"No scenario manifest at {self.path}. Start a measured batch first.")
        self.manifest = read_json(self.path)
        validate_manifest(self.manifest, self.stamp, self.hashes)
        return self.manifest

    def record_path(self, stage, key):
        return self.folder / "raw" / stage / f"{key}.json"

    def save(self, stage, key, value):
        write_json(self.record_path(stage, key), {
            "output_label": self.stamp, "input_sha256": self.hashes,
            "scenario_manifest_sha256": digest(self.manifest), "stage": stage, "key": key,
            "record": value,
        })

    def get(self, stage, key):
        path = self.record_path(stage, key)
        if not path.is_file():
            return None
        value = read_json(path)
        if (value["output_label"] != self.stamp or value["input_sha256"] != self.hashes
                or value["scenario_manifest_sha256"] != digest(self.manifest)
                or (value["stage"], value["key"]) != (stage, key)):
            raise ValueError(f"Checkpoint identity mismatch for {stage}/{key}")
        return value["record"]
