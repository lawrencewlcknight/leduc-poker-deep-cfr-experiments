"""Check submission arguments offline. Only a recording stub is on PATH for gcloud."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


@pytest.mark.parametrize("mode,location,expected", [
    ([], "", 0),
    (["--submit"], "US-CENTRAL1\tregion", 1),
    (["--submit"], "EUROPE-WEST1\tregion", 0),
])
def test_combined_launcher(tmp_path, mode, location, expected):
    repo = Path(__file__).resolve().parents[1]
    script = tmp_path / "gcp/launch_exp36_exp37.sh"
    script.parent.mkdir()
    shutil.copyfile(repo / "gcp" / script.name, script)
    for name in ("dirname", "date"):
        (tmp_path / name).symlink_to(shutil.which(name))
    (tmp_path / "python3").symlink_to(sys.executable)
    stub = tmp_path / "gcloud"
    stub.write_text('''#!/bin/bash
echo "$*" >> calls
if [[ "$1" == storage ]]; then echo "$LOCATION"; fi
''')
    stub.chmod(0o755)
    result = subprocess.run(["/bin/bash", str(script), *mode], cwd=tmp_path,
                            env=dict(os.environ, PATH=str(tmp_path), PYTHONPATH=str(repo),
                                     LOCATION=location), capture_output=True, text=True)
    assert result.returncode == expected, result.stderr
    configs = sorted(tmp_path.glob("outputs/*/job.json"))
    assert len(configs) == 2
    for path in configs:
        assert json.loads(path.read_text())["taskGroups"][0]["taskCount"] == 5
    log = tmp_path / "calls"
    if not mode:
        assert not log.exists()
        return
    check, *submissions = log.read_text().splitlines()
    assert check.startswith("storage buckets describe gs://praxis-citron-391817-leduc-poker-results ")
    if expected:
        assert not submissions
        return
    assert len(submissions) == 2
    for call, path, suffix in zip(submissions, configs, ("", "-train")):
        job_id = path.parent.name + suffix
        assert job_id in result.stdout
        assert call == (f"batch jobs submit {job_id} --project praxis-citron-391817 "
                        f"--location us-central1 --config {path.relative_to(tmp_path)}")
