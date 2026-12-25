import json
import os
import subprocess
import time
from pathlib import Path

SCRIPT = Path(__file__).parent.parent / "scripts" / "claude_stop_hook.sh"


def _wait_for(predicate, timeout=30.0):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.1)


def test_stop_hook_returns_at_once_and_runs_saves_one_at_a_time(tmp_path):
    calls = tmp_path / "calls"
    fake_uv = tmp_path / "uv"
    fake_uv.write_text(
        "#!/bin/bash\n"
        f'echo "start ${{@: -1}}" >> "{calls}"\n'
        "sleep 1\n"
        f'echo "end ${{@: -1}}" >> "{calls}"\n'
        '[ "${@: -1}" != fail ]\n',
        encoding="utf-8",
    )
    fake_uv.chmod(0o755)
    log = tmp_path / "hook.log"
    env = {**os.environ, "UV": str(fake_uv), "KASANE_HOOK_LOG": str(log)}

    for transcript in ("first", "fail"):
        started = time.monotonic()
        subprocess.run(
            ["bash", str(SCRIPT)],
            input=json.dumps({"transcript_path": transcript}),
            env=env,
            text=True,
            capture_output=True,
            check=True,
        )
        assert time.monotonic() - started < 1.0

    _wait_for(lambda: log.exists() and "exited with status 1" in log.read_text())
    lines = calls.read_text().splitlines()
    assert len(lines) == 4
    # start と end が交互に並べば、重なって実行されていない
    assert [line.split()[0] for line in lines] == ["start", "end"] * 2
    assert {line.split()[1] for line in lines} == {"first", "fail"}
