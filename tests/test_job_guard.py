"""The build file cannot be changed while a batch grows from it; job_stop stops a job."""
import json
import os
import subprocess
import time

from agml_agent import helios_tools as ht
from agml_agent import mcp_server, runs


def _job(jobs, run, kind="batch"):
    d = jobs / "20261222-010101-batch"
    d.mkdir(parents=True)
    p = subprocess.Popen(["sleep", "30"], start_new_session=True)
    link = (run / "memory/sim/triticum_aestivum").relative_to(ht.ROOT).as_posix()
    (d / "job.json").write_text(json.dumps({"job_id": d.name, "kind": kind, "pid": p.pid, "started": "now",
                                            "command": f"python batch.py grow {link} lib --n 60"}))
    return d, p


def test_edits_refused_while_a_batch_grows_from_the_folder(tmp_path, monkeypatch):
    run = ht.ROOT / "runs" / f"_guard_test_{os.getpid()}"
    jobs = tmp_path / "jobs"
    monkeypatch.setattr(runs, "active", lambda: run)
    d, p = _job(jobs, run)
    try:
        err = mcp_server._growing("memory/sim/triticum_aestivum/foundation.py", jobs)
        assert err and "is growing from" in err and "job_stop" in err
        assert mcp_server._growing("notes/x.md", jobs) is None                     # other files are free
        assert ht.stop(d.name, jobs)["ok"]
        time.sleep(0.2)
        assert p.poll() is not None                                                # the process group is gone
        assert mcp_server._growing("memory/sim/triticum_aestivum/foundation.py", jobs) is None
        assert not ht.stop(d.name, jobs)["ok"]                                    # not running any more
    finally:
        p.kill()
