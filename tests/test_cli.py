"""Public examples and experiment scheduling without a GPU."""

import sys

from scripts import demo, launch_grid, run_lm


def test_dry_run_does_not_require_gpu_discovery(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["launch_grid", "--preset", "pp2", "--dry-run",
                                     "--out", str(tmp_path)])
    monkeypatch.setattr(launch_grid, "gpu_indices", lambda: sys.exit("unexpected GPU query"))
    launch_grid.main()
    assert "30 total, 0 done, 30 to run" in capsys.readouterr().out
    assert not list(tmp_path.iterdir())


def test_cpu_demo(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["demo", "--device", "cpu"])
    demo.main()


def test_lm_defaults_do_not_require_checkpoints(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(sys, "argv", ["run_lm", "--task", "mqar", "--out", str(tmp_path)])
    monkeypatch.setattr(run_lm, "run_lm_cell", lambda arm, *args, **kwargs: calls.append(arm))
    run_lm.main()
    assert set(calls) == {"step2-gdn2", "step2-mamba2", "d1-gdn2", "d1-mamba2", "attn"}
