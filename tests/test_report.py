"""Report ignition, in-distribution LR pick, and table contents."""
import json

from src.report import write_report
from src.train import cell_run_name


def _write_cell(out, arm, family, degree2, seed, lr, train_L=128,
                r2_train_curve=None, r2_256=0.1, r2_512=0.0, r2_1024=-0.01,
                steps=20000, supervision="per_position"):
    (out / "logs").mkdir(parents=True, exist_ok=True)
    name = cell_run_name(arm, seed, lr, train_L, supervision)
    curve = r2_train_curve or [(500, -0.01), (2000, 0.99)]
    with open(out / "logs" / f"{name}.jsonl", "w") as f:
        for step, r2t in curve:
            f.write(json.dumps({
                "step": step, "loss": 0.001, "lr": lr,
                f"r2_{train_L}": r2t, "r2_256": r2_256,
                "r2_512": r2_512, "r2_1024": r2_1024,
            }) + "\n")
    return (f"{arm},{family},{degree2},{seed},{lr},{steps},100,{train_L},"
            f"{supervision},{r2_256},{r2_512},{r2_1024},0.001,1.0\n")


def test_ignition_uses_train_L_not_256(tmp_path):
    csv_body = (
        "arm,family,use_degree2,seed,lr,steps,params,train_L,supervision,"
        "r2_256,r2_512,r2_1024,final_train_loss,wall_s\n")
    csv_body += _write_cell(
        tmp_path, "attn", "attention", False, 0, 0.0003,
        r2_train_curve=[(500, -0.01), (2000, 0.99)],
        r2_256=0.17, r2_1024=-0.01)
    csv_body += _write_cell(
        tmp_path, "step2-gdn2", "gdn2", True, 0, 0.0003,
        r2_train_curve=[(500, 0.91)],
        r2_256=0.99, r2_512=0.98, r2_1024=0.96)
    (tmp_path / "results.csv").write_text(csv_body)
    write_report(tmp_path)
    text = (tmp_path / "REPORT.md").read_text()
    assert "r2@128" in text
    assert "Signed-area length transfer" in text
    attn_row = next(ln for ln in text.splitlines() if ln.startswith("| attn |"))
    assert "never" not in attn_row
    assert "2000" in text.split("### Per-seed")[1]
    assert "### Per-seed" in text
    assert "Fixed increment scale" not in text


def test_best_lr_uses_in_distribution_r2(tmp_path):
    csv_body = (
        "arm,family,use_degree2,seed,lr,steps,params,train_L,supervision,"
        "r2_256,r2_512,r2_1024,final_train_loss,wall_s\n")
    # high r2_256 but never fits train_L
    csv_body += _write_cell(
        tmp_path, "d1-gdn2", "gdn2", False, 0, 0.001,
        r2_train_curve=[(500, 0.1), (20000, 0.1)],
        r2_256=0.9, r2_1024=-1.0)
    # lower r2_256, actually solves train_L
    csv_body += _write_cell(
        tmp_path, "d1-gdn2", "gdn2", False, 0, 0.0003,
        r2_train_curve=[(500, 0.2), (20000, 0.99)],
        r2_256=0.7, r2_1024=-0.5)
    (tmp_path / "results.csv").write_text(csv_body)
    write_report(tmp_path)
    text = (tmp_path / "REPORT.md").read_text()
    # summary table should pick 0.0003
    summary = [ln for ln in text.splitlines() if ln.startswith("| d1-gdn2 |")][0]
    assert "0.0003" in summary


def test_probe_csv_adds_same_sigma_columns(tmp_path):
    csv_body = (
        "arm,family,use_degree2,seed,lr,steps,params,train_L,supervision,"
        "r2_256,r2_512,r2_1024,final_train_loss,wall_s\n")
    csv_body += _write_cell(
        tmp_path, "step2-gdn2", "gdn2", True, 0, 0.0003,
        r2_256=0.99, r2_512=0.98, r2_1024=0.96)
    (tmp_path / "results.csv").write_text(csv_body)
    (tmp_path / "probe.csv").write_text(
        "arm,seed,lr,steps,train_L,supervision,law,L,r2\n"
        "step2-gdn2,0,0.0003,20000,128,per_position,same_sigma,256,0.95\n"
        "step2-gdn2,0,0.0003,20000,128,per_position,same_sigma,512,0.90\n"
        "step2-gdn2,0,0.0003,20000,128,per_position,same_sigma,1024,0.80\n")
    write_report(tmp_path)
    text = (tmp_path / "REPORT.md").read_text()
    assert "r2ss@256" in text
    assert "Fixed increment scale" in text


def test_missing_train_length_does_not_select_by_transfer(tmp_path):
    csv_body = (
        "arm,family,use_degree2,seed,lr,steps,params,train_L,supervision,"
        "r2_256,r2_512,r2_1024,final_train_loss,wall_s\n")
    csv_body += _write_cell(tmp_path, "step2-gdn2", "gdn2", True, 0, 0.001,
                            r2_256=0.99, r2_1024=0.99)
    next((tmp_path / "logs").glob("*.jsonl")).write_text('{"step": 20000}\n')
    (tmp_path / "results.csv").write_text(csv_body)
    write_report(tmp_path)
    summary, detail = (tmp_path / "REPORT.md").read_text().split("### Per-seed")
    assert "| step2-gdn2 |" not in summary
    assert "| step2-gdn2 | 0 | 0.001 | — | +0.990" in detail


def test_transfer_does_not_break_ties_and_log_contains_fixed_scale(tmp_path):
    csv_body = (
        "arm,family,use_degree2,seed,lr,steps,params,train_L,supervision,"
        "r2_256,r2_512,r2_1024,final_train_loss,wall_s\n")
    for lr, score in [(0.001, 0.99), (0.0003, 0.2)]:
        csv_body += _write_cell(tmp_path, "d1-gdn2", "gdn2", False, 0, lr,
                                train_L=256, r2_256=0.8, r2_1024=score)
    for log in (tmp_path / "logs").glob("*.jsonl"):
        log.write_text('{"step": 20000, "r2_256": 0.8, "r2ss_1024": 0.123}\n')
    (tmp_path / "results.csv").write_text(csv_body)
    write_report(tmp_path)
    summary = (tmp_path / "REPORT.md").read_text().split("### Per-seed")[0]
    assert "| d1-gdn2 | 0.0003 |" in summary
    assert "| d1-gdn2 | 0.001 |" not in summary
    assert summary.count("r2@256") == 1
    assert "+0.123" in summary
