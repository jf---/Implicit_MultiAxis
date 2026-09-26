"""End-to-end dry runs of the training pipelines on CPU.

One batch of one epoch through each pipeline, from config to written
outputs. Unit tests cover the loss terms; these catch the wiring between
them. Each of the following broke ``pixi run support-free`` on this branch
while the rest of the suite stayed green:

- ``meshio`` missing from the environment, so pyvista could not read the
  ``.ele`` volume mesh;
- ``torch.load`` without ``map_location`` on the CUDA-saved shipped
  checkpoints, which fails on CPU and MPS alike;
- ``field_losses.add_collision_losses`` still passing ``limVals=`` after the
  ``CollisionLoss`` methods were renamed to ``lim_vals``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
EXAMPLES = ROOT / "examples"
if str(EXAMPLES) not in sys.path:
    sys.path.insert(0, str(EXAMPLES))

from sdfField import build_sdf_network, save_sdf_checkpoint
from training_dataclasses import load_config


def _dry_run_config(tmp_path: Path, source: Path, **overrides) -> Path:
    values = json.loads(source.read_text())
    values.update(
        device="cpu",
        epoch_count=2,
        dry_run_batches=1,
        show_progress=False,
        output_dir=str(tmp_path / "out"),
        **overrides,
    )
    path = tmp_path / "config.json"
    path.write_text(json.dumps(values))
    return path


@pytest.fixture
def in_repo_root(monkeypatch):
    # Configs use repository-relative mesh and checkpoint paths.
    monkeypatch.chdir(ROOT)


def test_support_free_pipeline_dry_run(tmp_path, in_repo_root):
    import support_free_pipeline

    config = load_config(
        _dry_run_config(
            tmp_path,
            EXAMPLES / "configs" / "support_free_config.json",
            input_batch_target_size=50,
            boundary_batch_target_size=200,
            base_batch_size=500,
        )
    )
    _, _, records = support_free_pipeline.run_training(config)

    assert len(records["total"]) == 1
    assert (tmp_path / "out" / "losses" / "loss_collision.txt").exists()


def test_milling_pipeline_dry_run(tmp_path, in_repo_root):
    import milling_pipeline

    # An untrained SDF network exercises the same code path as a trained one.
    sdf_path = tmp_path / "part_sdf.pt"
    save_sdf_checkpoint(build_sdf_network("cpu"), sdf_path)
    config = load_config(
        _dry_run_config(
            tmp_path,
            EXAMPLES / "configs" / "milling_cup_config.json",
            sdf_checkpoint_path=str(sdf_path),
            max_input_points=300,
            input_batch_target_size=50,
            planar_init_epochs=1,
        )
    )
    _, data, records, reports = milling_pipeline.run_training(config)

    assert data.domain_point_count > data.input_points.shape[0] == 300
    assert len(records["total"]) == 1
    assert set(reports) == {"initial", "epoch_00001"}
    assert set(reports["initial"]) == {"in_layer1", "in_model1", "in_model2", "in_model3"}
    written = json.loads((tmp_path / "out" / "violations.json").read_text())
    assert written["initial"]["in_model1"]["domain_points"] == 300
    assert (tmp_path / "out" / "checkpoints" / "milling_planar_init.pt").exists()
