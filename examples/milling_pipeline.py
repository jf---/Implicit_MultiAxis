"""Rough-milling layer-field optimisation (Dutta et al. 2026, Sec. 5.4 / 7.4, Fig. 22).

The layer field is initialised as a planar height field (Fig. 22(b1)), then
optimised with the layer regularisers and the restored upstream milling
collision terms (paper eq. 40): inter-layer ordering L_cla plus cutter /
holder / spindle part penetration L_clm.

Before and after training the pipeline evaluates every collision term over
the whole domain and writes ``violations.json`` next to the checkpoints; the
planar row is the Fig. 22(b2) collision picture, the final row is what the
paper's claim of collision-free layers is checked against.

Usage:
    python examples/milling_pipeline.py examples/configs/milling_cup_config.json
"""

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

# Allow this example script to import shared modules from the repository root
# when launched directly as `python examples/milling_pipeline.py`.
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pyvista as pv
import torch
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader

from collisionLoss import CollisionLossMilling
from experiment_loaders import build_field_bundle, fit_planar_field, load_milling_geometry_bundle
from field_losses import add_milling_collision_losses, compute_layer_loss, milling_collision_term_names
from repro import resolve_device, set_global_seed
from training_dataclasses import CommonTrainingConfig, load_config, loss_enabled
from training_outputs import (
    append_loss_records,
    checkpoint_dir,
    ensure_output_dirs,
    epoch_progress,
    init_batch_losses,
    init_loss_records,
    output_root,
    save_checkpoint_bundle,
    update_progress,
    write_loss_logs,
    write_timing_log,
)


@dataclass(frozen=True)
class MillingPreparedData:
    """Domain samples and normalisation for one milling run."""

    mesh: pv.PolyData
    input_points: torch.Tensor
    mid_vals: torch.Tensor
    range_vals: torch.Tensor
    x_lim: torch.Tensor
    y_lim: torch.Tensor
    z_lim: torch.Tensor
    domain_point_count: int


def prepare_data(config: CommonTrainingConfig) -> MillingPreparedData:
    """Sample Omega = stock box minus part and normalise it."""
    bundle = load_milling_geometry_bundle(config)
    return MillingPreparedData(
        mesh=bundle["mesh"],
        input_points=bundle["input_points"],
        mid_vals=bundle["mid_vals"],
        range_vals=bundle["range_vals"],
        x_lim=bundle["x_lim"],
        y_lim=bundle["y_lim"],
        z_lim=bundle["z_lim"],
        domain_point_count=bundle["domain_point_count"],
    )


def build_milling_loss(config: CommonTrainingConfig) -> CollisionLossMilling:
    """Milling collision loss backed by the part SDF checkpoint."""
    if not config.sdf_checkpoint_path:
        raise ValueError("milling needs sdf_checkpoint_path (train one with `python sdfField.py train <part>`)")
    return CollisionLossMilling(device=config.device, model_load_path=config.sdf_checkpoint_path)


def planar_init_path(config: CommonTrainingConfig) -> Path:
    prefix = config.checkpoint_prefix or (config.model_name or "model")
    return checkpoint_dir(config) / f"{prefix}_planar_init.pt"


def initial_field(config: CommonTrainingConfig, data: MillingPreparedData):
    """Layer field to start from: a given checkpoint, or a fitted planar field.

    With ``layer_checkpoint_path`` set, that field is loaded as-is. Otherwise
    the planar initialisation is loaded from ``planar_init_checkpoint_path``
    when given, or fitted and saved, so the planar baseline is a file on disk.
    """
    scalar_field = build_field_bundle(config, include_secondary=False)["scalar_field"]
    if config.layer_checkpoint_path:
        return scalar_field

    if config.planar_init_checkpoint_path:
        state = torch.load(config.planar_init_checkpoint_path, map_location=config.device)
        scalar_field.load_state_dict(state["model_state_dict"])
        return scalar_field

    history = fit_planar_field(
        scalar_field,
        data.input_points,
        axis=config.planar_init_axis,
        epochs=config.planar_init_epochs,
        learning_rate=config.planar_init_learning_rate,
    )
    ensure_output_dirs(config)
    path = planar_init_path(config)
    torch.save({"model_state_dict": scalar_field.state_dict(), "fit_loss": history}, path)
    print(f"planar init: {len(history)} epochs, final fit loss {history[-1]:.3e} -> {path}")
    return scalar_field


def violation_report(
    scalar_field,
    milling_loss: CollisionLossMilling,
    data: MillingPreparedData,
    config: CommonTrainingConfig,
    batch_size: int = 200,
) -> dict[str, dict[str, float]]:
    """Evaluate every enabled collision term over the whole domain.

    Returns, per term, the number of sampled envelope points that violate it,
    the number evaluated (inside the domain box, and outside the part for the
    ordering term), the number of domain points with at least one violating
    sample, and the mean hinge loss.
    """
    lim_vals = [data.x_lim, data.y_lim, data.z_lim]
    terms = milling_collision_term_names(config)
    totals = {
        name: {"violating_samples": 0, "evaluated_samples": 0, "violating_points": 0, "loss_sum": 0.0}
        for name, _ in terms
    }
    batches = 0
    for batch in DataLoader(data.input_points.detach(), batch_size=batch_size, shuffle=False):
        batch = batch.requires_grad_(True)
        out = scalar_field(batch)
        for name, method in terms:
            result = getattr(milling_loss, method)(batch, out["grads"], out["scalars"], scalar_field, lim_vals=lim_vals)
            mask = result["mask"].detach()
            totals[name]["violating_samples"] += int(mask.sum())
            totals[name]["evaluated_samples"] += int(result["in_mask"].detach().sum())
            totals[name]["violating_points"] += int(mask.reshape(mask.shape[0], -1).any(dim=1).sum())
            loss_value = float(result["loss"].detach())
            totals[name]["loss_sum"] += 0.0 if loss_value != loss_value else loss_value
        batches += 1
    report = {}
    for name, values in totals.items():
        report[name] = {
            "violating_samples": values["violating_samples"],
            "evaluated_samples": values["evaluated_samples"],
            "violating_points": values["violating_points"],
            "domain_points": int(data.input_points.shape[0]),
            "mean_loss": values["loss_sum"] / max(batches, 1),
        }
    return report


def write_violation_report(config: CommonTrainingConfig, reports: dict[str, dict]) -> Path:
    ensure_output_dirs(config)
    path = output_root(config) / "violations.json"
    path.write_text(json.dumps(reports, indent=2))
    return path


def print_violation_report(label: str, report: dict[str, dict[str, float]]) -> None:
    print(f"[{label}]")
    for name, values in report.items():
        print(
            f"  {name:10s} violating points {values['violating_points']:6d}/{values['domain_points']:<6d} "
            f"samples {values['violating_samples']:8d}/{values['evaluated_samples']:<9d} "
            f"mean loss {values['mean_loss']:.3e}"
        )


def run_training(config: CommonTrainingConfig):
    """Run planar initialisation, the milling optimisation, and both reports."""
    data = prepare_data(config)
    print(f"domain: {data.domain_point_count} grid points, {data.input_points.shape[0]} used")
    milling_loss = build_milling_loss(config)
    scalar_field = initial_field(config, data)

    reports = {"initial": violation_report(scalar_field, milling_loss, data, config)}
    print_violation_report("initial", reports["initial"])
    write_violation_report(config, reports)

    loader = DataLoader(data.input_points, batch_size=_input_batch_size(config, data), shuffle=True)
    optimizer = torch.optim.Adam(list(scalar_field.parameters()), lr=config.layer_learning_rate)
    scheduler = lr_scheduler.StepLR(optimizer, step_size=config.scheduler_step_size, gamma=config.scheduler_gamma)

    loss_records = init_loss_records()
    progress = epoch_progress(config)
    start = time.time()
    last_epoch = 0

    for epoch in progress:
        last_epoch = epoch
        iter_count = 0
        last_loss = None
        batch_losses = None

        for batch_input_points in loader:
            iter_count += 1
            loss, layer_record, out, grads = compute_layer_loss(batch_input_points, scalar_field, data, config)
            if batch_losses is None:
                batch_losses = init_batch_losses(loss)
            loss, collision_record = add_milling_collision_losses(
                loss, batch_input_points, out, grads, scalar_field, milling_loss, data, config, epoch
            )

            loss.backward()
            last_loss = loss
            if torch.isnan(loss):
                break

            optimizer.step()
            optimizer.zero_grad()
            batch_losses["total"] += loss
            batch_losses["layer"] += layer_record
            batch_losses["collision"] += collision_record

            if config.dry_run_batches is not None and iter_count >= config.dry_run_batches:
                break

        if last_loss is not None and torch.isnan(last_loss):
            print("nan loss detected")
            break

        if epoch % config.save_every_epochs == 0:
            save_checkpoint_bundle(config, epoch, {"scalar_field": scalar_field})
            write_timing_log(config, epoch, start)

        scheduler.step()

        if iter_count > 0 and batch_losses is not None:
            append_loss_records(loss_records, batch_losses, iter_count)
            update_progress(progress, {"loss": loss_records["total"][-1]})

        if epoch % config.write_loss_every_epochs == 0:
            write_loss_logs(config, loss_records)

        if config.dry_run_batches is not None:
            break

    write_loss_logs(config, loss_records)
    save_checkpoint_bundle(config, last_epoch, {"scalar_field": scalar_field})

    reports[f"epoch_{last_epoch:05d}"] = violation_report(scalar_field, milling_loss, data, config)
    print_violation_report(f"epoch {last_epoch}", reports[f"epoch_{last_epoch:05d}"])
    path = write_violation_report(config, reports)
    print(f"violation reports -> {path}")
    return scalar_field, data, loss_records, reports


def _input_batch_size(config: CommonTrainingConfig, data: MillingPreparedData) -> int:
    """Same target-size rule as the other pipelines' input loaders."""
    count = int(data.input_points.shape[0])
    batches = int(count / config.input_batch_target_size) + 1
    return int(count / batches) + 1


def main():
    config_path = sys.argv[1] if len(sys.argv) > 1 else "examples/configs/milling_cup_config.json"
    config = load_config(config_path)
    config.device = str(resolve_device(config.device))
    set_global_seed(config.seed)
    print(f"device={config.device}  seed={config.seed}  far_in={loss_enabled(config, 'use_milling_far_in_loss')}")
    run_training(config)


if __name__ == "__main__":
    main()
