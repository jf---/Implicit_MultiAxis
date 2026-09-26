"""Numerical equivalence of ``CollisionLossMilling`` with upstream ``main``.

The milling collision loss was restored from upstream (commit 7a93d10,
class ``collison_loss_milling``) after the hardening pass removed it as
unused. This test is what lets the milling baseline be called *their* loss
rather than a reimplementation: every term is evaluated on the same field,
points and part SDF through both classes, and the losses, sample points,
masks and parameter gradients must agree.

The upstream class is loaded from a frozen verbatim copy under
``tests/fixtures``, pinned by its git blob id so the reference cannot drift.
The only expected numerical difference is the normalisation floor in the
shared samplers (1e-8 upstream, ``DENOM_FLOOR`` = 1e-10 here), hence the
tolerances instead of bit equality.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from collisionLoss import UPSTREAM_MILLING_ENVELOPE, CollisionLossMilling
from siren_pytorch import SirenNet

FIXTURE = ROOT / "tests" / "fixtures" / "upstream_7a93d10_collisionLoss.py"
UPSTREAM_BLOB_ID = "5879025c0e2e82e802f1aa217e2a05565e05b6d7"
"""``git rev-parse 7a93d10:collisionLoss.py``"""

# (method name, part-sphere radius). Each term gets a part large enough to
# actually trigger it: the spindle unit sits 1.9-2.3 normalised units up the
# tool axis on a radius-1 ring, so it only reaches a correspondingly large part.
TERMS = [
    ("collision_scalar_loss_far_in", 0.9),
    ("collision_scalar_loss_in_layer1", 0.9),
    ("collision_scalar_loss_in_model1", 0.9),
    ("collision_scalar_loss_in_model2", 0.9),
    ("collision_scalar_loss_in_model3", 2.0),
]
LIM_VALS = [3.0, 3.0, 3.0]
"""Domain box wide enough that the holder and spindle samples are not all
masked out; equivalence holds for any box."""


def git_blob_id(data: bytes) -> str:
    """The id git assigns a blob with this content."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


class SphereSDF:
    """Analytic part SDF exposing both the upstream and the hardened API."""

    def __init__(self, center: tuple[float, float, float], radius: float) -> None:
        self.center = torch.tensor(center)
        self.radius = radius

    def predict_outs(self, points: torch.Tensor, batch_size: int = 100) -> dict:
        return {"scalars": (torch.norm(points - self.center, dim=-1) - self.radius).unsqueeze(-1)}

    predictOuts = predict_outs


@pytest.fixture(scope="module")
def upstream_milling_cls():
    """Import the frozen upstream module with a stub ``sdfField``.

    Upstream imports ``sdfModel`` from its own ``sdfField``; the milling terms
    only ever call ``self.sdfModel.predictOuts``, which the test injects, so a
    stub is sufficient and the hardened ``sdfField`` is not involved.
    """
    stub = types.ModuleType("sdfField")
    stub.sdfModel = object
    saved = sys.modules.get("sdfField")
    sys.modules["sdfField"] = stub
    try:
        spec = importlib.util.spec_from_file_location("upstream_7a93d10_collisionLoss", FIXTURE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        if saved is None:
            del sys.modules["sdfField"]
        else:
            sys.modules["sdfField"] = saved
    return module.collison_loss_milling


@pytest.fixture(scope="module")
def setup():
    torch.manual_seed(7)
    field = SirenNet(3, 64, 1, 4, w0=7.0, w0_initial=7.0)
    points = (torch.rand(96, 3) * 1.6 - 0.8).requires_grad_(True)
    return field, points


def build_pair(upstream_cls, sdf):
    # Upstream's constructor builds an (unused) cone seed with a hard-coded
    # CUDA default, so it cannot run on CPU or MPS; bypass it and set the
    # attributes the milling terms read.
    upstream = upstream_cls.__new__(upstream_cls)
    upstream.device = "cpu"
    upstream.sdfModel = sdf
    ported = CollisionLossMilling(device="cpu")
    ported.sdf_model = sdf
    return upstream, ported


def test_fixture_is_verbatim_upstream():
    assert git_blob_id(FIXTURE.read_bytes()) == UPSTREAM_BLOB_ID


@pytest.mark.parametrize("name, part_radius", TERMS)
def test_term_matches_upstream(upstream_milling_cls, setup, name, part_radius):
    field, points = setup
    sdf = SphereSDF(center=(0.0, 0.0, -0.1), radius=part_radius)
    upstream, ported = build_pair(upstream_milling_cls, sdf)
    out = field(points)

    ref = getattr(upstream, name)(points, out["grads"], out["scalars"], field, limVals=LIM_VALS)
    got = getattr(ported, name)(points, out["grads"], out["scalars"], field, lim_vals=LIM_VALS)

    # Non-vacuous: the configuration must actually trigger this term.
    assert int(ref["mask"].sum()) > 0, f"{name} has no violations on the test configuration"
    assert ref["loss"].item() > 0.0

    torch.testing.assert_close(got["samples"], ref["samples"], rtol=0.0, atol=1e-6)
    assert torch.equal(got["in_mask"], ref["in_mask"])
    assert torch.equal(got["mask"], ref["mask"])
    torch.testing.assert_close(got["loss"], ref["loss"], rtol=1e-5, atol=1e-8)

    # Parameter gradients drive training, so they must agree too. float32
    # reassociation plus the 1e-8 vs 1e-10 floor leave ~1e-7 absolute noise on
    # entries whose true gradient is ~0 (e.g. the output bias, which cancels in
    # the f(y) - f(x) ordering terms), so the absolute tolerance is scaled to
    # the whole gradient vector rather than to each tensor.
    params = [p for p in field.parameters() if p.requires_grad]
    grad_ref = torch.autograd.grad(ref["loss"], params, retain_graph=True, allow_unused=True)
    grad_got = torch.autograd.grad(got["loss"], params, retain_graph=True, allow_unused=True)
    assert [g is None for g in grad_ref] == [g is None for g in grad_got]
    flat_ref = torch.cat([g.flatten() for g in grad_ref if g is not None])
    flat_got = torch.cat([g.flatten() for g in grad_got if g is not None])
    assert float(flat_ref.abs().max()) > 0.0
    torch.testing.assert_close(flat_got, flat_ref, rtol=1e-4, atol=1e-5 * float(flat_ref.abs().max()))


def test_envelope_literals_are_upstreams():
    """Guard the numbers themselves, independent of the sampling code."""
    env = UPSTREAM_MILLING_ENVELOPE
    assert env.cutter.radius == 0.085
    assert env.cutter.distances == (0.05, 0.1, 0.15, 0.20, 0.25, 0.3, 0.35, 0.5, 0.55, 0.6, 0.7, 0.8, 1.0)
    assert env.holder.radius == 0.29
    assert env.holder.distances == (0.9, 1.1, 1.2, 1.5, 1.6, 1.7, 1.8)
    assert env.spindle.radius == 1.00
    assert env.spindle.distances == (1.9, 2.0, 2.1, 2.2, 2.3)
    assert env.far_in.radius == 0.025
    assert env.far_in.distances == (0.1, 0.2, 0.4, 0.5)
    assert {unit.circle_samples for unit in (env.cutter, env.holder, env.spindle, env.far_in)} == {10}


def test_terms_needing_the_part_sdf_fail_loudly_without_it(setup):
    field, points = setup
    out = field(points)
    bare = CollisionLossMilling(device="cpu")
    with pytest.raises(RuntimeError, match="needs the part SDF"):
        bare.collision_scalar_loss_in_model2(points, out["grads"], out["scalars"], field)
