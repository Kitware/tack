# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Moving frames (plan #711): each renderer's proxy, an image of its field resampled
by ``probe``, rendered with the renderer's unit of opacity and value range."""

import numpy as np
import pytest
import test_march as case

import tack
import tack.dataset as td
import tack.rendering as tr

pytestmark = pytest.mark.quick


def _centres(renderer):
    dims, origin, side = renderer._proxy_lattice()
    axes = [origin[a] + (np.arange(dims[a]) + 0.5) * side for a in range(3)]
    z, y, x = np.meshgrid(axes[2], axes[1], axes[0], indexing="ij")
    return np.stack([x.reshape(-1), y.reshape(-1), z.reshape(-1)], axis=1)


@pytest.mark.parametrize("kind", ["amr", "mesh"])
def test_the_proxy_is_the_field_as_the_march_samples_it(kind):
    """The proxy holds the renderer's own sampler's values at its centres (tents for a
    hierarchy, the basis for a mesh), as a still frame reads the field; a mesh's are
    ``probe``'s, through the same basis."""
    renderer = case._renderers()[kind]
    renderer.proxy_cells = 4096
    proxy = renderer.prepare_proxy()
    assert proxy is renderer.proxy
    (_, box), = list(proxy._source[0])
    held = box.fields["proxy"].values.numpy()
    assert len(held) <= 4096
    values, valid = renderer._sampled(_centres(renderer))
    np.testing.assert_array_equal(held[valid], values[valid])
    if kind == "mesh":
        data, field = renderer._proxy_source()
        probed = td.probe(data, _centres(renderer), fields=[field])
        np.testing.assert_allclose(held[valid], probed.fields[field].values.numpy()[valid],
                                   atol=1e-5)
    # Same unit of opacity and range as the renderer's.
    assert proxy.cell == renderer.cell and proxy.range == renderer.range
    renderer.drop_proxy()
    assert renderer.prepare_proxy() is not proxy


@pytest.mark.parametrize("kind", ["amr", "mesh"])
def test_a_moving_frame_is_close_to_the_still_one(kind):
    renderer = case._renderers()[kind]
    still = renderer.render(case._VIEW, case._SIZE, case._table(), 0.0, 1.0)
    moving = renderer.render(case._VIEW, case._SIZE, case._table(), 0.0, 1.0, moving=True)
    assert renderer.timings["moving"] and not renderer.interrupted
    d = np.abs(moving - still)
    assert d.mean() < 2e-3 and d.max() < 0.05, (d.mean(), d.max())
    assert abs(moving[..., 3].mean() - still[..., 3].mean()) < 0.02 * still[..., 3].mean()
    frame = np.full((case._SIZE[1], case._SIZE[0], 4), 30, np.uint8)
    over = renderer.render_over(frame, case._VIEW, case._SIZE, case._table(), 0.0, 1.0,
                                moving=True)
    np.testing.assert_array_equal(over, tr.blend(frame, moving))


def test_a_vector_fields_proxy_is_its_magnitude():
    n = 6
    mesh = td.tetrahedralize(td.uniform_grid((n, n, n), spacing=(1.0 / (n - 1),) * 3))
    x = np.asarray(mesh.positions(), np.float32).reshape(-1, 3)
    mesh.fields["v"] = td.Field(td.H1(mesh, 1), tack.array(x - 0.5, tack.vec3(tack.f32)))
    renderer = tr.MeshRenderer(mesh, "v")
    renderer.proxy_cells = 512
    (_, box), = list(renderer.proxy._source[0])
    centres = _centres(renderer)
    held = box.fields["proxy"].values.numpy()
    np.testing.assert_allclose(held, np.linalg.norm(centres - 0.5, axis=1), atol=1e-5)
