"""A path's own offsets may pinch even when its centre line is simple."""

import gdsfactory as gf
import pytest

WG = (1, 0)


@pytest.mark.parametrize("transition", [False, True])
@pytest.mark.parametrize(
    ("angle", "width", "npoints"),
    [
        (180, 20.0, None),
        (179, 22.0, None),
        (180, 20.0, 3),
        (-179, 22.0, 3),
        (180, 19.9, 3),
        (180, 19.9999, 3),
        (180, 19.9995, 50),
    ],
)
def test_rejects_collapsed_and_reversed_edges(
    angle: int, width: float, npoints: int | None, transition: bool
) -> None:
    p = gf.path.arc(radius=10, angle=angle, npoints=npoints)
    xs = gf.rect(WG, width)
    with pytest.raises(ValueError, match=r"band 0.*1/0"):
        if transition:
            p.extrude_transition(gf.path.transition(xs, xs))
        else:
            p.extrude(xs)


@pytest.mark.parametrize("transition", [False, True])
def test_checks_offset_layers_independently(transition: bool) -> None:
    p = gf.path.arc(radius=10, angle=180)
    xs = gf.CrossSection(
        "heater", [(WG, -0.25, 0.25), ((42, 3), -10, -9)], domain="optical"
    )
    with pytest.raises(ValueError, match=r"band 1.*42/3"):
        if transition:
            p.extrude_transition(gf.path.transition(xs, xs))
        else:
            p.extrude(xs)


def test_samples_and_simplification_cannot_hide_a_fold() -> None:
    p = gf.path.arc(radius=10, angle=180)
    xs = gf.rect(WG, 0.5)
    with pytest.raises(ValueError, match="band 0"):
        p.extrude(xs, width_function=lambda t: 22.0, simplify=5)
    with pytest.raises(ValueError, match="band 0"):
        p.extrude(xs, offset_function=lambda t: -9.8)
    with pytest.raises(ValueError, match="band 0"):
        p.extrude(gf.rect(WG, 22.0), insets={0: (0.5, 0.5)})


def test_taper_can_end_in_a_tip_but_cannot_split_in_the_middle() -> None:
    p = gf.path.straight(length=10, npoints=101)
    xs = gf.rect(WG, 0.5)
    tip = p.extrude(xs, width_function=lambda t: t, ports={})
    assert tip.area(WG) == pytest.approx(5)
    with pytest.raises(ValueError, match="band 0"):
        p.extrude(xs, width_function=lambda t: abs(t - 0.5), ports={})


def test_simple_spine_cannot_double_back_over_its_band() -> None:
    p = gf.Path([(0, 0), (20, 0), (20, 1), (0, 1)])
    with pytest.raises(ValueError, match="band 0"):
        p.extrude(gf.rect(WG, 2))


def test_preserves_explicit_centre_line_crossings() -> None:
    p = gf.Path([(0, 0), (20, 20), (0, 20), (20, 0)])
    c = p.extrude(gf.rect(WG, 0.5))
    assert len(c.ports) == 2
    assert c.area(WG) > 0


def test_bad_auxiliary_band_leaves_an_existing_component_untouched() -> None:
    c = gf.Component()
    c.add_rectangle(WG, 0, 0, 2.0, 2.0)
    before = c.polygon_contours(WG)
    xs = gf.CrossSection(
        "invalid_aux", [(WG, -0.25, 0.25), ((8, 1), -11, -9)], domain="optical"
    )
    path = gf.path.arc(radius=10, angle=179)
    with pytest.raises(ValueError, match=r"band 1.*8/1"):
        gf.extrude(c, xs, path.points)
    assert c.polygon_contours(WG) == before
    assert not c.polygon_contours((8, 1))
    assert not c.ports


def test_transition_skips_undrawn_invalid_bands() -> None:
    p = gf.path.arc(radius=10, angle=180)
    xs = gf.CrossSection(
        "hidden_aux", [(WG, -0.25, 0.25), ((17, 0), -11, -9)], domain="optical"
    )
    c = p.extrude_transition(gf.path.transition(xs, xs), hidden=[1])
    assert c.area(WG) > 0
    assert c.area((17, 0)) == 0


@pytest.mark.parametrize("angle", [360, -360])
def test_deliberately_closed_transition_keeps_its_seam(angle: int) -> None:
    xs = gf.rect(WG, 0.5)
    p = gf.path.arc(radius=10, angle=angle)
    c = p.extrude_transition(gf.path.transition(xs, xs))
    assert c.area(WG) == pytest.approx(31.415, abs=0.01)


def test_crossing_can_coincide_with_a_sample_but_not_mask_a_pinch() -> None:
    p = gf.Path([(0, 0), (10, 10), (20, 20), (0, 20), (10, 10), (20, 0)])
    xs = gf.rect(WG, 0.5)
    assert p.extrude(xs).area(WG) > 0
    with pytest.raises(ValueError, match="band 0"):
        p.extrude(xs, width_function=lambda t: 0.0 if 0.3 < t < 0.7 else 0.5)


def test_control_keeps_the_original_grid_boundary() -> None:
    c = gf.path.arc(radius=10, angle=180, npoints=3).extrude(gf.rect(WG, 2))
    (contour,) = c.polygon_contours(WG)
    assert contour.exterior == (
        (0.707, -0.707),
        (11.414, 10.0),
        (0.707, 20.707),
        (-0.707, 19.293),
        (8.586, 10.0),
        (-0.707, 0.707),
        (0.707, -0.707),
    )
