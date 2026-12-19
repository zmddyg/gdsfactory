//! Validate a swept band before any overlay can erase a spike or a pinch.
use crate::contours::validate::{simple_grid, spine_crosses};

type Point = [f64; 2];

/// Progress along an offset chord has the same sign as progress on the
/// centre line. Check this before simplification can remove the folded chord.
pub(super) fn folds(spine: &[Point], edge: &[Point]) -> bool {
    spine.windows(2).zip(edge.windows(2)).any(|(p, q)| {
        let dx = p[1][0] - p[0][0];
        let dy = p[1][1] - p[0][1];
        let progress = dx * (q[1][0] - q[0][0]) + dy * (q[1][1] - q[0][1]);
        progress < -1e-9 * (dx * dx + dy * dy)
    })
}

pub(super) fn offset(
    spine: &[Point],
    edge: &[Point],
    offsets: &[f64],
    (start, end): (Option<f64>, Option<f64>),
    authored: &[Point],
) -> bool {
    // Check the declared port tangents too. On a coarse arc the first
    // and last chords can hide a fold at the actual faces.
    let last = spine.len() - 1;
    let face = |i: usize, j: usize, angle: f64| {
        let (s, c) = angle.to_radians().sin_cos();
        let cap = super::shift(spine[i], (c, s), offsets[i]);
        folds(&[spine[i], spine[j]], &[cap, edge[j]])
    };
    if start.is_some_and(|a| face(0, 1, a)) || end.is_some_and(|a| face(last, last - 1, a)) {
        return false;
    }
    // The grid can introduce small reversals in a densely sampled loop.
    // Even for an intentional crossing, the unrounded edge must progress.
    !folds(spine, edge)
        || (spine_crosses(authored)
            && !folds(authored, &super::offset_polyline_varying(authored, offsets)))
}

/// A tip is allowed only at the beginning or end. A crossing elsewhere
/// on the path must not excuse two edges meeting at the same sample.
pub(super) fn pinches(far: &[Point], near: &[Point]) -> bool {
    far.iter()
        .zip(near)
        .take(far.len() - 1)
        .skip(1)
        .any(|(&a, &b)| super::rounded(a) == super::rounded(b))
}

pub(super) fn boundary(
    spine: &[Point],
    points: impl Iterator<Item = [i32; 2]>,
    index: usize,
    (layer, datatype): (i16, i16),
) -> Result<(), String> {
    // Neighbouring samples may legitimately coincide at a taper tip.
    // Keep nonconsecutive repeats: a -> b -> a is a zero-width spike.
    let mut ring: Vec<_> = points.collect();
    ring.dedup();
    // A deliberately closed spine joins the two loops of an annulus
    // with a repeated seam. Use the unsnapped ends so an open path
    // whose gap vanished on the grid does not get this exemption.
    let closed = spine.len() > 3
        && spine[0]
            .iter()
            .zip(spine[spine.len() - 1])
            .all(|(a, b)| (a - b).abs() < 1e-6);
    if ring.len() < 4 || (!simple_grid(&ring) && !closed && !spine_crosses(spine)) {
        return Err(format!(
            "extrusion band {index} on layer {layer}/{datatype} has a collapsed or self-intersecting boundary on the database grid"
        ));
    }
    Ok(())
}

/// Validate both already-offset edges of an authored transition in DBU.
///
/// # Errors
/// Reports the band and layer of a fold, pinch or invalid snapped contour.
pub fn transition(
    spine: &[Point],
    far: &[Point],
    near: &[Point],
    index: usize,
    layer: (i16, i16),
) -> Result<(), String> {
    if spine.len() < 2 || far.len() != spine.len() || near.len() != spine.len() {
        return Err(format!("invalid samples for extrusion band {index}"));
    }
    if pinches(far, near) || folds(spine, far) || folds(spine, near) {
        return Err(fold_error(index, layer));
    }
    let points = far.iter().chain(near.iter().rev()).chain(&far[..1]);
    boundary(spine, points.copied().map(super::rounded), index, layer)
}

pub(super) fn fold_error(index: usize, (layer, datatype): (i16, i16)) -> String {
    format!(
        "extrusion band {index} on layer {layer}/{datatype} pinches or folds back along the path"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_taper_tip_is_not_an_interior_pinch() {
        let spine = [[0., 0.], [10., 0.], [20., 0.]];
        let upper = [[0., 0.], [10., 1.], [20., 2.]];
        let lower = [[0., 0.], [10., -1.], [20., -2.]];
        transition(&spine, &upper, &lower, 0, (1, 0)).unwrap();

        // Distinct samples in floating point can coincide on the grid.
        let upper = [[0., 1.], [10., 0.4], [20., 2.]];
        let lower = [[0., -1.], [10., -0.4], [20., -2.]];
        let error = transition(&spine, &upper, &lower, 2, (42, 1)).unwrap_err();
        assert!(error.contains("band 2 on layer 42/1"));
        assert!(transition(&spine, &upper[..2], &lower, 0, (1, 0)).is_err());
    }

    #[test]
    fn a_snapped_return_cannot_masquerade_as_a_closed_loop() {
        let spine = [[0., 0.], [20., 20.], [0., 40.], [-20., 20.], [0., 0.1]];
        let ring = [[0, 0], [10, 10], [0, 0], [-10, 10], [0, 0]];
        assert!(boundary(&spine, ring.into_iter(), 0, (1, 0)).is_err());
    }

    #[test]
    fn only_transverse_crossings_are_intentional() {
        assert!(spine_crosses(&[[0., 0.], [5., 5.], [0., 5.], [5., 0.]]));
        assert!(spine_crosses(&[
            [0., 0.],
            [1., 1.],
            [2., 2.],
            [0., 2.],
            [1., 1.],
            [2., 0.]
        ]));
        assert!(!spine_crosses(&[[0., 0.], [5., 0.], [5., 5.], [2., 0.]]));
        assert!(!spine_crosses(&[[0., 0.], [5., 0.], [1., 0.], [3., 0.]]));
    }
}
