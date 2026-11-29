import math
import unittest
from math import cos, pi, sin

from svggeom.bezier import Bezier
from svggeom.matrix import Matrix


def cubic_arch() -> Bezier:
    """(0,0) -> (10,0) via control points (0,10) and (10,10)."""
    b = Bezier()
    b.move_to((0, 0))
    b.curve_to((0, 10), (10, 10), (10, 0))
    return b


class TestBezierConstruction(unittest.TestCase):

    def test_move_to_creates_first_point(self):
        b = Bezier()
        b.move_to((10, 20))
        self.assertEqual(len(b), 1)
        self.assertEqual(b[0], ((10, 20), (0, 0), (0, 0)))

    def test_second_move_to_replaces_the_point(self):
        b = Bezier()
        b.move_to((0, 0))
        b.move_to((10, 20))
        self.assertEqual(len(b), 1)
        self.assertEqual(b[0][0], (10, 20))

    def test_move_to_after_drawing_raises(self):
        b = Bezier()
        b.move_to((0, 0))
        b.line_to((10, 0))
        with self.assertRaises(RuntimeError):
            b.move_to((0, 0))

    def test_line_to_appends_zero_tangent_point(self):
        b = Bezier()
        b.move_to((0, 0))
        b.line_to((10, 10))
        self.assertEqual(len(b), 2)
        self.assertEqual(tuple(b[1][0]), (10, 10))
        self.assertEqual(tuple(b[1][1]), (0, 0))
        self.assertEqual(tuple(b[1][2]), (0, 0))

    def test_curve_to_stores_tangents_as_vertex_minus_control_point(self):
        b = cubic_arch()
        self.assertEqual(tuple(b[0][0]), (0, 0))
        self.assertEqual(tuple(b[0][2]), (0, -10))  # out = (0,0) - (0,10)
        self.assertEqual(tuple(b[1][0]), (10, 0))
        self.assertEqual(tuple(b[1][1]), (0, -10))  # in  = (10,0) - (10,10)

    def test_quad_to_converts_to_the_equivalent_cubic(self):
        # Quad (0,0) -(1,1)- (2,0) has cubic control points (2/3,2/3) and (4/3,2/3).
        b = Bezier()
        b.move_to((0, 0))
        b.quad_to((1, 1), (2, 0))
        self.assertAlmostEqual(b[0][2][0], -2 / 3, places=9)
        self.assertAlmostEqual(b[0][2][1], -2 / 3, places=9)
        self.assertAlmostEqual(b[1][1][0], 2 / 3, places=9)
        self.assertAlmostEqual(b[1][1][1], -2 / 3, places=9)

    def test_close_appends_a_copy_of_the_first_point(self):
        b = Bezier()
        b.move_to((0, 0))
        b.line_to((10, 0))
        b.line_to((10, 10))
        self.assertFalse(b.is_closed())
        b.close()
        self.assertTrue(b.is_closed())
        self.assertEqual(len(b), 4)
        self.assertEqual(tuple(b[-1][0]), (0, 0))
        self.assertEqual(tuple(b[0][0]), (0, 0))

    def test_drawing_without_a_current_point_raises_value_error(self):
        calls = {
            "curve_to": lambda b: b.curve_to((1, 1), (2, 2), (3, 3)),
            "quad_to": lambda b: b.quad_to((1, 1), (2, 2)),
            "arc_to": lambda b: b.arc_to(1, 1, 0, False, True, (2, 2)),
        }
        for name, call in calls.items():
            with self.subTest(name):
                with self.assertRaisesRegex(ValueError, "preceding move_to"):
                    call(Bezier())

    def test_close_on_empty_bezier_raises_value_error(self):
        with self.assertRaises(ValueError):
            Bezier().close()

    def test_reverse_dir_swaps_in_and_out_tangents(self):
        b = cubic_arch()
        original = [tuple(pt) for pt in b]
        b.reverse_dir()
        self.assertEqual(tuple(b[0][0]), tuple(original[-1][0]))
        self.assertEqual(tuple(b[-1][0]), tuple(original[0][0]))
        for (v_o, i_o, o_o), (v_r, i_r, o_r) in zip(reversed(original), b):
            self.assertEqual(tuple(v_r), tuple(v_o))
            self.assertEqual(tuple(i_r), tuple(o_o))  # in_new == out_old
            self.assertEqual(tuple(o_r), tuple(i_o))  # out_new == in_old


class TestBezierBoundingBox(unittest.TestCase):

    def test_single_vertex_is_a_point_box(self):
        b = Bezier()
        b.move_to((4, 7))
        self.assertEqual(b.bounding_box(), ((4, 4), (7, 7)))

    def test_straight_lines(self):
        for end, expected in (((10, 0), ((0, 10), (0, 0))), ((10, 20), ((0, 10), (0, 20)))):
            with self.subTest(end=end):
                b = Bezier()
                b.move_to((0, 0))
                b.line_to(end)
                self.assertEqual(b.bounding_box(), expected)

    def test_curve_bulging_up(self):
        bb = cubic_arch().bounding_box()
        # True curve: x in [0, 10], y in [0, 7.5]
        self.assertAlmostEqual(bb[0][0], 0.0, places=6)
        self.assertAlmostEqual(bb[0][1], 10.0, places=6)
        self.assertAlmostEqual(bb[1][0], 0.0, places=6)
        self.assertAlmostEqual(bb[1][1], 7.5, places=6)

    def test_curve_bulging_left(self):
        b = Bezier()
        b.move_to((0, 0))
        b.curve_to((-10, 0), (-10, 10), (0, 10))
        bb = b.bounding_box()
        # True curve: x in [-7.5, 0], y in [0, 10]
        self.assertAlmostEqual(bb[0][0], -7.5, places=3)
        self.assertAlmostEqual(bb[0][1], 0.0, places=6)


class TestBezierTransform(unittest.TestCase):

    def assertPointsAlmostEqual(self, actual, expected):
        self.assertEqual(len(actual), len(expected))
        for p_a, p_e in zip(actual, expected):
            for a, e in zip(p_a, p_e):
                self.assertAlmostEqual(a, e, places=9)

    def test_identity_is_a_noop(self):
        b = cubic_arch()
        original = [tuple(pt) for pt in b]
        b.transform(Matrix())
        for old, new in zip(original, b):
            self.assertPointsAlmostEqual(old, new)

    def test_translate_moves_vertices_but_not_tangents_of_a_line(self):
        b = Bezier()
        b.move_to((0, 0))
        b.line_to((10, 20))
        b.transform(Matrix().add_translate(5, 3))
        self.assertEqual(tuple(b[0][0]), (5, 3))
        self.assertEqual(tuple(b[1][0]), (15, 23))
        for point in b:
            self.assertEqual(tuple(point[1]), (0, 0))
            self.assertEqual(tuple(point[2]), (0, 0))

    def test_translate_preserves_curve_tangents(self):
        b = cubic_arch()
        original = [tuple(pt) for pt in b]
        b.transform(Matrix().add_translate(100, 200))
        for (v_o, i_o, o_o), (v_n, i_n, o_n) in zip(original, b):
            self.assertAlmostEqual(v_n[0], v_o[0] + 100)
            self.assertAlmostEqual(v_n[1], v_o[1] + 200)
            self.assertPointsAlmostEqual((i_n, o_n), (i_o, o_o))

    def test_rotation_rotates_tangents(self):
        b = cubic_arch()
        original = [tuple(pt) for pt in b]
        theta = pi / 2
        b.transform(Matrix().add_rotate(theta * 180 / pi))
        ct, st = cos(theta), sin(theta)

        def rot(v):
            return (v[0] * ct - v[1] * st, v[0] * st + v[1] * ct)

        for (_, i_o, o_o), (_, i_n, o_n) in zip(original, b):
            self.assertPointsAlmostEqual((i_n, o_n), (rot(i_o), rot(o_o)))


def vertices(b: Bezier):
    return [tuple(pt[0]) for pt in b]


def distances_from(b: Bezier, center):
    return {round(math.hypot(v[0] - center[0], v[1] - center[1]), 9) for v in vertices(b)}


def arc(start, *args) -> Bezier:
    b = Bezier()
    b.move_to(start)
    b.arc_to(*args)
    return b


class TestBezierPointEditing(unittest.TestCase):

    def test_move_to_defaults_to_the_origin_and_returns_self(self):
        b = Bezier()
        self.assertIs(b.move_to(), b)
        self.assertEqual(b[0], ((0, 0), (0, 0), (0, 0)))

    def test_add_point_appends_with_zero_tangents_by_default(self):
        b = Bezier()
        self.assertIs(b.add_point(), b)
        b.add_point((1, 2), (3, 4), (5, 6))
        self.assertEqual(list(b), [((0, 0), (0, 0), (0, 0)), ((1, 2), (3, 4), (5, 6))])

    def test_insert_point_at_an_index(self):
        b = Bezier()
        b.move_to((0, 0))
        b.line_to((10, 0))
        self.assertIs(b.insert_point(1, v=(5, 5)), b)
        self.assertEqual(vertices(b), [(0, 0), (5, 5), (10, 0)])
        b.insert_point(0, v=(-1, -1))
        self.assertEqual(vertices(b)[0], (-1, -1))

    def test_insert_point_with_no_index_appends(self):
        b = Bezier()
        b.move_to((0, 0))
        b.insert_point(None, v=(7, 7))
        self.assertEqual(vertices(b), [(0, 0), (7, 7)])

    def test_add_smooth_point_appends_one_point_and_returns_self(self):
        b = Bezier()
        self.assertIs(b.add_smooth_point((3, 4)), b)
        self.assertEqual(len(b), 1)
        self.assertEqual(tuple(b[0][0]), (3, 4))

    def test_builders_can_be_chained(self):
        b = (
            Bezier()
            .move_to((0, 0))
            .line_to((10, 0))
            .curve_to((10, 5), (15, 10), (20, 10))
            .quad_to((25, 10), (30, 0))
            .arc_to(5, 5, 0, False, True, (40, 0))
        )
        self.assertIsInstance(b, Bezier)
        self.assertAlmostEqual(b[-1][0][0], 40)
        self.assertAlmostEqual(b[-1][0][1], 0)
        self.assertIs(b.transform(Matrix()), b)
        self.assertIs(b.reverse_dir(), b)


class TestBezierIsClosed(unittest.TestCase):

    def test_fewer_than_two_points_is_never_closed(self):
        self.assertFalse(Bezier().is_closed())
        self.assertFalse(Bezier().move_to((0, 0)).is_closed())

    def test_closed_when_first_and_last_vertices_coincide(self):
        b = Bezier().move_to((1, 2)).line_to((5, 5)).line_to((1, 2))
        self.assertTrue(b.is_closed())

    def test_either_coordinate_can_keep_it_open(self):
        for end in ((1, 3), (2, 2)):
            with self.subTest(end=end):
                self.assertFalse(Bezier().move_to((1, 2)).line_to(end).is_closed())

    def test_epsilon_is_the_absolute_tolerance(self):
        b = Bezier().move_to((0, 0)).line_to((5, 5)).line_to((1e-6, 0))
        self.assertFalse(b.is_closed())
        self.assertTrue(b.is_closed(epsilon=1e-3))


class TestBezierArcs(unittest.TestCase):

    def assertBoxAlmostEqual(self, box, expected, places=6):
        for (lo, hi), (e_lo, e_hi) in zip(box, expected):
            self.assertAlmostEqual(lo, e_lo, places=places)
            self.assertAlmostEqual(hi, e_hi, places=places)

    def test_quarter_circle_is_split_into_30_degree_segments(self):
        b = arc((10, 0), 10, 10, 0, False, True, (0, 10))
        self.assertEqual(len(b), 4)  # start + 3 segments
        self.assertEqual(vertices(b)[0], (10, 0))
        self.assertAlmostEqual(b[-1][0][0], 0)
        self.assertAlmostEqual(b[-1][0][1], 10)
        # Every vertex lies on the circle around the origin.
        self.assertEqual(distances_from(b, (0, 0)), {10.0})
        self.assertBoxAlmostEqual(b.bounding_box(), ((0, 10), (0, 10)))

    def test_sweep_flag_picks_the_circle_centre(self):
        positive = arc((10, 0), 10, 10, 0, False, True, (0, 10))
        negative = arc((10, 0), 10, 10, 0, False, False, (0, 10))
        self.assertEqual(distances_from(positive, (0, 0)), {10.0})
        self.assertEqual(distances_from(negative, (10, 10)), {10.0})

    def test_large_arc_flag_takes_the_long_way_round(self):
        small = arc((10, 0), 10, 10, 0, False, True, (0, 10))
        large = arc((10, 0), 10, 10, 0, True, True, (0, 10))
        self.assertEqual(len(large), 10)  # 270 degrees -> 9 segments
        self.assertGreater(len(large), len(small))
        self.assertEqual(distances_from(large, (10, 10)), {10.0})
        self.assertAlmostEqual(large[-1][0][0], 0)
        self.assertAlmostEqual(large[-1][0][1], 10)

    def test_too_small_radii_are_scaled_up_to_fit(self):
        # No circle of radius 1 spans 10 units: the arc becomes a semicircle.
        b = arc((0, 0), 1, 1, 0, False, True, (10, 0))
        self.assertEqual(len(b), 7)  # 180 degrees -> 6 segments
        self.assertEqual(distances_from(b, (5, 0)), {5.0})
        self.assertAlmostEqual(b[-1][0][0], 10)
        self.assertAlmostEqual(b[-1][0][1], 0)

    def test_negative_radii_behave_like_positive_ones(self):
        positive = arc((10, 0), 10, 10, 0, False, True, (0, 10))
        negative = arc((10, 0), -10, -10, 0, False, True, (0, 10))
        for p, n in zip(vertices(positive), vertices(negative)):
            self.assertAlmostEqual(p[0], n[0])
            self.assertAlmostEqual(p[1], n[1])

    def test_rotation_is_in_degrees(self):
        # Rotating a 10x5 ellipse by 90 degrees is a 5x10 ellipse.
        rotated = arc((0, 0), 10, 5, 90, False, True, (0, 10))
        swapped = arc((0, 0), 5, 10, 0, False, True, (0, 10))
        full_turn_more = arc((0, 0), 10, 5, 450, False, True, (0, 10))
        self.assertBoxAlmostEqual(rotated.bounding_box(), swapped.bounding_box())
        self.assertBoxAlmostEqual(rotated.bounding_box(), full_turn_more.bounding_box())
        # A rotation of 90 radians-as-degrees (~1.57) is a different ellipse.
        tiny = arc((0, 0), 10, 5, math.pi / 2, False, True, (0, 10))
        flat = lambda box: [v for axis in box for v in axis]
        self.assertGreater(
            max(abs(a - b) for a, b in zip(flat(tiny.bounding_box()), flat(rotated.bounding_box()))),
            0.1,
        )

    def test_arc_continues_from_the_current_point(self):
        b = Bezier().move_to((0, 0)).line_to((10, 0))
        b.arc_to(10, 10, 0, False, True, (20, 10))
        self.assertEqual(vertices(b)[:2], [(0, 0), (10, 0)])
        self.assertAlmostEqual(b[-1][0][0], 20)
        self.assertAlmostEqual(b[-1][0][1], 10)
        # The vertex where the arc starts gets an outgoing tangent.
        self.assertNotEqual(tuple(b[1][2]), (0, 0))

    def test_zero_radius_is_rejected(self):
        for rx, ry in ((0, 5), (5, 0), (0, 0)):
            with self.subTest(rx=rx, ry=ry):
                with self.assertRaises(ValueError):
                    arc((0, 0), rx, ry, 0, False, True, (1, 1))


class TestBezierBoundingBoxMultiSegment(unittest.TestCase):

    def test_empty_bezier_has_no_bounding_box(self):
        self.assertIsNone(Bezier().bounding_box())

    def test_polyline_box_spans_all_vertices(self):
        b = Bezier().move_to((0, 0)).line_to((10, -5)).line_to((4, 20)).line_to((-3, 7))
        self.assertEqual(b.bounding_box(), ((-3, 10), (-5, 20)))

    def test_curve_extremes_are_included_across_segments(self):
        b = Bezier().move_to((0, 0))
        b.curve_to((0, 10), (10, 10), (10, 0))  # peaks at y = 7.5
        b.curve_to((10, -10), (20, -10), (20, 0))  # dips to y = -7.5
        (x_lo, x_hi), (y_lo, y_hi) = b.bounding_box()
        self.assertAlmostEqual(x_lo, 0)
        self.assertAlmostEqual(x_hi, 20)
        self.assertAlmostEqual(y_lo, -7.5, places=6)
        self.assertAlmostEqual(y_hi, 7.5, places=6)

    def test_box_without_any_finite_extent_is_none(self):
        nan = float("nan")
        b = Bezier().move_to((nan, nan)).line_to((nan, nan))
        self.assertIsNone(b.bounding_box())


class TestBezierReverseAndTransformEdgeCases(unittest.TestCase):

    def test_reversing_an_empty_bezier_is_a_noop(self):
        b = Bezier()
        self.assertIs(b.reverse_dir(), b)
        self.assertEqual(len(b), 0)

    def test_reversing_twice_restores_the_original(self):
        b = cubic_arch()
        original = [tuple(map(tuple, pt)) for pt in b]
        b.reverse_dir().reverse_dir()
        self.assertEqual([tuple(map(tuple, pt)) for pt in b], original)

    def test_reversing_keeps_the_shape(self):
        b = cubic_arch()
        before = b.bounding_box()
        b.reverse_dir()
        after = b.bounding_box()
        for (lo, hi), (e_lo, e_hi) in zip(after, before):
            self.assertAlmostEqual(lo, e_lo)
            self.assertAlmostEqual(hi, e_hi)

    def test_reversing_keeps_a_closed_path_closed(self):
        b = Bezier().move_to((0, 0)).line_to((10, 0)).line_to((10, 10))
        b.close()
        self.assertTrue(b.reverse_dir().is_closed())

    def test_transforming_an_empty_bezier_is_a_noop(self):
        b = Bezier()
        self.assertIs(b.transform(Matrix().add_translate(5, 5)), b)
        self.assertEqual(len(b), 0)

    def test_transform_stores_float_tuples(self):
        b = Bezier().move_to((1, 2)).line_to((3, 4))
        b.transform(Matrix().add_translate(1, 1))
        self.assertEqual(vertices(b), [(2.0, 3.0), (4.0, 5.0)])

    def test_transform_keeps_a_closed_path_closed(self):
        b = Bezier().move_to((0, 0)).line_to((10, 0)).line_to((10, 10))
        b.close()
        self.assertTrue(b.transform(Matrix().add_rotate(30).add_scale(2)).is_closed())


class TestBezierQuadraticFromOffsetPoints(unittest.TestCase):

    def test_quad_to_matches_the_degree_elevated_cubic(self):
        # A quadratic P0, Q, P2 equals the cubic P0, P0 + 2/3 (Q - P0), P2 + 2/3 (Q - P2), P2.
        b = Bezier().move_to((3, 3))
        b.quad_to((6, 9), (9, 3))
        c1, c2 = (5, 7), (7, 7)
        self.assertEqual(tuple(b[0][2]), (3 - c1[0], 3 - c1[1]))  # out tangent of P0
        self.assertEqual(tuple(b[1][1]), (9 - c2[0], 3 - c2[1]))  # in tangent of P2
        self.assertEqual(tuple(b[1][0]), (9, 3))

    def test_quad_to_starts_from_the_last_vertex_of_a_longer_path(self):
        b = Bezier().move_to((0, 0)).line_to((3, 3))
        b.quad_to((6, 9), (9, 3))
        (x_lo, x_hi), (y_lo, y_hi) = b.bounding_box()
        self.assertAlmostEqual(y_hi, 6.0)  # quadratic peak: 0.25*3 + 0.5*9 + 0.25*3
        self.assertAlmostEqual(x_hi, 9.0)
        self.assertAlmostEqual(x_lo, 0.0)
        self.assertAlmostEqual(y_lo, 0.0)
