import copy
import math
import pickle
import unittest

from svggeom.bbox import Interval
from svggeom.ibbox import BoundingBox

from .helpers import GeomTestCase

INF = float("inf")


class TestBoundingBox(unittest.TestCase):

    def test_init_empty(self):
        self.assertFalse(BoundingBox())

    def test_init_from_intervals(self):
        bb = BoundingBox((0, 10), (5, 15))
        self.assertTrue(bb)
        self.assertEqual((bb.min_x, bb.max_x, bb.min_y, bb.max_y), (0, 10, 5, 15))

    def test_from_rect(self):
        bb = BoundingBox.from_rect(10, 20, 100, 50)
        # top is y.minimum
        self.assertEqual((bb.left, bb.top, bb.width, bb.height), (10, 20, 100, 50))

    def test_dump_rect_roundtrip(self):
        self.assertEqual(
            BoundingBox.from_rect(10, 20, 100, 50).dump_rect(), (10, 20, 100, 50)
        )

    def test_derived_properties(self):
        bb = BoundingBox((0, 10), (0, 20))
        self.assertEqual((bb.width, bb.height, bb.area), (10, 20, 200))
        self.assertEqual(bb.center, (5.0, 10.0))
        self.assertEqual(bb.size, (10.0, 20.0))
        self.assertAlmostEqual(bb.diagonal_length, math.sqrt(100 + 400))

    def test_add_is_union(self):
        union = BoundingBox((0, 10), (0, 10)) + BoundingBox((5, 15), (5, 15))
        self.assertEqual((union.min_x, union.max_x), (0, 15))
        self.assertEqual((union.min_y, union.max_y), (0, 15))

    def test_iadd_is_union(self):
        bb = BoundingBox((0, 10), (0, 10))
        bb += BoundingBox((5, 15), (5, 15))
        self.assertEqual((bb.max_x, bb.max_y), (15, 15))

    def test_and_is_intersection(self):
        bb1 = BoundingBox((0, 10), (0, 10))
        inter = bb1 & BoundingBox((5, 15), (5, 15))
        self.assertEqual((inter.min_x, inter.max_x), (5, 10))
        self.assertEqual((inter.min_y, inter.max_y), (5, 10))
        # Non-overlapping boxes intersect to an empty box.
        self.assertFalse(bb1 & BoundingBox((20, 30), (20, 30)))

    def test_mul_scales(self):
        scaled = BoundingBox((0, 10), (0, 10)) * 2.0
        self.assertEqual((scaled.width, scaled.height), (20, 20))

    def test_scalar_multiplication_works_on_both_sides(self):
        bb = BoundingBox((1, 2), (3, 4))
        self.assertEqual(2 * bb, bb * 2)
        self.assertEqual((2 * bb).dump_rect(), (2, 6, 2, 2))

    def test_resize_uniform_and_asymmetric(self):
        bb = BoundingBox((10, 20), (10, 20))
        r = bb.resize(5)
        self.assertEqual((r.min_x, r.max_x, r.min_y, r.max_y), (5, 25, 5, 25))
        r = bb.resize(2, 3)
        self.assertEqual((r.min_x, r.max_x, r.min_y, r.max_y), (8, 22, 7, 23))

    def test_resize_explicit_zero_delta_leaves_that_axis_unchanged(self):
        bb = BoundingBox.from_rect(0, 0, 10, 10)
        self.assertEqual(bb.resize(2, 0).dump_rect(), (-2, 0, 14, 10))
        self.assertEqual(bb.resize(0, 2).dump_rect(), (0, -2, 10, 14))

    def test_transform_translate(self):
        # matrix is the SVG hexad [a, b, c, d, e, f]
        t = BoundingBox((0, 10), (0, 10)).transform((1, 0, 0, 1, 5, 5))
        self.assertEqual((t.min_x, t.max_x, t.min_y, t.max_y), (5, 15, 5, 15))

    def test_transform_scale(self):
        t = BoundingBox((0, 10), (0, 10)).transform((2, 0, 0, 2, 0, 0))
        self.assertEqual((t.width, t.height), (20, 20))

    def test_transform_rotate(self):
        # A segment on the X axis rotated 90 degrees ends up on the Y axis.
        t = BoundingBox((0, 10), (0, 0)).transform((0, 1, -1, 0, 0, 0))
        self.assertAlmostEqual(t.min_x, 0)
        self.assertAlmostEqual(t.max_x, 0)
        self.assertAlmostEqual(t.min_y, 0)
        self.assertAlmostEqual(t.max_y, 10)


class TestBoundingBoxConstruction(unittest.TestCase):

    def test_copy_constructor_is_independent(self):
        original = BoundingBox((0, 10), (0, 10))
        copy = BoundingBox(original)
        copy += BoundingBox((20, 30), (20, 30))
        self.assertEqual(original.max_x, 10)
        self.assertEqual(copy.max_x, 30)

    def test_rejects_a_lone_non_box_argument(self):
        for bad in (5, "x", (0, "1")):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    BoundingBox(bad)  # type: ignore

    def test_center_per_axis(self):
        bb = BoundingBox((0, 10), (2, 8))
        self.assertEqual((bb.center_x, bb.center_y), (5, 5))

    def test_edges(self):
        bb = BoundingBox((1, 4), (2, 8))
        self.assertEqual((bb.left, bb.right, bb.top, bb.bottom), (1, 4, 2, 8))
        self.assertEqual((bb.minimum, bb.maximum), ((1, 2), (4, 8)))

    def test_iterates_x_then_y_intervals(self):
        x, y = BoundingBox((0, 10), (5, 15))
        self.assertEqual((x, y), ((0, 10), (5, 15)))

    def test_repr(self):
        text = repr(BoundingBox((0, 10), (5, 15)))
        self.assertTrue(text.startswith("BoundingBox("))
        self.assertIn("10", text)
        self.assertIn("15", text)

    def test_emptiness(self):
        self.assertFalse(BoundingBox())
        self.assertFalse(BoundingBox((0, 10), Interval()))
        self.assertTrue(BoundingBox((0, 0), (0, 0)))  # a point is not empty


class TestBoundingBoxOperators(unittest.TestCase):

    def test_neg_mirrors_through_the_origin(self):
        neg = -BoundingBox((1, 4), (2, 8))
        self.assertEqual((neg.min_x, neg.max_x, neg.min_y, neg.max_y), (-4, -1, -8, -2))

    def test_equality(self):
        bb = BoundingBox((0, 10), (0, 10))
        self.assertEqual(bb, BoundingBox((0, 10), (0, 10)))
        self.assertNotEqual(bb, BoundingBox((0, 10), (0, 11)))
        self.assertNotEqual(bb, ((0, 10), (0, 10)))  # only compares with boxes
        self.assertNotEqual(BoundingBox(), BoundingBox((0, 1), (0, 1)))

    def test_add_with_none_or_empty_is_a_copy(self):
        bb = BoundingBox((0, 10), (0, 10))
        for name, other in (("none", None), ("empty", BoundingBox())):
            with self.subTest(name):
                result = bb + other
                self.assertEqual(result, bb)
                self.assertIsNot(result, bb)

    def test_reflected_add_with_none(self):
        bb = BoundingBox((0, 10), (0, 10))
        self.assertEqual(None + bb, bb)

    def test_sum_accumulates_a_union(self):
        boxes = [
            BoundingBox((0, 1), (0, 1)),
            BoundingBox((5, 6), (-2, 0)),
            BoundingBox((2, 3), (4, 9)),
        ]
        total = sum(boxes, BoundingBox())
        self.assertEqual(
            (total.min_x, total.max_x, total.min_y, total.max_y), (0, 6, -2, 9)
        )

    def test_add_does_not_mutate_its_operands(self):
        a = BoundingBox((0, 10), (0, 10))
        b = BoundingBox((5, 15), (5, 15))
        a + b
        self.assertEqual((a.max_x, b.min_x), (10, 5))

    def test_iadd_rebinds_and_does_not_mutate(self):
        a = BoundingBox((0, 10), (0, 10))
        original = a
        a += BoundingBox((5, 15), (5, 15))
        self.assertIsNot(a, original)
        self.assertEqual(a.max_x, 15)
        self.assertEqual(original.max_x, 10)

    def test_and_does_not_mutate_its_operands(self):
        a = BoundingBox((0, 10), (0, 10))
        a & BoundingBox((5, 15), (5, 15))
        self.assertEqual((a.min_x, a.max_x), (0, 10))

    def test_intersection_empty_on_either_axis_empties_both(self):
        # x overlaps (5..10) but y does not.
        inter = BoundingBox((0, 10), (0, 10)) & BoundingBox((5, 15), (20, 30))
        self.assertFalse(inter)
        self.assertFalse(inter.x)
        self.assertFalse(inter.y)

    def test_intersection_with_none_is_empty(self):
        bb = BoundingBox((0, 10), (0, 10))
        self.assertFalse(bb & None)
        self.assertFalse(None & bb)

    def test_imul_rebinds_and_does_not_mutate(self):
        bb = original = BoundingBox((1, 2), (3, 4))
        bb *= 2
        self.assertEqual((bb.min_x, bb.max_x, bb.min_y, bb.max_y), (2, 4, 6, 8))
        self.assertIsNot(bb, original)
        self.assertEqual(original.dump_rect(), (1, 3, 1, 1))

    def test_negative_scale_keeps_min_below_max(self):
        scaled = BoundingBox((1, 2), (3, 4)) * -1
        self.assertEqual(
            (scaled.min_x, scaled.max_x, scaled.min_y, scaled.max_y), (-2, -1, -4, -3)
        )

    def test_mul_does_not_mutate_the_original(self):
        bb = BoundingBox((1, 2), (3, 4))
        bb * 10
        self.assertEqual(bb.max_x, 2)

    def test_resize_can_shrink(self):
        r = BoundingBox((0, 10), (0, 20)).resize(-2)
        self.assertEqual((r.min_x, r.max_x, r.min_y, r.max_y), (2, 8, 2, 18))


class TestBoundingBoxEquals(unittest.TestCase):

    def test_equals_special_cases(self):
        bb = BoundingBox((0, 10), (0, 10))
        self.assertFalse(bb.equals(BoundingBox()))  # an empty box never equals
        self.assertTrue(bb.equals(bb))

    def test_equals_uses_epsilon_on_both_axes(self):
        bb = BoundingBox((0, 10), (0, 10))
        self.assertTrue(bb.equals(BoundingBox((1e-13, 10), (0, 10 - 1e-13))))
        self.assertFalse(bb.equals(BoundingBox((0, 10), (0, 10.1))))
        self.assertFalse(bb.equals(BoundingBox((0.1, 10), (0, 10))))
        self.assertTrue(bb.equals(BoundingBox((0, 10.1), (0, 10)), epsilon=0.5))


class TestBoundingBoxTransformEdgeCases(unittest.TestCase):

    def test_transforming_an_empty_box_gives_an_empty_box(self):
        self.assertFalse(BoundingBox().transform((1, 0, 0, 1, 5, 5)))

    def test_negative_scale_still_yields_ordered_bounds(self):
        t = BoundingBox((1, 3), (2, 4)).transform((-1, 0, 0, -2, 0, 0))
        self.assertEqual((t.min_x, t.max_x, t.min_y, t.max_y), (-3, -1, -8, -4))

    def test_rotation_by_45_degrees_grows_the_box(self):
        c = math.cos(math.pi / 4)
        s = math.sin(math.pi / 4)
        t = BoundingBox((0, 10), (0, 10)).transform((c, s, -s, c, 0, 0))
        self.assertAlmostEqual(t.width, 10 * 2**0.5)
        self.assertAlmostEqual(t.height, 10 * 2**0.5)
        self.assertAlmostEqual(t.min_x, -10 * s)

    def test_transform_does_not_mutate_the_original(self):
        bb = BoundingBox((0, 10), (0, 10))
        bb.transform((2, 0, 0, 2, 5, 5))
        self.assertEqual((bb.min_x, bb.max_x), (0, 10))

    def test_transform_preserves_the_subclass(self):
        class MyBox(BoundingBox):
            pass

        self.assertIsInstance(
            MyBox((0, 1), (0, 1)).transform((1, 0, 0, 1, 0, 0)), MyBox
        )


class TestBoundingBoxImmutability(unittest.TestCase):

    def test_attributes_cannot_be_assigned(self):
        bb = BoundingBox((0, 10), (0, 10))
        for name in ("x", "y", "width", "anything_else"):
            with self.subTest(name=name):
                with self.assertRaises(AttributeError):
                    setattr(bb, name, Interval(1, 2))

    def test_attributes_cannot_be_deleted(self):
        with self.assertRaises(AttributeError):
            del BoundingBox((0, 1), (0, 1)).x

    def test_items_cannot_be_assigned(self):
        with self.assertRaises(TypeError):
            BoundingBox((0, 1), (0, 1))[0] = Interval(5)  # type: ignore[index]

    def test_no_instance_dict_to_smuggle_state_into(self):
        self.assertFalse(hasattr(BoundingBox(), "__dict__"))

    def test_is_a_pair_of_intervals(self):
        bb = BoundingBox((0, 10), (5, 15))
        self.assertEqual(len(bb), 2)
        self.assertIsInstance(bb.x, Interval)
        self.assertIsInstance(bb.y, Interval)
        self.assertIs(bb.x, bb[0])
        self.assertIs(bb.y, bb[1])

    def test_equal_boxes_hash_alike(self):
        a = BoundingBox((0, 10), (5, 15))
        b = BoundingBox.from_rect(0, 5, 10, 10)
        self.assertIsNot(a, b)
        self.assertEqual(a, b)
        self.assertEqual(hash(a), hash(b))
        self.assertEqual(len({a, b}), 1)

    def test_empty_boxes_are_hashable_and_equal(self):
        self.assertEqual(BoundingBox(), BoundingBox())
        self.assertEqual(hash(BoundingBox()), hash(BoundingBox()))

    def test_usable_as_a_dict_key(self):
        cache = {BoundingBox((0, 1), (0, 1)): "unit"}
        self.assertEqual(cache[BoundingBox((0, 1), (0, 1))], "unit")

    def test_never_equals_a_plain_tuple(self):
        plain = ((0, 10), (0, 10))
        bb = BoundingBox(*plain)
        for left, right in ((bb, plain), (plain, bb)):
            self.assertFalse(left == right)
            self.assertTrue(left != right)

    def test_tuple_operators_keep_their_box_meaning(self):
        bb = BoundingBox((1, 2), (3, 4))
        self.assertIsInstance(bb + bb, BoundingBox)  # not tuple concatenation
        self.assertIsInstance(bb * 2, BoundingBox)  # not tuple repetition
        self.assertIsInstance(2 * bb, BoundingBox)

    def test_boxes_are_not_ordered(self):
        a, b = BoundingBox((0, 1), (0, 1)), BoundingBox((2, 3), (2, 3))
        with self.assertRaises(TypeError):
            a < b  # type: ignore[operator]
        with self.assertRaises(TypeError):
            sorted([b, a])

    def test_copy_deepcopy_and_pickle_round_trip(self):
        half_empty = BoundingBox((0, 10), Interval())
        for bb in (BoundingBox((0, 10), (5, 15)), BoundingBox(), half_empty):
            for clone in (copy.copy(bb), copy.deepcopy(bb), pickle.loads(pickle.dumps(bb))):
                with self.subTest(bb=bb, clone=clone):
                    self.assertEqual(clone, bb)
                    self.assertIs(type(clone), BoundingBox)
                    self.assertEqual(bool(clone), bool(bb))

    def test_repr_round_trips(self):
        # (An empty box can't: its repr holds ``inf``, which eval can't read.)
        for bb in (BoundingBox((0, 10), (5, 15)), BoundingBox.from_rect(1.5, 2, 3, 4)):
            with self.subTest(bb=bb):
                self.assertEqual(eval(repr(bb)), bb)

    def test_every_operation_returns_a_new_box_and_leaves_the_original_alone(self):
        bb = BoundingBox((0, 10), (0, 10))
        before = bb.dump_rect()
        other = BoundingBox((5, 15), (5, 15))
        for result in (
            bb + other, bb & other, bb * 2, -bb, bb.resize(1), bb.transform((2, 0, 0, 2, 1, 1)),
        ):
            self.assertIsNot(result, bb)
        self.assertEqual(bb.dump_rect(), before)

    def test_operations_preserve_the_subclass(self):
        class MyBox(BoundingBox):
            pass

        box = MyBox((0, 10), (0, 10))
        for result in (
            box + box, box & box, box * 2, -box, box.resize(1), MyBox.from_rect(0, 0, 1, 1),
            MyBox().transform((1, 0, 0, 1, 0, 0)), copy.copy(box),
        ):
            with self.subTest(result=result):
                self.assertIsInstance(result, MyBox)

    def test_interops_with_the_mutable_bounding_box_only_by_explicit_conversion(self):
        from svggeom.bbox import BoundingBox as MutableBox

        mutable = MutableBox((0, 10), (5, 15))
        self.assertEqual(BoundingBox(tuple(mutable)), BoundingBox((0, 10), (5, 15)))
        self.assertNotEqual(BoundingBox((0, 10), (5, 15)), mutable)
