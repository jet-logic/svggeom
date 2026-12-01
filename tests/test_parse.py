import unittest

from svggeom.pathlc import PathLC
from svggeom.pathlc.command import MoveLC
from svggeom.pathlc.parse import parse_each


def described(d: str, prev=None) -> str:
    return PathLC(parse_each(d, prev)).describe()


class TestTokenizing(unittest.TestCase):

    def test_commas_and_any_whitespace_are_interchangeable_separators(self):
        for d in ("M0,0L10,0", "M 0 0 L 10 0", "M0\n0\tL10,,0", "  M0 , 0 ,L10 0  "):
            with self.subTest(d=d):
                self.assertEqual(described(d), "M0,0L10,0")

    def test_empty_input_is_just_the_origin(self):
        self.assertEqual(described(""), "M0,0")
        self.assertEqual(described("  ,\n "), "M0,0")

    def test_number_formats(self):
        cases = {
            "M1e2 1E-2": "M100,0.01",
            "M1.5e+1 2": "M15,2",
            "M.5 -.5": "M0.5,-0.5",
            "M+.5 +2": "M0.5,2",
            "M-3 4": "M-3,4",
        }
        for d, expected in cases.items():
            with self.subTest(d=d):
                self.assertEqual(described(d), expected)

    def test_numbers_may_run_together(self):
        self.assertEqual(described("M10-5"), "M10,-5")  # a sign starts a new number
        self.assertEqual(described("M1.5.5"), "M1.5,0.5")  # a second '.' starts one too
        self.assertEqual(described("M0 0L1-1"), "M0,0L1,-1")

    def test_command_letters_need_no_separator(self):
        self.assertEqual(described("M0 0L1 1H5V9"), "M0,0L1,1L5,1L5,9")

    def test_characters_that_are_not_tokens_are_skipped(self):
        for d in ("M0,0 junk L10,0 #", "M0,0 (L10,0)", "M0,0 é L10,0"):
            with self.subTest(d=d):
                self.assertEqual(described(d), "M0,0L10,0")
        self.assertEqual(described("M 1 2 é L3 4"), "M1,2L3,4")


class TestCommands(unittest.TestCase):

    def test_absolute_and_relative_commands(self):
        self.assertEqual(described("M10,10 L15,10 L15,15"), "M10,10L15,10L15,15")
        self.assertEqual(described("M10,10 l5,0 l0,5"), "M10,10L15,10L15,15")

    def test_a_path_without_a_moveto_starts_at_the_origin(self):
        self.assertEqual(described("L10,0"), "M0,0L10,0")
        self.assertEqual(described("l5 5"), "M0,0L5,5")
        self.assertEqual(described("Z"), "M0,0Z")

    def test_a_leading_relative_moveto_is_absolute(self):
        self.assertEqual(described("m1 1 2 2 3 3"), "M1,1L3,3L6,6")

    def test_later_movetos_follow_their_case(self):
        self.assertEqual(described("M1 1 m2 2 m3 3"), "M1,1M3,3M6,6")
        self.assertEqual(described("M0,0 L1,1 m5 5 l1 1"), "M0,0L1,1M6,6L7,7")

    def test_every_command_letter_is_accepted(self):
        for command, operands in {
            "L": "1 2", "l": "1 2", "H": "1", "h": "1", "V": "1", "v": "1",
            "Q": "1 1 2 2", "q": "1 1 2 2", "C": "1 1 2 2 3 3", "c": "1 1 2 2 3 3",
            "A": "5 5 0 0 1 10 0", "a": "5 5 0 0 1 10 0",
        }.items():
            with self.subTest(command=command):
                d = f"M0,0 {command}{operands}"
                self.assertEqual(described(d).count("M"), 1)
                self.assertGreater(len(described(d)), len("M0,0"))
        # S and T need a preceding curve to reflect; after a Q/C they work as well.
        self.assertEqual(described("M0,0 Q1 1 2 2 T3 3"), "M0,0Q1,1,2,2Q3,3,3,3")
        self.assertEqual(described("M0,0 S1 1 2 2"), "M0,0C0,0,1,1,2,2")
        self.assertEqual(described("M0,0 C1 1 2 2 3 3 s1 1 2 2").count("C"), 2)
        self.assertEqual(described("M0,0 Q1 1 2 2 t3 3").count("Q"), 2)

    def test_closepath_takes_no_operands(self):
        self.assertEqual(described("M0,0 L5,0 Z"), "M0,0L5,0Z")
        self.assertEqual(described("M0,0 L5,0 z"), "M0,0L5,0Z")
        self.assertEqual(described("M0,0 L5,0 Z L10,10"), "M0,0L5,0ZL10,10")

    def test_operands_repeat_implicitly(self):
        cases = {
            "M0 0 10 0 10 10": "M0,0L10,0L10,10",  # extra pairs after M are lineto
            "M0,0 L1 2 3 4": "M0,0L1,2L3,4",
            "M0,0 H1 2 3": "M0,0L1,0L2,0L3,0",
            "M0,0 h1 2 3": "M0,0L1,0L3,0L6,0",
            "M0,0 V4 5": "M0,0L0,4L0,5",
            "M0,0 C1 1 2 2 3 3 4 4 5 5 6 6": "M0,0C1,1,2,2,3,3C4,4,5,5,6,6",
            "M0,0 Q1 1 2 2 3 3 4 4": "M0,0Q1,1,2,2Q3,3,4,4",
            "M0,0 S1 1 2 2 3 3 4 4": "M0,0C0,0,1,1,2,2C3,3,3,3,4,4",
            "M0,0 A5 5 0 0 1 10 0 5 5 0 1 0 20 0": "M0,0A5,5,0,0,1,10,0A5,5,0,1,0,20,0",
        }
        for d, expected in cases.items():
            with self.subTest(d=d):
                self.assertEqual(described(d), expected)

    def test_implicit_lineto_after_a_relative_moveto_is_relative(self):
        self.assertEqual(described("M1 1 m2 2 3 3"), "M1,1M3,3L6,6")


class TestContinuingFromAPreviousCommand(unittest.TestCase):

    def test_commands_extend_the_given_command(self):
        self.assertEqual(described("l5 5", MoveLC(None, (1, 1))), "M1,1L6,6")

    def test_a_moveto_does_not_discard_the_given_command(self):
        self.assertEqual(described("M5 5", MoveLC(None, (1, 1))), "M1,1M5,5")
        self.assertEqual(described("m5 5 6 6", MoveLC(None, (1, 1))), "M1,1M6,6L12,12")

    def test_the_result_is_the_last_command(self):
        last = parse_each("M0,0 L10,0 L10,10")
        self.assertEqual(tuple(last.to()), (10, 10))
        self.assertEqual(tuple(last._prev.to()), (10, 0))


class TestMalformedInput(unittest.TestCase):

    def test_a_number_where_a_command_is_expected(self):
        for d in ("5", "z 5", "Z 5"):
            with self.subTest(d=d):
                with self.assertRaises(ValueError) as ctx:
                    parse_each(d)
                self.assertEqual(str(ctx.exception), f"Command expected 'None' '{d}'")

    def test_a_command_where_a_number_is_expected(self):
        with self.assertRaises(ValueError) as ctx:
            parse_each("M0 L1 2")
        self.assertEqual(str(ctx.exception), "Number expected 'None' 'M0 L1 2'")

    def test_input_that_ends_inside_a_command_is_rejected(self):
        # The exact exception type is not part of the contract.
        for d in ("M", "M10", "M1,2 L3", "A1 2 3 4 5 6", "C1 2 3 4 5"):
            with self.subTest(d=d):
                with self.assertRaises(Exception):
                    parse_each(d)

    def test_errors_inside_commands_propagate(self):
        with self.assertRaises(ValueError):
            parse_each("M0,0 A0 5 0 0 1 10 0")  # zero radius
