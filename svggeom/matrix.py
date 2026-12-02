"""Immutable 2D affine transformation matrices."""

from math import atan2, cos, fabs, pi, radians, sin, tan
from typing import Iterator, NoReturn, Optional, Sequence


class Matrix:
    """An immutable 2D affine transform.

    The transform is stored as three complex numbers ``arg1``, ``arg2`` and
    ``arg3`` such that a point ``z`` maps to
    ``arg1 * z + arg2 * z.conjugate() + arg3``.

    Instances never change after construction: every ``add_*`` builder, ``@``
    and unary ``-`` returns a *new* ``Matrix``. Matrices are hashable and
    compare equal when their three components are exactly equal.

    Because the builders return new matrices, always use the return value::

        m = Matrix().add_translate(10, 20).add_scale(2)
    """

    __slots__ = ("arg1", "arg2", "arg3")

    arg1: complex
    arg2: complex
    arg3: complex
    absolute_tolerance: float = 1e-05

    def __init__(
        self, c1: complex = 1 + 0j, c2: complex = 0 + 0j, c3: complex = 0 + 0j
    ) -> None:
        # Bypass our own __setattr__, which forbids assignment.
        set_ = object.__setattr__
        set_(self, "arg1", complex(c1))
        set_(self, "arg2", complex(c2))
        set_(self, "arg3", complex(c3))

    # -- immutability ---------------------------------------------------------

    def __setattr__(self, name: str, value) -> NoReturn:
        raise AttributeError(f"{type(self).__name__} is immutable")

    def __delattr__(self, name: str) -> NoReturn:
        raise AttributeError(f"{type(self).__name__} is immutable")

    def __reduce__(self):
        # The default slot-based reduce restores state with setattr, which we
        # block; rebuild from the components instead so that copy, deepcopy and
        # pickle all work.
        return (type(self), (self.arg1, self.arg2, self.arg3))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Matrix):
            return NotImplemented
        return (self.arg1, self.arg2, self.arg3) == (
            other.arg1,
            other.arg2,
            other.arg3,
        )

    def __hash__(self) -> int:
        return hash((self.arg1, self.arg2, self.arg3))

    def __repr__(self) -> str:
        # Exact (unlike a hexad, which can lose a bit of float precision), so
        # that ``eval(repr(m)) == m``.
        return f"{type(self).__name__}({self.arg1!r}, {self.arg2!r}, {self.arg3!r})"

    # -- hexad components -----------------------------------------------------

    @property
    def a(self):
        return (self.arg1 + self.arg2).real

    @property
    def b(self):
        return (self.arg1 + self.arg2).imag

    @property
    def c(self):
        return (self.arg2 - self.arg1).imag

    @property
    def d(self):
        return (self.arg1 - self.arg2).real

    @property
    def e(self):
        return self.arg3.real

    @property
    def f(self):
        return self.arg3.imag

    def to_hexad(self):
        """Returns the transform as a hexad matrix (used in svg)"""
        return (self.a, self.b, self.c, self.d, self.e, self.f)

    def __iter__(self) -> Iterator[float]:
        """Iterate the hexad floats ``a, b, c, d, e, f``, so ``tuple(m)`` equals
        ``m.to_hexad()`` and a matrix can be unpacked or passed wherever an SVG
        hexad is expected."""
        return iter(self.to_hexad())

    @classmethod
    def hexad(
        cls,
        a: float = 1,
        b: float = 0,
        c: float = 0,
        d: float = 1,
        e: float = 0,
        f: float = 0,
    ):
        return cls(
            (a + d) / 2 + 1j * (b - c) / 2, (a - d) / 2 + 1j * (b + c) / 2, e + f * 1j
        )

    # -- composition ----------------------------------------------------------

    def _compose(self, oa1: complex, oa2: complex, oa3: complex):
        """``self @ other`` for raw components, without any instance checks"""
        return type(self)(
            self.arg1 * oa1 + self.arg2 * oa2.conjugate(),
            self.arg1 * oa2 + self.arg2 * oa1.conjugate(),
            self.arg1 * oa3 + self.arg2 * oa3.conjugate() + self.arg3,
        )

    def __matmul__(self, matrix: "Matrix"):
        """Combine this transform with ``matrix`` (``matrix`` is applied first)"""
        if not isinstance(matrix, Matrix):
            return NotImplemented
        return self._compose(matrix.arg1, matrix.arg2, matrix.arg3)

    # ``m @= other`` needs no __imatmul__: Python falls back to ``m = m @ other``,
    # which rebinds ``m`` to a new matrix and leaves the old one untouched.

    def __neg__(self):
        """Returns an inverted transformation"""
        det = (self.arg1 * self.arg1.conjugate()) - (self.arg2 * self.arg2.conjugate())
        if det == 0:
            raise ValueError("Matrix is singular and cannot be inverted")

        # invert the rotation/scaling part
        na1 = self.arg1.conjugate() / det
        na2 = -(self.arg2 / det)
        # invert the translational part
        na3 = -na1 * self.arg3 - na2 * self.arg3.conjugate()
        return type(self)(na1, na2, na3)

    # -- classification -------------------------------------------------------

    def _is_URT(self, exactly=False):
        """
        Checks that transformation can be decomposed into product of
        Uniform scale (U), Rotation around origin (R) and translation (T)

        :return: decomposition as U*R*T is possible
        """
        tol = self.absolute_tolerance if not exactly else 0.0
        return (fabs(self.a - self.d) <= tol) and (fabs(self.b + self.c) <= tol)

    def is_identity(self):
        return self.arg1 == 1 + 0j and self.arg2 == 0 + 0j and self.arg3 == 0 + 0j

    def is_translate(self, exactly: bool = False):
        """Returns True if this transformation is ONLY translate"""
        tol = self.absolute_tolerance if not exactly else 0.0
        return (
            fabs(self.a - 1) <= tol
            and abs(self.d - 1) <= tol
            and fabs(self.b) <= tol
            and fabs(self.c) <= tol
        )

    def is_scale(self, exactly=False):
        """Returns True if this transformation is ONLY scale"""
        tol = self.absolute_tolerance if not exactly else 0.0
        return (
            fabs(self.e) <= tol
            and fabs(self.f) <= tol
            and fabs(self.b) <= tol
            and fabs(self.c) <= tol
        )

    def is_rotate(self, exactly=False):
        """Returns True if this transformation is ONLY rotate"""
        tol = self.absolute_tolerance if not exactly else 0.0
        return (
            self._is_URT(exactly=exactly)
            and fabs(self.e) <= tol
            and fabs(self.f) <= tol
            and fabs(self.a**2 + self.b**2 - 1) <= tol
        )

    def rotation_degrees(self):
        # type: () -> float
        """Return the amount of rotation in this transform"""
        if not self._is_URT(exactly=False):
            raise ValueError(
                "Rotation angle is undefined for non-uniformly scaled or skewed "
                "matrices"
            )
        return atan2(self.b, self.a) * 180 / pi

    def __str__(self):
        """Format the given matrix into a string representation for svg"""
        hexad = self.to_hexad()
        if self.is_translate():
            if self.is_identity():
                return ""
            return f"translate({self.e:.6g}, {self.f:.6g})"
        if self.is_scale():
            return f"scale({self.a:.6g}, {self.d:.6g})"
        if self.is_rotate():
            return f"rotate({self.rotation_degrees():.6g})"
        return f"matrix({' '.join(f'{var:.6g}' for var in hexad)})"

    # -- builders (each returns a new Matrix) ---------------------------------

    def add_rotate(
        self, deg, center_x: float | tuple[float, float] = 0, center_y: float = 0
    ):
        """Return this transformation followed-by-rotation (about an optional center)"""
        if isinstance(center_x, (tuple, list)):
            center_x, center_y = center_x
        c = complex(center_x, center_y)
        _cos, _sin = cos(radians(deg)), sin(radians(deg))
        return self._compose(_cos + 1j * _sin, 0j, c)._compose(1 + 0j, 0j, -c)

    def add_skewx(self, deg: float):
        """Return this transformation combined with a skew along x"""
        ttan = tan(radians(deg)) / 2
        return self._compose(1 - ttan * 1j, 0 + ttan * 1j, 0j)

    def add_skewy(self, deg: float):
        """Return this transformation combined with a skew along y"""
        ttan = tan(radians(deg)) / 2
        return self._compose(1 + ttan * 1j, 0 + ttan * 1j, 0j)

    def add_scale(self, sc_x: float, sc_y: Optional[float] = None):
        """Return this transformation combined with a scale"""
        sc_x = float(sc_x)
        sc_y = sc_x if sc_y is None else float(sc_y)
        return self._compose(complex((sc_x + sc_y) / 2), complex((sc_x - sc_y) / 2), 0j)

    def add_translate(self, x: float | tuple[float, float], y: float = 0):
        """Return this transformation combined with a translation"""
        if isinstance(x, (tuple, list)):
            x, y = x
        return self._compose(1 + 0j, 0j, complex(x, y))

    def add_skew_from_axis(self, skew: float, axis: float):
        """Return this transformation combined with a shear of ``skew`` degrees
        parallel to the line through the origin at ``axis`` degrees; points on
        that line stay where they are.

        Both angles are in degrees, like :meth:`add_rotate`, :meth:`add_skewx`
        and :meth:`add_skewy`."""
        return self.add_rotate(axis).add_matrix(c=tan(radians(skew))).add_rotate(-axis)

    def add_matrix(
        self,
        a: float = 1,
        b: float = 0,
        c: float = 0,
        d: float = 1,
        e: float = 0,
        f: float = 0,
    ):
        """Return this transformation combined with the given hexad"""
        return self @ type(self).hexad(a, b, c, d, e, f)

    # -- applying -------------------------------------------------------------

    def capply_to_point(self, point: complex) -> complex:
        """Transform a tuple (X, Y), return a complex"""
        return self.arg1 * point + self.arg2 * point.conjugate() + self.arg3

    def apply_to_point(self, point: Sequence[float]) -> tuple[float, float]:
        """Transform a vector (X, Y)"""
        c = self.capply_to_point(complex(point[0], point[1]))
        return c.real, c.imag
