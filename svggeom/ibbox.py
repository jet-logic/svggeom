"""Immutable axis-aligned bounding boxes (a tuple subclass of two ``Interval``)."""

from math import hypot
from typing import Generator, Optional, Sequence, overload

from .bbox import Interval, IntervalArgs


def _restore(cls, x_min, x_max, y_min, y_max):
    """Rebuild a box from its four bounds (used by copy, deepcopy and pickle)"""
    x = Interval() if x_min > x_max else Interval(x_min, x_max)
    y = Interval() if y_min > y_max else Interval(y_min, y_max)
    return cls(x, y)


class BoundingBox(tuple[Interval, Interval]):
    """An immutable bounding box: the pair of ``Interval`` s ``(x, y)``.

    BoundingBox(other)
    BoundingBox(x, y)
    BoundingBox((x1, x2), (y1, y2))

    Boxes never change after construction: ``+``, ``&``, ``*``, unary ``-``,
    :meth:`resize` and :meth:`transform` all return a *new* box. ``+=``, ``&=``
    and ``*=`` need no special support, since Python rebinds the name to the new
    box. Boxes are hashable, and compare equal only to other boxes.

    Like ``Interval``, a box is still a 2-tuple, so ``x, y = box`` works; the
    other sequence operators (``+``, ``*``, ``==``, ordering) are overridden
    below to keep their box meaning instead of their tuple meaning.
    """

    __slots__ = ()

    # We use __new__ instead of __init__ because tuples are immutable
    # and must be initialized at creation time.
    @overload
    def __new__(cls, other: Optional["BoundingBox"] = None) -> "BoundingBox": ...

    @overload
    def __new__(cls, x: IntervalArgs, y: IntervalArgs) -> "BoundingBox": ...

    @overload
    def __new__(
        cls, v: tuple[tuple[float, float], tuple[float, float]]
    ) -> "BoundingBox": ...

    def __new__(cls, x=None, y=None):  # type: ignore
        if y is None:
            if x is None:
                # identity for addition, zero for intersection
                pass
            elif isinstance(x, BoundingBox):
                x, y = x.x, x.y
            elif isinstance(x, tuple):
                x, y = x[0], x[1]
            else:
                raise ValueError(
                    f"Not a number for scaling: {str(x)} ({type(x).__name__})"
                )
        return super().__new__(cls, (Interval(x), Interval(y)))

    @classmethod
    def from_rect(cls, x: float, y: float, width: float, height: float):
        """Create a bounding box using x, y, width and height"""
        return cls((x, x + width), (y, y + height))

    # -- components -----------------------------------------------------------

    @property
    def x(self) -> Interval:
        return self[0]

    @property
    def y(self) -> Interval:
        return self[1]

    @property
    def width(self):
        return self.x.size

    @property
    def height(self):
        return self.y.size

    @property
    def top(self):
        return self.y.minimum

    @property
    def left(self):
        return self.x.minimum

    @property
    def bottom(self):
        return self.y.maximum

    @property
    def right(self):
        return self.x.maximum

    @property
    def center_x(self):
        return self.x.center

    @property
    def center_y(self):
        return self.y.center

    @property
    def min_y(self):
        return self.y.minimum

    @property
    def min_x(self):
        return self.x.minimum

    @property
    def max_y(self):
        return self.y.maximum

    @property
    def max_x(self):
        return self.x.maximum

    @property
    def diagonal_length(self):
        return hypot(self.width, self.height)

    @property
    def area(self):
        """Return area of the bounding box"""
        return self.width * self.height

    @property
    def minimum(self):
        """Return the minimum x,y coords"""
        return (self.x.minimum, self.y.minimum)

    @property
    def maximum(self):
        """Return the maximum x,y coords"""
        return (self.x.maximum, self.y.maximum)

    @property
    def center(self):
        """Returns the middle of the bounding box"""
        return (self.x.center, self.y.center)

    @property
    def size(self):
        return (self.x.size, self.y.size)

    # -- pickling / identity --------------------------------------------------

    def __reduce__(self):
        # Rebuild from the four floats rather than from the two Interval objects:
        # copying an *empty* Interval (+inf, -inf) goes through Interval.__new__
        # with a plain tuple, which re-sorts it into (-inf, +inf).
        x, y = self.x, self.y
        return (_restore, (type(self), x.minimum, x.maximum, y.minimum, y.maximum))

    def __eq__(self, other) -> bool:
        # Only boxes compare equal to boxes: without the isinstance check a box
        # would also equal the plain tuple ``((0, 10), (0, 10))``.
        if isinstance(other, BoundingBox):
            return self.x == other.x and self.y == other.y
        return False

    def __ne__(self, other) -> bool:
        # tuple defines its own __ne__, which would bypass the __eq__ above.
        return not self == other

    def __hash__(self) -> int:
        # ``Interval`` is not hashable (it compares equal to plain numbers), so
        # hash the four floats, which is consistent with __eq__.
        return hash((self.x.minimum, self.x.maximum, self.y.minimum, self.y.maximum))

    # Boxes have no order; don't inherit tuple's lexicographic one.
    def __lt__(self, other):
        return NotImplemented

    __le__ = __gt__ = __ge__ = __lt__

    def __repr__(self) -> str:
        return f"{type(self).__name__}({tuple(self.x)}, {tuple(self.y)})"

    def __bool__(self) -> bool:
        return bool(self.x) and bool(self.y)

    # -- operators (all return a new box) -------------------------------------

    def __neg__(self):
        return type(self)(-self.x, -self.y)

    def __add__(self, other):  # type: ignore[override]
        """Calculate the bounding box that covers both given bounding boxes"""
        other = type(self)(other)
        return type(self)(self.x + other.x, self.y + other.y)

    def __radd__(self, other):  # type: ignore[override]
        return self + other

    def __and__(self, other):
        """Calculate the bounding box where both given bounding boxes overlap"""
        other = type(self)(other)
        x, y = self.x & other.x, self.y & other.y
        if not x or not y:
            return type(self)()
        return type(self)(x, y)

    def __rand__(self, other):
        return self & other

    def __mul__(self, factor):  # type: ignore[override]
        return type(self)(self.x * factor, self.y * factor)

    def __rmul__(self, factor):  # type: ignore[override]
        return self * factor

    # -- derived boxes --------------------------------------------------------

    def resize(self, delta_x: float, delta_y: Optional[float] = None):
        """Enlarges / shrinks a bounding box by a constant value. If only delta_x
        is given, each side is moved by the same amount; if delta_y is given,
        different deltas are applied to horizontal and vertical intervals."""
        if delta_y is None:
            delta_y = delta_x
        return type(self)(
            (self.x.minimum - delta_x, self.x.maximum + delta_x),
            (self.y.minimum - delta_y, self.y.maximum + delta_y),
        )

    def equals(self, p: "BoundingBox", epsilon=1e-12):
        if not p:
            return False
        elif p is self:
            return True
        return self.x.equals(p.x, epsilon=epsilon) and self.y.equals(
            p.y, epsilon=epsilon
        )

    def dump_rect(self):
        return (self.left, self.top, self.width, self.height)

    def transform(self, m: Sequence[float]):
        """Return the box bounding this one after applying the SVG hexad ``m``"""
        if not self:
            return type(self)()  # return empty
        xMin = yMin = float("inf")
        xMax = yMax = float("-inf")
        left, top, bottom, right = self.left, self.top, self.bottom, self.right
        a, b, c, d, e, f = m
        corners = (
            (left, top),
            (right, top),
            (left, bottom),
            (right, bottom),
        )
        for x, y in corners:
            nx = a * x + c * y + e
            ny = b * x + d * y + f
            xMin = min(xMin, nx)
            xMax = max(xMax, nx)
            yMin = min(yMin, ny)
            yMax = max(yMax, ny)
        return type(self)((xMin, xMax), (yMin, yMax))
