"""Intervals and immutable axis-aligned bounding boxes."""

from math import hypot, isfinite
from typing import Generator, Optional, Sequence, Tuple, Union, overload

IntervalArgs = Union[
    "Interval", Tuple[float, float], float
]  # pylint: disable=invalid-name


class Interval(tuple[float, float]):
    """A pair of numbers that represent the minimum and maximum values.

    The values are stored as given and are never reordered, so pass the minimum
    first. ``Interval()`` is the empty interval ``(+inf, -inf)``; any interval
    with ``minimum > maximum`` counts as empty and is falsy.
    """

    # We use __new__ instead of __init__ because tuples are immutable
    # and must be initialized at creation time.
    def __new__(
        cls,
        x: Union[Optional["Interval"], Tuple[float, float], float] = None,
        y: Optional[float] = None,
    ) -> "Interval":
        if y is not None:
            if isinstance(x, (int, float)) and isinstance(y, (int, float)):
                min_val, max_val = float(x), float(y)
            else:
                raise ValueError(
                    f"Not a number for scaling: {str((x, y))} "
                    f"({type(x).__name__},{type(y).__name__})"
                )
        else:
            value = x
            if value is None:
                # identity for addition, zero for intersection
                min_val, max_val = float("+inf"), float("-inf")
            elif isinstance(value, Interval):
                min_val, max_val = value.minimum, value.maximum
            elif isinstance(value, (tuple, list)) and len(value) == 2:
                min_val, max_val = value
            elif isinstance(value, (int, float)):
                min_val = max_val = float(value)
            else:
                raise ValueError(
                    f"Not a number for scaling: {str(value)} ({type(value).__name__})"
                )

        # Initialize the underlying tuple
        return super().__new__(cls, (min_val, max_val))

    # Expose tuple indices as properties to maintain API compatibility
    @property
    def minimum(self) -> float:
        return self[0]

    @property
    def maximum(self) -> float:
        return self[1]

    def __bool__(self):
        # ``<=`` is also False for NaN, so a NaN end is falsy in either position
        return (
            isfinite(self.minimum)
            and isfinite(self.maximum)
            and self.minimum <= self.maximum
        )

    def __neg__(self):
        return Interval((-1 * self.maximum, -1 * self.minimum))

    # --- Arithmetic Operators (Immutable) ---
    # Note: __iadd__, __iand__, and __imul__ are intentionally omitted.
    # Python will automatically use __add__, __and__, and __mul__ and
    # rebind the variable when +=, &=, or *= are used.

    def __add__(self, other):
        """Calculate the bounding interval that covers both given bounding intervals"""
        if other is None:
            return Interval(self)
        other = Interval(other)
        return Interval(
            (min(self.minimum, other.minimum), max(self.maximum, other.maximum))
        )

    def __radd__(self, other):
        if other is None:
            return Interval(self)
        return self + other

    def __and__(self, other: "Interval") -> "Interval":
        """Calculate the bounding interval where both given bounding intervals overlap

        ``None`` counts as the empty interval, the zero for intersection."""
        if other is None:
            return Interval()
        other = Interval(other)
        min_val = max(self.minimum, other.minimum)
        max_val = min(self.maximum, other.maximum)
        if min_val > max_val:
            return Interval()
        return Interval((min_val, max_val))

    def __rand__(self, other):
        return self & other

    def __mul__(self, other) -> "Interval":
        if other is None:
            return Interval(self)
        low, high = self.minimum * other, self.maximum * other
        if other < 0:
            low, high = high, low
        return Interval((low, high))

    def __rmul__(self, other) -> "Interval":
        # Without this, ``2 * Interval(1, 2)`` silently falls back to tuple
        # repetition and yields ``(1, 2, 1, 2)``.
        return self * other

    def __iter__(self) -> Generator[float, None, None]:
        yield self.minimum
        yield self.maximum

    def __eq__(self, other) -> bool:
        if isinstance(other, Interval):
            return super().__eq__(other)
        try:
            return super().__eq__(Interval(other))
        except ValueError:
            return False

    def __ne__(self, other) -> bool:
        # tuple defines its own __ne__, which would bypass the __eq__ above
        # (e.g. ``Interval(5) == 5`` and ``Interval(5) != 5`` were both true).
        return not self == other

    def __contains__(self, value) -> bool:
        return self.minimum <= value <= self.maximum

    def __repr__(self) -> str:
        return f"Interval({self.minimum}, {self.maximum})"

    @property
    def center(self) -> float:
        return self.minimum + ((self.maximum - self.minimum) / 2)

    @property
    def size(self) -> float:
        return self.maximum - self.minimum

    def equals(self, p: "Interval", epsilon=1e-12):
        if not p:
            return False
        elif p is self:
            return True
        return (
            abs(self.minimum - p.minimum) < epsilon
            and abs(self.maximum - p.maximum) < epsilon
        )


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
