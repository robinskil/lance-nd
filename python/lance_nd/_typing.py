"""Types for the options of the public API."""

from typing import Any, Literal, Protocol, TypedDict, Union

Mode = Literal["create", "overwrite"]
Casting = Literal["no", "safe", "same_kind", "promote"]
OnDrop = Literal["warn", "raise", "ignore"]


class ArrowStream(Protocol):
    """Arrow data with the Arrow C stream interface, such as a ``pyarrow.Table``."""

    def __arrow_c_stream__(self, requested_schema: Any = None) -> Any: ...


class ArrowArray(Protocol):
    """Arrow data with the Arrow C array interface, such as a ``pyarrow.RecordBatch``."""

    def __arrow_c_array__(self, requested_schema: Any = None) -> tuple[Any, Any]: ...


ArrowData = Union[ArrowStream, ArrowArray]


class ColumnOptions(TypedDict, total=False):
    """Encoding options of one column. A missing key keeps the Lance default.

    A new table without a compression in its column defaults gets "pcodec".
    "pcodec" compresses floating point values, and needs Lance file version
    2.3. With "pcodec", integer and time values, and the attributes of the
    variables, get "zstd". Other values keep the encoding that Lance selects.
    """

    compression: Literal["none", "lz4", "zstd", "pcodec"]
    #: Only with compression "zstd" (Lance default 3) or "pcodec" (0 to 12, Lance default 8).
    compression_level: int
    byte_stream_split: Literal["off", "on", "auto"]
    rle_threshold: float
    structural_encoding: Literal["miniblock", "fullzip"]
