"""Native classes of lance-nd."""

import datetime
from collections.abc import Iterator

import pyarrow as pa
from nd_arrow_array import NdRecordBatch

from lance_nd._typing import ArrowData, Casting, ColumnOptions, Mode

class LanceNdError(Exception):
    """An error from lance-nd or Lance."""

class TableNotFoundError(LanceNdError):
    """No table exists at the uri."""

class TableExistsError(LanceNdError):
    """A table exists at the uri."""

class InvalidTableError(LanceNdError):
    """The table is not a lance-nd table of this format version."""

class SchemaMismatchError(LanceNdError):
    """A variable or attribute does not match the table schema."""

class CommitConflictError(LanceNdError):
    """Another commit changed the table first."""

class Writer:
    """A writer that makes all its datasets visible in one commit at ``finish()``."""

    @staticmethod
    def create(
        uri: str,
        mode: Mode = "create",
        column_defaults: ColumnOptions | None = None,
        column_options: dict[str, ColumnOptions] | None = None,
        stats: bool = False,
        target_fragment_bytes: int | None = None,
        write_parallelism: int | None = None,
        casting: Casting = "no",
        storage_options: dict[str, str] | None = None,
        exclusive: bool = False,
        max_group_variables: int | None = None,
        max_open_groups: int | None = None,
        memory_limit: int | None = None,
    ) -> Writer:
        """A writer for a new table. ``mode`` is "create" or "overwrite".

        ``stats`` stores the min and max of each variable per row.
        ``target_fragment_bytes`` and ``write_parallelism`` override the
        fragment size and the number of parallel fragment writes.
        ``casting`` is "no", "safe", "same_kind" or "promote".
        ``exclusive`` makes the whole write one commit at ``finish()``, see
        ``lance_nd.create``.

        A dataset joins an open fragment that holds each of its variables.
        A dataset with new variables joins the fragment that it shares the
        most variables with, when the two have at most
        ``max_group_variables`` (default 64) variables together. Else it
        starts a new fragment. ``max_open_groups`` (default 16) limits the
        open fragments, so the table does not keep the row order.
        The writer holds datasets in memory up to ``memory_limit`` (default
        512 MiB), with the write buffers of its open fragments.
        """

    @staticmethod
    def append(
        uri: str,
        column_options: dict[str, ColumnOptions] | None = None,
        target_fragment_bytes: int | None = None,
        write_parallelism: int | None = None,
        casting: Casting = "no",
        storage_options: dict[str, str] | None = None,
        exclusive: bool = False,
        max_group_variables: int | None = None,
        max_open_groups: int | None = None,
        memory_limit: int | None = None,
    ) -> Writer:
        """A writer that appends to an existing table, see ``create``."""

    def write(self, data: ArrowData) -> None:
        """Write Arrow data in the nd-arrow format, one dataset per row, without a commit."""

    def write_rows(self, rows: list[ArrowData]) -> None:
        """Write Arrow data in the nd-arrow format as one group of datasets, without a commit."""

    def finish(self) -> Table:
        """Commit all written datasets in one new table version."""

    def abort(self) -> None:
        """Drop all written datasets without a commit."""

class Table:
    """A lance-nd table at one version."""

    @staticmethod
    def open(uri: str, storage_options: dict[str, str] | None = None) -> Table:
        """Open the table at ``uri``."""

    @property
    def uri(self) -> str:
        """The uri of the table."""

    @property
    def version(self) -> int:
        """The Lance version of the table."""

    @property
    def has_stats(self) -> bool:
        """``True`` when the table stores the min and max of each variable per row."""

    @property
    def num_fragments(self) -> int:
        """The number of Lance fragments of the table."""

    def count_rows(self) -> int:
        """The number of datasets in the table."""

    def variables(self) -> list[str]:
        """The names of the variables in the table."""

    def scan(
        self,
        project: list[str] | None = None,
        filter: str | None = None,
        prune: str | None = None,
        limit: int | None = None,
        batch_size: int | None = None,
        batch_size_bytes: int | None = None,
    ) -> Scanner:
        """Read the datasets of the table as a stream of nd record batches.

        ``project`` takes whole variable names. Each batch keeps the global
        attributes, so an empty list reads only the global attributes.
        ``filter`` is an exact Lance SQL filter, for example
        ``__global_attrs__.title = 'a'``. ``prune`` is a Lance SQL filter on
        values, for example ``sst.values > 25``: it uses the stats to skip
        datasets that surely do not match, and a kept dataset comes back
        whole. ``batch_size`` and ``batch_size_bytes`` limit the Lance
        batches that the scan reads.
        """

    def take(self, offsets: list[int], project: list[str] | None = None) -> list[NdRecordBatch]:
        """Read the datasets at ``offsets``, in the order given.

        The offset of a dataset is its position in a scan without a filter.
        An offset can repeat. ``project`` works as in ``scan``. All datasets
        of one call are in memory at once.
        """

    def widen(self, variable: str, to: pa.DataType) -> None:
        """Change the value type of ``variable`` to the wider type ``to``.

        For example ``table.widen("sst", pa.float64())`` for float32 values.
        ``to`` must hold each old value exactly, as ``casting="safe"``. The
        stats get the new type too. lance-nd writes the variable and the
        stats column again, not the whole table.
        """

    def versions(self) -> list[tuple[int, datetime.datetime]]:
        """The versions that still have their files, oldest first, as
        ``(version, timestamp)`` pairs."""

    def checkout(self, version: int) -> Table:
        """The table at ``version``, to read."""

    def restore(self, version: int) -> None:
        """Make the content of ``version`` the latest version, in a new commit."""

    def delete(self, predicate: str) -> int:
        """Delete the datasets that match ``predicate``, a Lance SQL filter.

        Lance gets ``predicate`` with no change, so it must be exact for a
        dataset, for example ``__global_attrs__.title = 'a'`` or
        ``sst.attrs.units = 'K'``. Returns the number of deleted datasets.
        """

    def compact(
        self,
        target_fragment_bytes: int | None = None,
        deleted_fraction: float | None = None,
        memory_limit: int | None = None,
        max_group_variables: int | None = None,
        small_fragment_bytes: int | None = None,
    ) -> dict[str, int]:
        """Merge small fragments, split large fragments and remove deleted datasets.

        The target is ``target_fragment_bytes`` on disk (default 128 MiB).
        The plan reads only the fragment list, no data. A fragment is small
        when its datasets that are not deleted are below
        ``small_fragment_bytes`` on disk (default 64 MiB). The small
        fragments with the same variables are one group. A group joins a
        group that holds each of its variables. Two groups that share a
        variable merge when they have at most ``max_group_variables``
        (default 64) variables together. The fragments of each group stream
        to new fragments of the target size, without their deleted datasets. A
        fragment without a fragment to merge with stays as it is. The
        datasets do not keep their order.
        A fragment above twice the target is split. A fragment with at least
        ``deleted_fraction`` deleted datasets (default 0.1) is written again
        without them. Groups of fragments rewrite in
        parallel, at most one per core, within ``memory_limit`` bytes in total
        (default 4 GiB). Returns the counts ``fragments_removed``,
        ``fragments_added``, ``files_removed`` and ``files_added``.
        """

    def cleanup_old_versions(self, older_than: datetime.timedelta = ...) -> dict[str, int]:
        """Remove the files of the table versions older than ``older_than``.

        The default is 14 days. The current version always stays. Returns
        ``bytes_removed`` and ``old_versions``.
        """

class Scanner(Iterator[NdRecordBatch]):
    """A stream of nd record batches, one per dataset of the table.

    Each item is an ``nd_arrow_array.NdRecordBatch``. Its ``to_xarray()``
    gives the dataset as an ``xarray.Dataset``.
    """

    def __iter__(self) -> Scanner: ...
    def __next__(self) -> NdRecordBatch: ...

def _scan_batch(uri: str) -> pa.RecordBatch:
    """The whole table as one nd-arrow record batch. For tests only."""
