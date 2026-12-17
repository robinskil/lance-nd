<p align="center">
  <img src="assets/logo-wordmark.svg" alt="lance-nd" width="420">
</p>

<h3 align="center">N-dimensional Arrow arrays, stored in Lance</h3>

<p align="center">
  Stream nd record batches into a Lance table and read them back,<br>
  one nd record batch per row, with projection, filters and schema evolution.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/status-experimental-orange" alt="Status: experimental">
  <a href="https://crates.io/crates/lance-nd"><img src="https://img.shields.io/crates/v/lance-nd" alt="crates.io"></a>
  <a href="https://docs.rs/lance-nd"><img src="https://img.shields.io/docsrs/lance-nd" alt="docs.rs"></a>
  <a href="https://pypi.org/project/lance_nd/"><img src="https://img.shields.io/pypi/v/lance_nd" alt="PyPI"></a>
  <a href="https://github.com/robinskil/lance-nd/actions/workflows/ci.yml"><img src="https://github.com/robinskil/lance-nd/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="License: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/rust-1.95%2B-orange?logo=rust" alt="Rust 1.95+">
  <img src="https://img.shields.io/badge/lance-15-1E3A8A" alt="Lance 15">
  <img src="https://img.shields.io/badge/arrow-59-1E3A8A" alt="Arrow 59">
</p>

<p align="center">
  <a href="#install">Install</a> ·
  <a href="#rust">Rust</a> ·
  <a href="#python">Python</a> ·
  <a href="https://github.com/robinskil/lance-nd/wiki">Wiki</a> ·
  <a href="FORMAT.md">Specification</a>
</p>

---

lance-nd stores N-dimensional array data in a
[Lance](https://lancedb.github.io/lance/) table. Each table row is one nd
record batch of [nd-arrow-array](https://github.com/robinskil/nd-arrow-array):
a set of named N-dimensional arrays with their dimensions and attributes,
such as one xarray dataset.

- The Lance table schema **is** the nd-arrow encoding, so any Arrow or Lance
  reader can read the data.
- Rows can have different variables. New variables and attributes extend
  the table schema.
- Optional per-row stats let a scan skip rows on value filters.
- New tables compress floating point values with pcodec, on Lance file
  version 2.3. Integer and time values, and the attributes of the
  variables, get Zstandard. In a test on ocean data, the table got about
  4 times smaller than without compression.
- A variable can get a wider type, for example `Float32` to `Float64`. Only
  that column is written again, also in a table with thousands of variables.
- Tables live on local disk, S3, Google Cloud Storage or Azure.

## Install

```toml
[dependencies]
lance-nd = "0.6"
nd-arrow-array = "0.6"
```

Turn on the cargo feature `aws`, `gcp` or `azure` for an object store.
Lance needs `protoc` to build.

## Rust

```rust
use futures::{StreamExt, stream};
use lance_nd::{WriteOptions, scan, write};

// `batches` is an iterator of nd_arrow_array::NdRecordBatch.
let rows = stream::iter(batches.map(Ok));
let table = write("data/arrays.lance", rows, &WriteOptions::default()).await?;

let mut rows = scan(&table)
    .project(&["temperature"])
    .filter("__global_attrs__.id = 'a'")
    .try_into_stream()
    .await?;
while let Some(batch) = rows.next().await {
    println!("{:?}", batch?.target());
}
```

## Python

```python
import xarray as xr
import lance_nd

with lance_nd.create("data/arrays.lance", stats=True) as writer:
    writer.write(xr.open_dataset("obs.nc"))

table = lance_nd.open("data/arrays.lance")
for batch in table.scan(project=["sst"], prune="sst.values > 300"):
    ds = batch.to_xarray()
```

See [python/README.md](python/README.md) to install the package.

## Documentation

The [wiki](https://github.com/robinskil/lance-nd/wiki) explains each part in depth:

- [Table layout](https://github.com/robinskil/lance-nd/wiki/Table-Layout): the data model, columns and schema evolution.
- [Writing](https://github.com/robinskil/lance-nd/wiki/Writing): `NdWriter`, errors, fragments, casting and column encoding.
- [Reading and filters](https://github.com/robinskil/lance-nd/wiki/Reading-and-Filters): stats, pruning and filters.
- [Object stores](https://github.com/robinskil/lance-nd/wiki/Object-Stores): S3, Google Cloud Storage and Azure.
- [Delete, compact and versions](https://github.com/robinskil/lance-nd/wiki/Maintenance).
- [Python](https://github.com/robinskil/lance-nd/wiki/Python): the full Python API and the encoding rules.

[FORMAT.md](FORMAT.md) is the specification of the lance-nd table.

## Tests

```bash
cargo test --workspace
```

The scale and performance tests do not run by default. Run them in release
mode:

```bash
cargo test --release --test scale -- --ignored --nocapture
cargo test --release --test perf -- --ignored --nocapture --test-threads 1
```

The `perf` tests time a widen, an append, a sparse write and a compaction
against the number of variables, and measure the memory of a writer. Environment variables such
as `LANCE_ND_WIDTHS` and `LANCE_ND_FILES` set the sizes, see the top of
`tests/perf.rs`.

## Status

lance-nd is experimental. It has no indexes. A table is a `lance::Dataset`,
so a new major version of Lance is a breaking change of the Rust API.

lance-nd 0.3 uses Lance 14. It reads and changes the tables of lance-nd 0.2,
and lance-nd 0.2 reads and changes the tables of 0.3.

lance-nd 0.5 uses Lance 15 and writes table format 2. It reads tables of
format 1, and sets a table to format 2 when it adds or rewrites rows. lance-nd
0.4 and older use Lance 14, which cannot read each fragment of format 2, so
they reject a table of format 2.

lance-nd 0.6 uses Lance 15 and creates tables with Lance file version 2.3,
with pcodec for floating point values. It keeps the file version of an
existing table. lance-nd 0.5 can read the tables of 0.6. Do not append to
a table of 0.6 with lance-nd 0.5: it writes data files of file version 2.2.

A writer and a compaction put members in groups by one rule. A member is a
row for a writer and a set of small fragments for a compaction:

1. A group has the variables of all its members.
2. A member joins the narrowest group that holds each of its variables.
3. Else it joins the group that it shares the most variables with, when the
   two have at most `max_group_variables` (default 64) variables together.
4. Else it starts a new group.

The global attributes and the stats columns do not count as variables.

A writer holds the rows of each group in memory and writes them to the
open fragment of the group. A fragment that gets new variables (rule 3) or
new attribute keys gets one new data file for the new columns of the rows
that it writes, with nulls for its earlier rows. A fragment has at most 8
data files. A fragment closes when its rows reach `target_fragment_bytes`
(default 128 MiB) in memory. The fragments are smaller on disk, as Lance
compresses them.

A writer keeps up to `max_open_groups` (default 16) fragments open. Above
it, the writer closes the group that got its last row the longest time
ago, so a busy group keeps its fragment. The table thus does not keep the
row order. Set `max_open_groups` to 1 to keep the row order.

A compaction plans with the fragment list only: the variables and the size
on disk of each fragment. It reads no data for the plan. A fragment is small
when its live rows are below `small_fragment_bytes` on disk (default
64 MiB). Deleted rows do not count. The small fragments with the same
variables are one member. The fragments of each group stream to new
fragments of `target_fragment_bytes` on disk, with one data file each and
without their deleted rows. A fragment without a fragment to merge with
stays as it is. A compaction does not keep the row order.

Each path is a stream. A writer keeps its memory below `memory_limit`
(default 512 MiB): the Arrow memory of the held rows and the rows that
Lance buffers for the open data files. All open fragments share this
limit. A fragment can buffer up to `write_buffer_bytes` (default 128 MiB),
at most a quarter of the limit, but counts only the rows it got. Above the
limit, the writer first writes the group with the most held rows, so the
new columns of many rows go to one data file. When no rows are held, it
closes the fragment with the most buffered bytes times the rows since its
last row: a busy fragment stays open, and a large idle one closes first.
A group merges its
small held batches into one batch of about 1 MiB. A low limit thus gives
smaller pages, not smaller fragments, and Lance still compresses each
column per page. A compaction reads each fragment in steps of about 64 MiB
on disk. A widen reads each fragment in the batches of Lance.
