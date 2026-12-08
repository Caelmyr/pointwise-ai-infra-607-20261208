# Tensor Receipt

Tensor Receipt reads quantized inference replies on stdin and writes one JSON receipt per nonblank line on stdout. It runs with CPython 3.11 or newer and the standard library.

```sh
python3 -B -m unittest -v
python3 -B tensor_receipt.py fixtures/spec.json --chunk-size 7 < fixtures/legacy.ndjson
python3 -B tensor_receipt.py fixtures/spec.json < fixtures/ragged.ndjson
python3 -B tensor_receipt.py fixtures/spec.json --chunk-size 7 < fixtures/session.ndjson
python3 -B fixtures/load.py --spec /tmp/tensor-reference.json > /tmp/tensor-load.ndjson
python3 -B tensor_receipt.py /tmp/tensor-reference.json --chunk-size 4096 < /tmp/tensor-load.ndjson
```

`fixtures/ragged.ndjson` contains just the second reply from `session.ndjson`. Use it to inspect the shape outcome on its own.

The reference's `shape` lists one to four axis lengths from outermost to innermost. `runs` gives pairs of positive count and integer value in row-major order, covering exactly the declared shape. `max_ranges` limits the number of repair segments the worker receives for one reply. The reference is read once. Each input line is meant to be an independent JSON array of arrays or integers, using signed 32-bit integers. Space, tab, and carriage return are accepted as whitespace. The input may end at the last byte of a reply or with LF. Lines containing only whitespace are ignored. `--chunk-size` sets the maximum bytes read in one call (1 through 65536).

`reply` is the zero-based receipt number. `differences` counts different cells when comparison is possible. A range has a zero-based flattened `row` number (all axes except the last) and half-open cell bounds `start` and `end` within the row. `retry` is a coordinate-based request to recompute the listed ranges. `match` needs no action, `replace` asks for the whole tensor again, and `shape` and `invalid` identify rejected results.

The default load has two mismatched cells on either side of the first row break. `fixtures/load.py --pattern alternating` instead changes every other cell. Both patterns use the same reference.
