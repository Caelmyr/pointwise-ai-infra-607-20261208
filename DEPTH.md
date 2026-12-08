# Runtime design

`wire.py` owns stdin framing and integer/array syntax for the model output. `tensor.py` checks that a result fits the reference's dimensions and associates compared cells with the worksheet. `repair.py` compares against the reference runs, counts changes, and builds the repair receipt. It consumes reference runs in row-major order. `spec.py` checks coverage and the worker's configured limits before any reply can be considered. `tensor_receipt.py` supplies the reference to the comparison and prints each reply's receipt to the worker.
