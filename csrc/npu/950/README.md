# Ascend 950 SIMT subgraph

`subgraph_950` and `subgraph_910b` are separately registered operators. The
existing `subgraph` interface chooses the backend for the current device.
The 950 backend loads its own `libsubgraph950.so`; the 910B backend continues
to use `aclnnClusterSubgraph` and its existing OPP package.

## Build and use

Source the CANN and torch_npu environment on an Ascend 950 machine, then run
from the repository root:

```bash
TORCH_CLUSTER_ONLY_OP=subgraph python setup.py build_ext --inplace
```

The build invokes `build.sh` with the `dav-3510` architecture and copies the
kernel library alongside the Python extension. An editable installation also
builds this library automatically on 950 hardware:

```bash
pip install -e . --no-build-isolation
```

```python
from torch_cluster import subgraph_950, subgraph_910b

out_rowptr, out_col, edge_id = subgraph_950(rowptr, col, nodes)
out_rowptr, out_col = subgraph_950(rowptr, col, nodes, return_edge_id=False)
# On 910B hardware, call subgraph_910b with the same arguments.
```

Inputs must be one-dimensional tensors on the same NPU with a matching
int32 or int64 dtype. They must describe valid CSR data and unique, in-range
selected nodes. N, E and Q must each fit in int32, including with int64 input.
Outputs follow the selected-node order, retain duplicate-edge order and
address the original column array with edge IDs. Explicit backend interfaces
reject hardware of the other type.

## Implementation

Six ordered launches implement mapping initialization, mapping writes,
edge counts, two levels of prefix scan and stable edge scattering.
`__simt_vf__` and `Simt::VF_CALL` execute the device work in the SIMT paradigm.
Short rows use individual threads; long rows and hubs use warp cooperation.
Warp shuffles implement prefix scans. The caller's current stream is captured
before dispatch to the OpCommand worker.

## Validation

```bash
python -m pytest Test/unit/test_subgraph.py Test/unit/test_subgraph_backends.py -q
```

The recorded 950 acceptance checked 32 document shapes with int32/int64 and uniform
or skewed degrees, plus empty/single-node cases. It checks both edge-ID return
modes against an independent NumPy CSR reference: 136 inputs, 272 calls.
Backend tests also cover duplicate edges, partial warps, hubs, changing inputs
and nondefault streams.

Performance follows the eight uploaded pyg-lib benchmark shapes with int32,
20 warmups and 100 measured iterations. The threshold is
`historical_CPU_ms / NPU_public_wall_ms >= 0.2`. The recorded 950 run achieved
a geometric mean of 10.411, an arithmetic mean of 18.68 and a minimum of 3.462;
all eight cases reached both 0.2 and 0.4. Hardware profiling separately
counts six device kernels per invocation. Historical CPU logs lack input
seeds/hashes, so they do not establish identical random inputs on both sides.

| Case | (N, E, Q) | CPU ms | 950 interface ms | 950 device ms | Ratio |
|---:|---|---:|---:|---:|---:|
| 0 | (65536, 4194304, 6400) | 2.292626 | 0.616343 | 0.054568 | 3.720 |
| 1 | (65536, 16777216, 6400) | 5.074346 | 0.818399 | 0.132355 | 6.200 |
| 2 | (65536, 2097152, 32768) | 9.317874 | 0.483992 | 0.135675 | 19.252 |
| 3 | (65536, 2097152, 57600) | 4.587184 | 0.592493 | 0.225505 | 7.742 |
| 4 | (65536, 2097152, 65536) | 3.315235 | 0.635258 | 0.252300 | 5.219 |
| 5 | (65536, 2097152, 6400) | 1.330157 | 0.384185 | 0.041850 | 3.462 |
| 6 | (1000000, 8388608, 100000) | 11.919088 | 0.161691 | 0.106283 | 73.715 |
| 7 | (1000000, 1048576, 100000) | 3.807254 | 0.126351 | 0.051922 | 30.132 |

Machine-readable copies live in `Test/performance/results/subgraph950_cases.json`
and `Test/precision/results/subgraph950.json`; `Test/README.md` holds the
report-level summary. The device-side column is not used for pass/fail.

The implementation was tested on Ascend950PR_9579 with CANN 9.0.0 beta.2,
PyTorch 2.7.1 and torch_npu 2.7.1.post8. The 910B path and backend coexistence have also been checked separately;
950 device execution still requires 950 hardware. Remaining costs include host synchronization for dynamic output
lengths, output capacity proportional to the original E, and load balance
for extreme single-hub graphs.
