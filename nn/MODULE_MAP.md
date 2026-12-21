# tigr_nn module map

| Source | Responsibility |
| --- | --- |
| `__init__.tg` | Public entry point |
| `_ops.tg` | tigr_compute plan helpers: binary add/mul, scale, full, sum/dot reduce, matmul from `dot` over row/column views |
| `_tape.tg` | `Tape`: node recording, reverse-mode `backward`, release after last use, `close` |
| `_params.tg` | `ParamSet`: parameter and gradient tensors, in-place accumulation, checkpoint text |
| `_optim.tg` | `SGD`, `AdamW`, `AdamWConfig`, `clip_grad_norm`, `clip_grad_value`, `grad_norm`, `grads_finite` |
| `_rng.tg` | `Rng` (xoshiro128** on 32-bit ints; checkpointable) |
| `_serial.tg` | Bit-exact float text (binary64 bit patterns), checkpoint field parsing |
| `../tests/` | `test_nn.tg` (conformance, gradcheck, resume), `leak_driver.tg` (leak gate), `run_tests.ps1` |

Depends on: `tensor` (tigr_tensor), `compute` (tigr_compute). Neither imports `nn`.
