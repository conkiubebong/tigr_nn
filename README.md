# tigr_nn

## Package install

```sh
daomai install tigr_tensor-0.1.1 tigr_compute-0.1.1 tigr_nn-0.1.1
```

Use DaoMai 0.2.41 for the verified source and native x64 smoke checks.

Reverse-mode autograd, optimizers and checkpointable training state for the TANN
contract v1, built on `tigr_tensor` (tensors) and `tigr_compute` (execution).

- `Tape`: records forward ops on f32/f64 tensors and runs `backward(loss, params)`.
  Supported ops are `add`, `mul`, `scale` (by a constant), `sum`, `dot` and `matmul`, plus
  the helpers `sub`, `mean` and `mse`. Every forward op and every gradient formula runs as a
  `tigr_compute` `ExecutionPlan` on the `cpu-scalar-ref` backend. `matmul` is built from the
  real `dot` op over row and column views, because neither dependency has a matmul. Node
  tensors are closed right after their last use in `backward`, and `close()` releases the
  rest. A tape is single-use.
- `ParamSet`: named parameters with gradient accumulators. Parameters enter a tape as
  read-only views, so a set cannot be closed while a tape still uses it (`RESOURCE_BUSY`).
- `SGD` (momentum and coupled weight decay) and `AdamW` (decoupled weight decay) follow
  PyTorch's documented formulas. Updates are scalar f64 loops. A step whose gradients
  contain NaN or Inf is refused: it returns `False` and increments `skipped`.
- `clip_grad_norm` clips by global L2 norm using the PyTorch formula
  `max_norm / (norm + 1e-6)`. `clip_grad_value` clamps each element. `grad_norm` and
  `grads_finite` are also provided.
- `Rng` is a seeded xoshiro128** generator. `state_text()` and `load_text()` make the
  RNG, the parameters and both optimizers checkpointable bit-exactly (floats are stored
  as binary64 bit patterns), so a resumed run reproduces an uninterrupted one exactly.

This package is CPU scalar reference code only. It implements no GPU, NPU, SIMD or other
acceleration and claims none. Explicit `close()` everywhere; no finalizers.

Import name: `nn`. Depends on `tigr_tensor` and
`tigr_compute`; neither imports `nn`.

The local source baseline uses `tigr_tensor` v0.1.1 and `tigr_compute` v0.1.1. Plan outputs use
the public `tensor_snapshot` API and keep a single tensor lifetime. Use the
pinned checkouts via `--path` when testing source changes.

## Example

```tigr
from nn import ParamSet, Tape, AdamW, AdamWConfig, clip_grad_norm


def shape(n: int) -> list[int]:
    s: list[int] = []
    s.append(n)
    return s


def main() -> None:
    ps: ParamSet = ParamSet("model", "f32")
    w0: list[float] = [0.5, -0.25]
    w: int = ps.add("w", shape(2), w0)
    cfg: AdamWConfig = AdamWConfig(0.01)
    opt: AdamW = AdamW(cfg)
    target: list[float] = [1.0, 2.0]
    for step in range(10):
        ps.zero_grad()
        tp: Tape = Tape("tape.step")
        pw: int = tp.param(ps, w)
        t: int = tp.constant("f32", shape(2), target)
        loss: int = tp.mse(pw, t)
        tp.backward(loss, ps)
        tp.close()
        clip_grad_norm(ps, 1.0)
        opt.step(ps)
    ps.close()


main()
```

## Tests

```
daomai run --strict --no-cache --path . --path ..\tigr_tensor --path ..\tigr_compute tests/test_nn.tg
powershell -NoProfile -ExecutionPolicy Bypass -File tests\run_tests.ps1 -RuntimeRoot ..\Tigr\compiler -LinuxDistro Debian
```

`run_tests.ps1` runs the interpreter suite, a strict native Windows x64 build
that emits gradient claims with its own SHA-256, and a memory gate that compares
live blocks after 10 and 1,000 training steps. `-LinuxDistro` enables strict
Linux x64 execution in the specified WSL distro. Android ARM64 and ARMv7 are
build-only gates. `-SkipArm` runs the x64 gates independently.

On a Linux host the runner builds and executes linux-x64 binaries instead. The heap-block
leak gate needs `--mem-stats`, which linux-x64 binaries do not implement, so it runs on Windows
only; on Linux the leak driver still has to exit cleanly with no open tensor or buffer.
