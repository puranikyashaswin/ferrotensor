# Contributing to Ferrotensor

Ferrotensor is a young, one-maintainer project, so small,
focused pull requests that come with tests are the easiest to review and merge.

## Setup

You need Rust 1.88 or newer (stable). A GPU is optional: the default test
suite runs on the CPU device.

```bash
git clone https://github.com/puranikyashaswin/ferrotensor.git
cd ferrotensor
cargo build --workspace
cargo test --workspace
```

Then check that Ferrotensor sees your GPU and that its kernels agree with a
CPU reference, and try an example:

```bash
cargo run --release -p ferrotensor-cli -- info --check
cargo run --release -p ferrotensor --example quickstart
```

Building the whole workspace needs a few GB of RAM; on small machines use
`CARGO_BUILD_JOBS=2` and build one crate at a time (`-p ferrotensor`).

## Where things are

| You want to... | Read |
|----------------|------|
| understand how a tensor op becomes a GPU kernel | [docs/architecture.md](docs/architecture.md) |
| add a GPU op, with tests | [docs/writing-a-kernel.md](docs/writing-a-kernel.md) |
| see what works today | [docs/use-cases.md](docs/use-cases.md) |
| find something to work on | [good first issues](https://github.com/puranikyashaswin/ferrotensor/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) |

The crates: `ferrotensor` is the tensor API (tensor, autograd, `nn`, `optim`, `data`,
`serialize`); `ferrotensor-backend`, `ferrotensor-autograd`, `ferrotensor-graph`, `ferrotensor-loader`,
`ferrotensor-trainer`, `ferrotensor-cli`, `ferrotensor-monitor` and `ferrotensor-hub` are the LLM
fine-tuning stack; `benchmarks` holds the GPU benchmarks. Each crate has a
README.

## Tests

```bash
cargo test --workspace                      # everything; no GPU needed
cargo test -p ferrotensor                         # one crate
cargo test -p ferrotensor --lib tensor::tests     # one module
```

### GPU tests are opt-in

Tests that need a GPU are skipped unless you set `FERROTENSOR_RUN_GPU_TESTS=1`.
CI sets it in one job that runs the GPU suites on Mesa lavapipe (Vulkan on the
CPU), so every PR is checked on the Vulkan path; behaviour on a real GPU still
needs a local run:

```bash
FERROTENSOR_RUN_GPU_TESTS=1 cargo test -p ferrotensor --lib -- --test-threads=1
```

Give every GPU test command `-- --test-threads=1`, as CI does. On an NVIDIA
A10G, GPU tests that ran in parallel in one process stalled with the GPU at 0
percent.

With the variable set, the op test suite also runs every case on the GPU and
requires its forward values and gradients to match the CPU result, and a
missing GPU is a failure. Without it, those tests print "skipping GPU parity"
and pass. If you change a kernel or a backward formula, run the GPU tests
locally before opening the PR and say so in the description.

Test types you will meet:

- **Gradient checks** (`ferrotensor/src/tensor/tests.rs`): add a `case(...)` line
  for a new op; it is checked against finite differences.
- **Shader validation** (`kernels_pass_naga_validation`): parses and validates
  the WGSL with naga, so shader typos fail on any machine.
- **Doc tests**: public items carry runnable examples; `cargo test` runs them.

## Style and checks

Run these before pushing; they are what CI runs. `scripts/verify.sh` runs the
formatting check, clippy, the workspace tests and the examples that need no
GPU, in one command and without a GPU; it does not build the docs.

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
RUSTDOCFLAGS="-D rustdoc::broken_intra_doc_links" cargo doc --workspace --no-deps --exclude ferrotensor-cli
RUSTDOCFLAGS="-D rustdoc::broken_intra_doc_links" cargo doc -p ferrotensor-cli --no-deps
```

Every crate sets `[lints] workspace = true`, so the workspace lints apply
everywhere, and CI runs clippy with `-D warnings`:

- Document every public item (`missing_docs` is a warning).
- `unsafe` code is denied, except a few documented sites: the loader's two
  memory-map sites, each marked with `#[expect(unsafe_code, reason = "...")]`
  and a `SAFETY` comment. [AGENTS.md](AGENTS.md) lists all of them.
- No `unwrap()`, `expect()` or `panic!` in library code except for
  documented precondition panics; `unwrap_used`, `expect_used` and `panic`
  are warnings, so `-D warnings` fails on them.
- Match the surrounding code: naming, comment density, error handling.
- Do not add benchmark or performance claims to docs without a measurement you
  can reproduce, and say which machine produced it.

## Pull requests

1. Open or comment on an issue first for anything larger than a small fix.
2. Branch from `develop` (`feat/...`, `fix/...`, `perf/...` or `docs/...`),
   keep the change focused, add tests, and open the PR against `develop`.
3. Make sure fmt, clippy, tests and docs pass as above.
4. Write a clear commit message: a short imperative subject (about 50
   characters), and a body saying why when it is not obvious. Conventional
   prefixes (`fix:`, `feat:`, `docs:`) are fine but not required.
5. Open the PR with what changed, how you tested it (including whether you ran
   the GPU tests, and on what hardware), and anything you are unsure about.
   End the body with a `Changelog:` line that summarizes the change in one
   sentence, and add the change to `CHANGELOG.md` where it applies.
6. Expect review comments; push fixes as new commits and they will be squashed
   or rebased on merge.

[AGENTS.md](AGENTS.md) holds the rules for code in full: no `unwrap`, `expect`
or `panic!` outside tests, how a lint is suppressed, no new dependency without
the maintainer's approval, one concern per pull request, and tests that assert
exact values against an independent reference.

Work collects on `develop`, and `main` holds the releases. Every change goes
from a topic branch into `develop` by a pull request, and the branch is deleted
after the merge. `main` changes only by one pull request from `develop` when the
work there is ready for a release. An urgent fix for a release goes from `main`
to a `fix/...` branch and a pull request into `main`, and `main` is then merged
back into `develop`. Both branches are protected: no direct pushes, and every
change needs a pull request with the required checks green.

Docs follow the same rule as code: every command and number in them must be
something you ran.

## Good first issues

[the issue tracker](https://github.com/puranikyashaswin/ferrotensor/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) lists concrete, small
tasks with the files involved. Typical entry points:

- add a missing element-wise op or loss (follow
  [writing-a-kernel.md](docs/writing-a-kernel.md); the test is one line);
- add a GPU/CPU parity test for a layer that only has CPU tests;
- fix a documented API inconsistency;
- improve a doc page or add a runnable example (it must run, and its output
  goes in the page).

If you want to take one, comment on the issue so work is not duplicated.

## Reporting issues

- **Bugs:** include `rustc --version`, OS, GPU (the output of
  `ferrotensor info --check --json`, or `Device::best().name()` from the
  library), and the smallest program that reproduces it. Say whether it also fails on
  `Device::cpu()`, which shows whether the bug is in a kernel or in the op logic.
- **Features:** describe the use case first, then the proposed API.
- **Security issues:** see [SECURITY.md](SECURITY.md); do not open a public issue.

## License

By contributing, you agree that your contributions are dual licensed under
MIT OR Apache-2.0, the same terms as the project, without any additional
terms or conditions.
