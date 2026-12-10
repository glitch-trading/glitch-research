# glitch-research

Research work built on [glitch core](https://github.com/glitch-trading/glitch-core): the nightly research loop's agent roles and the studies they produce.

- `agents/`: role prompts for the loop (alpha researcher, quant developer, validator, operator) and the constitution every handoff follows.

The loop's rules live in core, because the guide and the Lab gates depend on them: the [research loop](https://github.com/glitch-trading/glitch-core/blob/main/docs/research-loop.md) and the [paper validation gates](https://github.com/glitch-trading/glitch-core/blob/main/crates/glitch-lab/README.md#paper-validation-gates). Existing evidence (reports, golden fixtures, provenance and experiment write-ups) also stays in core. Core tests and committed provenance hashes read it, and frozen hashes are never restamped.

New studies go here. A study depends on the core Python package and its Rust bindings:

```toml
[project]
dependencies = ["glitch @ git+https://github.com/glitch-trading/glitch-core@<commit>#subdirectory=python"]
```

Pin a core commit. A changed core hash invalidates earlier results under current code, so a new core version means a new study directory.

Research is paper only. Live eligibility stays `false`, and only the owner can promote a survivor or unseal a holdout.
