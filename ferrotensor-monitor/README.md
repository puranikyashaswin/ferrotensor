# ferrotensor-monitor

A terminal dashboard (ratatui) for watching [Ferrotensor](../README.md) training
runs: dashboard, training, chat and model tabs, with live system stats.
Started from the CLI:

```bash
cargo run -p ferrotensor-cli --release -- --monitor
```

Environment variables:
- `FERROTENSOR_MONITOR_STATE_PATH`: path to `training_state.json` (defaults to `outputs/training_state.json`).
- `FERROTENSOR_MONITOR_MEMORY_REPORT_PATH`: optional path to a `memory_report.json` file written by `--memory-report` (defaults to `memory_report.json` beside `training_state.json`, read only when a training state is loaded and the report is not older than that state).

Unmeasured fields display `not measured`.
