# Example benchmarks

`run.py` runs each example in `examples/` headless at several world counts and
saves the timings that the example prints. `plot.py` plots saved runs against
each other.

```sh
uv run benchmarks/run.py                     # every example at 1, 2, 4 worlds
uv run benchmarks/run.py --worlds 1 4 16 64 --examples clutter strandbeest
uv run benchmarks/plot.py                    # the latest run
uv run benchmarks/plot.py --last 3           # the latest 3 runs
uv run benchmarks/plot.py RUN.json RUN.json  # chosen runs
uv run benchmarks/plot.py --output plot.png  # save instead of showing
```

Each (example, world count) runs as `examples/<name>.py --viewer null
--world-count N` in its own process. The timings come from the example's own
`FrameTimer`, which writes them as JSON when `DRAKE_WARP_TIMING_JSON` names a
file. They are the numbers a headless run prints: physics time only, after
the warmup frames. Each run is saved to
`benchmarks/results/<time>-<commit>.json` with its commit, whether the tree
was dirty, the device, the host, and package versions. `benchmarks/results/`
is gitignored, so runs accumulate locally.

To compare commits, check each one out, run `run.py`, and plot the files.

The plot has three rows against the number of worlds. The top row is the
real-time rate per step: the time step h over the step's wall time, a
frame's physics time divided by its substeps. Its markers are medians over
the timed frames, and its error bars span the 5th to 95th percentile. The
middle row is the total physics wall time [s], and the bottom row is the
throughput, worlds × steps / wall time [world-steps/s].

Stop other GPU work, including tests, before running benchmarks.
