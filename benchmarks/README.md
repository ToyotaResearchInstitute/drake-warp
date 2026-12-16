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
was dirty, the device, and package versions. `benchmarks/results/`
is gitignored, so runs accumulate locally.

To compare commits, check each one out, run `run.py`, then use `plot.py` with
appropriate arguments.

Stop other GPU work, including tests, before running benchmarks.
