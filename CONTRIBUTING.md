# Contributing to Cotter

Thanks for looking. Cotter is small, and issues and PRs get a quick answer.

## Setup

```sh
git clone https://github.com/yih0nk/cotter.git
cd cotter
python -m venv .venv && source .venv/bin/activate
pip install -e ".[all]" pytest
pytest            # a couple of minutes on a laptop, no GPU
```

To work on the LeRobot adapter you also need Python 3.12+ and
`pip install -e ".[lerobot]"`.

## What makes a PR easy to merge

- One change per PR, with a test that fails before it and passes after.
- Statistics changes name the method (paper or textbook) in the PR
  description and include a simulation test of the error rate or coverage.
  `tests/test_evalstats.py` has examples.
- New perturbations go in `cotter/lerobot.py` with a unit test in
  `tests/test_lerobot_adapter.py`.
- Numbers in the README or docs must come from a command you ran. Paste
  the command in the PR.
- Commit subjects follow conventional commits (`feat:`, `fix:`, `docs:`).

## Where to start

Issues labelled `good first issue`. If you want Cotter to support a policy
format or a simulator you use, open a "Support my setup" issue first so we
can agree on the shape before you write code.

## Reporting a number that looks wrong

This matters more than anything else in a statistics tool. Open a "Wrong
or surprising number" issue with the input file or command, what Cotter
printed, and what you expected.
