#!/usr/bin/env python
"""Counter experiment entry point (see README.md): `python -m experiments.counter.run [autoregressive] ...`."""
import sys

from AIedes.train.counter_protocol import main

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "autoregressive":
        from AIedes.train.counter_autoregressive_experiment import main as autoregressive_main
        autoregressive_main(sys.argv[2:])
    else:
        main()
