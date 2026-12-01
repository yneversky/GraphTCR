#!/usr/bin/env python
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from graphtcr.config import parse_config_arg
from graphtcr.data import load_graph_from_config
from graphtcr.evaluation import evaluate
from graphtcr.training import load_rectifier, load_victim
from graphtcr.utils import get_device, set_seed


def main() -> None:
    cfg = parse_config_arg("Evaluate GraphTCR at test time.")
    set_seed(int(cfg.seed))
    device = get_device(str(cfg.device))
    data = load_graph_from_config(cfg).to(device)
    victim = load_victim(cfg, data, device)
    rectifier = load_rectifier(cfg, data, device)
    evaluate(cfg, data, victim, rectifier, device)


if __name__ == "__main__":
    main()
