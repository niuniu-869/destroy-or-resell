#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""一键复现：理论断言 → 实验套件 → 全部图表。约 3 分钟。"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

for script in ("theory.py", "experiments.py", "figures.py"):
    print(f"=== {script} ===")
    rc = subprocess.run([sys.executable, str(HERE / script)]).returncode
    if rc != 0:
        sys.exit(f"{script} failed (rc={rc})")
print("ALL DONE")
