#!/usr/bin/env python3
"""Run the TicketTriage AI web app:  python scripts/serve.py [--port 8000]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tickettriage.server import main

if __name__ == "__main__":
    main()
