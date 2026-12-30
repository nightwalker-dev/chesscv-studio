"""Delegate `python -m chesscv` to `backend.__main__.main`."""

from backend.__main__ import main

if __name__ == "__main__":
    main()
