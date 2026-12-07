"""支持 `python -m myfsd` 直接运行。"""

from myfsd.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
