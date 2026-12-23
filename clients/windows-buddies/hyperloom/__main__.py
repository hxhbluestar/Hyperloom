"""Dispatch to the Windows adapter rather than importing POSIX launchers."""

from hlwin.cli import main

raise SystemExit(main())
