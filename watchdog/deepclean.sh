#!/bin/bash
set -eu

here=$(cd -- "$(dirname -- "$0")" && pwd -P)
cd "$here"
exec /usr/bin/timeout 45m /usr/bin/nice -n 15 /usr/bin/ionice -c 2 -n 7 \
    /usr/bin/python3 "$here/storage_watchdog.py" run "$@"
