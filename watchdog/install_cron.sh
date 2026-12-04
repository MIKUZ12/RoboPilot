#!/bin/bash
set -eu

here=$(cd -- "$(dirname -- "$0")" && pwd -P)
root=$(cd -- "$here/../.." && pwd -P)
state="$root/.storage_watchdog"
mkdir -p "$state"

schedule=/etc/cron.d/jesse-storage-watchdog
tmp=$(mktemp /etc/cron.d/.jesse-storage-watchdog.XXXXXX)
{
    printf 'MAILTO=""\n'
    printf '17 * * * * root /bin/bash %s/deepclean.sh --apply >> %s/cron.log 2>&1\n' "$here" "$state"
} > "$tmp"
chmod 644 "$tmp"
mv -f -- "$tmp" "$schedule"
if ! pgrep -x cron >/dev/null; then
    /etc/init.d/cron start
fi
pgrep -x cron >/dev/null
printf 'Installed %s (hourly at minute 17).\n' "$schedule"
