set -eu
for name in "$@"; do
 while ! test -f processing_state/$name.exit; do sleep 10; done
 tail -6 processing_state/$name.log
 test "$(cat processing_state/$name.exit)" = 0 || exit 1
done
