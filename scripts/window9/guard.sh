#!/usr/bin/env bash
# guard.sh MARK WANT_X CMD [ARGS...]
#
# Exec wrapper that step.sh puts between the two flocks and `timeout`: once
# both locks are held, re-check the exclusive-request flag. If WANT_X exists,
# touch MARK and exit 75 without running CMD (step.sh then waits or yields);
# otherwise exec CMD. A real executable, so it is safe under flock/timeout.
set -euo pipefail
if (($# < 3)); then
	echo "usage: guard.sh MARK WANT_X CMD [ARGS...]" >&2
	exit 2
fi
mark=$1 wantx=$2
shift 2
if [[ -e $wantx ]]; then
	: > "$mark"
	exit 75
fi
exec "$@"
