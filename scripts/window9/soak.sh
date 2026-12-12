#!/usr/bin/env bash
# soak.sh: window-9 determinism soak, the filler for idle cores.
#
# For each library (trnblas 0.15.0, trnfft 0.30.0, trnrand 0.15.0, trnsolver
# 0.24.0, trnsparse 0.18.0, trntensor 0.27.0, pip-installed in a private venv
# layered on the DLAMI venv), repeatedly run its device-determinism / digest
# tests, record the digests of every run (append-only JSONL) and flag any that
# differs between runs (soak_summary.py).
#
#   soak.sh [--dry-run] setup
#   soak.sh [--dry-run] run --core K [--lnc 2] [--cpus A,B] [--timeout S]
#                           [--libs trnblas,trnfft,...] [--max-cycles N]
#                           [--until 2026-11-29T20:00Z] [--on-want-x pause|exit] [--keep]
#   soak.sh stop [--core K]      stop file: every lane, or core K's lanes
#   soak.sh resume [--core K]    remove that stop file (then launch run again)
#   soak.sh status | summary | items
#
# Each unit (soak_run.py list) is one device step through step.sh: <= 19 min on
# one logical core, under the chip protocol, with --want-x yield. Before each
# unit the loop checks
#   - the stop files $W9_ROOT/soak/STOP and STOP.c<K>: exit 0 (stopped cleanly);
#   - ~/chip.want_x: --on-want-x pause (default) sleeps with no device work
#     until the flag clears, then carries on; exit leaves at once.
# A unit that yields to a want_x raised while it queued is retried, not skipped.
# Every unit traces its kernels anew (--trace-cache fresh): the soak is a
# correctness run, so it keeps NKI_ENABLE_TRACE_CACHE=0 (trnsci/trnsci#219).
# The position (cycle, next unit) is kept per lane, so a later `run` resumes
# where the last one stopped.
#
# LNC: --lnc 1 runs a lane at LNC=1 (K is then a physical core; --cpus is
# required). Mixing LNC=1 and LNC=2 processes on one chip is for a whole-chip
# block only; outside one, keep every lane at LNC=2.
#
# Output: $W9_ROOT/soak/results/digests.jsonl (all lanes, one line per unit
# run, flock-appended); per-unit logs in the lane's logs/.
#
# Environment: W9_ROOT [~/w9]  W9_DLAMI [the newest /opt/aws_neuronx_venv_torch_neuronx_2_14*]
#   W9_LOCK_HOME [~]  SOAK_PIP_INDEX (an extra pip --index-url, optional)
#   W9_SOAK_PINS ("trnblas=0.18.0,trnfft=0.32.0,...": other release pins, optional)
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=common.sh
source "$HERE/common.sh"

S=$W9_ROOT/soak
VENV=$S/venv PY=$S/venv/bin/python SRC=$S/src RES=$S/results
JSONL=$RES/digests.jsonl
RUNPY=$HERE/soak_run.py
LIBS_ALL="trnblas trnfft trnrand trnsolver trnsparse trntensor"
declare_versions() {
	# W9_SOAK_PINS="trnblas=0.18.0,trnfft=0.32.0,..." overrides the pins below.
	local kv
	for kv in ${W9_SOAK_PINS//,/ }; do
		[[ ${kv%%=*} == "$1" ]] && { echo "${kv#*=}"; return 0; }
	done
	case $1 in
	trnblas) echo 0.15.0 ;; trnfft) echo 0.30.0 ;; trnrand) echo 0.15.0 ;;
	trnsolver) echo 0.24.0 ;; trnsparse) echo 0.18.0 ;; trntensor) echo 0.27.0 ;;
	*) return 1 ;;
	esac
}

usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d'; }

list_units() { # "lib item" lines (host only)
	if [[ -x $PY ]]; then "$PY" -P "$RUNPY" list --libs "$LIBS"; else python3 "$RUNPY" list --libs "$LIBS"; fi
}

cmd_setup() {
	w9_instance_lock "$S/setup.lock"
	((W9_DRY)) || mkdir -p "$SRC" "$RES"
	if ((W9_DRY)); then w9_layer_venv "$VENV"; else w9_layer_venv "$VENV" > /dev/null; fi
	local pins=() lib v
	for lib in $LIBS_ALL; do
		v=$(declare_versions "$lib")
		pins+=("$lib==$v")
	done
	local pipidx=()
	[[ -n ${SOAK_PIP_INDEX:-} ]] && pipidx=(--index-url "$SOAK_PIP_INDEX")
	# pip comes from the DLAMI site-packages (the venv has none); --ignore-installed
	# because the DLAMI copies are visible and would otherwise "satisfy" the pins.
	w9_host "$PY" -m pip install -q --no-deps --ignore-installed "${pipidx[@]+"${pipidx[@]}"}" "${pins[@]}"
	if ((W9_DRY)) || ! "$PY" -P -c 'import pytest, sys; sys.exit(int(pytest.__version__.split(".")[0]) >= 9)' 2> /dev/null; then
		w9_host "$PY" -m pip install -q --ignore-installed "${pipidx[@]+"${pipidx[@]}"}" 'pytest>=7,<9'
	fi
	for lib in $LIBS_ALL; do
		v=$(declare_versions "$lib")
		if ((W9_DRY)); then
			echo "[dry-run] host: git clone --depth 1 --branch v$v https://github.com/trnsci/$lib.git $SRC/$lib; rm -rf $SRC/$lib/$lib (tests import the wheel)"
			continue
		fi
		if [[ ! -d $SRC/$lib/tests ]]; then
			rm -rf "${SRC:?}/$lib"
			git -c advice.detachedHead=false clone -q --depth 1 --branch "v$v" "https://github.com/trnsci/$lib.git" "$SRC/$lib"
		fi
		rm -rf "${SRC:?}/$lib/$lib" # the package source: the tests must import the wheel
	done
	((W9_DRY)) && return 0
	verify_install | tee "$RES/setup.json"
	w9_log "setup done; next: soak.sh run --core K"
}

verify_install() { # host only: versions and where each package resolves (no imports:
	# importing could reach the Neuron runtime outside a lane's core pin)
	"$PY" -P - "$VENV" << 'EOF'
import importlib.util, json, sys
from importlib import metadata
venv = sys.argv[1]
pins = {"trnblas": "0.15.0", "trnfft": "0.30.0", "trnrand": "0.15.0",
        "trnsolver": "0.24.0", "trnsparse": "0.18.0", "trntensor": "0.27.0"}
import os
pins.update(kv.split("=", 1) for kv in os.environ.get("W9_SOAK_PINS", "").split(",") if "=" in kv)
rec, bad = {}, []
for lib, v in pins.items():
    origin = importlib.util.find_spec(lib).origin
    got = metadata.version(lib)
    rec[lib] = {"version": got, "file": origin}
    if got != v or not origin.startswith(venv):
        bad.append(lib)
rec["pytest"], rec["torch"] = metadata.version("pytest"), metadata.version("torch")
print(json.dumps(rec, indent=1))
if bad:
    sys.exit(f"not the pinned wheel from {venv}: {bad}")
EOF
}

stopped() { # -> 0 if a stop file is present (prints which)
	local f
	for f in "$S/STOP" "$S/STOP.c$W9_CORE"; do
		if [[ -e $f ]]; then
			w9_log "stop file $f present: stopping cleanly"
			return 0
		fi
	done
	return 1
}

# Returns 0 to go on, 1 to leave the loop.
gate() {
	stopped && return 1
	if [[ -e $W9_LOCK_HOME/chip.want_x ]]; then
		if [[ $ON_WANTX == exit ]]; then
			w9_log "chip.want_x present: leaving (--on-want-x exit); rerun to resume"
			return 1
		fi
		w9_log "chip.want_x present: paused (no device work) until it clears"
		while [[ -e $W9_LOCK_HOME/chip.want_x ]]; do
			stopped && return 1
			sleep 20
		done
		w9_log "chip.want_x cleared: resuming"
	fi
	if [[ -n $UNTIL_S ]] && (($(date -u +%s) >= UNTIL_S)); then
		w9_log "--until reached: stopping cleanly"
		return 1
	fi
	return 0
}

cmd_run() {
	[[ -n $W9_CORE ]] || w9_die "run needs --core K"
	[[ $ON_WANTX == pause || $ON_WANTX == exit ]] || w9_die "--on-want-x must be pause or exit"
	LANE=$S/lane-c$W9_CORE-lnc$W9_LNC
	local lane_id=c$W9_CORE-lnc$W9_LNC
	if ((!W9_DRY)); then
		[[ -x $PY && -d $SRC ]] || w9_die "run soak.sh setup first"
		mkdir -p "$LANE/logs" "$LANE/runs" "$RES"
		verify_install > "$LANE/verify.json" || w9_die "install check failed (see $LANE/verify.json)"
	fi
	w9_instance_lock "$LANE/instance.lock"
	local units=() line
	while IFS= read -r line; do units+=("$line"); done < <(list_units)
	((${#units[@]})) || w9_die "no units for --libs '$LIBS'"
	local cycle=1 idx=0
	if [[ -s $LANE/position ]]; then read -r cycle idx < "$LANE/position"; fi
	((idx < ${#units[@]})) || { cycle=$((cycle + 1)); idx=0; }
	local budget=$((W9_TIMEOUT - 60))
	local keep=()
	((KEEP)) && keep=(--keep)
	if ((W9_DRY)); then
		echo "[dry-run] lane $LANE: ${#units[@]} units per cycle, from cycle $cycle unit $idx; one cycle shown"
	fi
	while :; do
		if ((!W9_DRY)) && ! gate; then break; fi
		local lib item run_id rc=0
		read -r lib item <<< "${units[$idx]}"
		run_id=$lane_id-$(date -u +%Y%m%dT%H%M%SZ)-$cycle-$idx
		w9_step "soak-$lib-$item" "$LANE" "$LANE/logs/$run_id.log" --want-x yield --trace-cache fresh -- \
			"$PY" -P "$RUNPY" run --lib "$lib" --item "$item" --run-id "$run_id" --cycle "$cycle" \
			--lane "$lane_id" --core "$W9_CORE" --lnc "$W9_LNC" --jsonl "$JSONL" --src "$SRC" \
			--work "$LANE/runs/$run_id" --budget-s "$budget" "${keep[@]+"${keep[@]}"}" || rc=$?
		if ((!W9_DRY)); then
			if ((rc == 75)); then
				continue # yielded before running: same unit after the gate
			fi
			if ((rc != 0)) && ! grep -qF "\"run\": \"$run_id\"" "$JSONL" 2> /dev/null; then
				# Ended from outside (timeout 124, kill 137) or crashed before its record.
				local st=rc$rc
				((rc == 124 || rc == 137)) && st='timeout'
				"$PY" -P "$RUNPY" record-failure --lib "$lib" --item "$item" --run-id "$run_id" \
					--cycle "$cycle" --lane "$lane_id" --core "$W9_CORE" --lnc "$W9_LNC" \
					--jsonl "$JSONL" --status "$st" --rc "$rc" || true
			fi
		fi
		idx=$((idx + 1))
		if ((idx >= ${#units[@]})); then
			((W9_DRY)) && break
			w9_log "cycle $cycle done"
			if ((MAX_CYCLES > 0 && cycle >= MAX_CYCLES)); then
				echo "$((cycle + 1)) 0" > "$LANE/position"
				w9_log "--max-cycles $MAX_CYCLES reached"
				break
			fi
			cycle=$((cycle + 1))
			idx=0
		fi
		((W9_DRY)) || echo "$cycle $idx" > "$LANE/position"
	done
	((W9_DRY)) || "$PY" -P "$HERE/soak_summary.py" --jsonl "$JSONL" --brief || true
}

cmd_stop() {
	local f=$S/STOP
	[[ -n $W9_CORE ]] && f=$S/STOP.c$W9_CORE
	w9_host mkdir -p "$S"
	w9_host touch "$f"
	echo "touched $f; lanes stop before their next unit (a running unit finishes, <= 19 min)"
}

cmd_resume() {
	local f=$S/STOP
	[[ -n $W9_CORE ]] && f=$S/STOP.c$W9_CORE
	w9_host rm -f "$f"
	echo "removed $f; launch soak.sh run --core K again to resume"
}

cmd_status() {
	local p
	for p in "$S"/lane-*/position; do
		[[ -e $p ]] || continue
		echo "$(basename "$(dirname "$p")"): next cycle/unit $(cat "$p")"
	done
	ls "$S"/STOP* 2> /dev/null || true
	[[ -e $JSONL ]] && echo "$(wc -l < "$JSONL") records in $JSONL"
}

LIBS=${LIBS_ALL// /,} MAX_CYCLES=0 ON_WANTX=pause UNTIL_S='' KEEP=0
w9_parse_protocol "$@"
set -- "${W9_REST[@]+"${W9_REST[@]}"}"
CMD=${1:-}
(($#)) && shift
while (($#)); do
	case $1 in
	--libs) LIBS=$2; shift 2 ;;
	--max-cycles) MAX_CYCLES=$2; shift 2 ;;
	--on-want-x) ON_WANTX=$2; shift 2 ;;
	--until) UNTIL_S=$(date -u -d "$2" +%s) || w9_die "bad --until $2"; shift 2 ;;
	--keep) KEEP=1; shift ;;
	*) w9_die "unknown argument $1" ;;
	esac
done
case $CMD in
setup) cmd_setup ;;
run) cmd_run ;;
stop) cmd_stop ;;
resume) cmd_resume ;;
status) cmd_status ;;
summary) "$PY" -P "$HERE/soak_summary.py" --jsonl "$JSONL" ;;
items) list_units ;;
-h | --help | help | "") usage ;;
*) w9_die "unknown command $CMD (setup|run|stop|resume|status|summary|items)" ;;
esac
