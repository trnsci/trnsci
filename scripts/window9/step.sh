#!/usr/bin/env bash
# step.sh: run ONE device step on ONE logical NeuronCore under the window-9
# chip protocol. Both runbooks (gp_rerun.sh, soak.sh) launch every device
# step through this script and nothing else.
#
#   step.sh --core K --lane DIR --log FILE [options] -- CMD [ARGS...]
#
# The step runs as
#
#   flock -s -o ~/chip.lock flock -o ~/core<K>.lock guard.sh MARK ~/chip.want_x \
#     timeout -k 30 <S> env NEURON_RT_VISIBLE_CORES=<K> ...lane env... \
#     taskset -c <K+2>,<K+8> CMD ARGS...
#
# after waiting while ~/chip.want_x exists (an exclusive whole-chip request).
# guard.sh re-checks the flag once both locks are held, so a request made
# while this step queued for its core lock wins.
#
# CMD must be an executable file or a program on PATH. Shell functions,
# aliases and builtins are refused: `timeout` cannot run them (window 8 lost a
# block to rc=127 from exactly that).
#
# Options:
#   --core K          logical core (NEURON_RT_VISIBLE_CORES), required
#   --lnc 1|2         NEURON_LOGICAL_NC_CONFIG [2]. At LNC=1, K is a physical
#                     core and the core lock is core<K/2>.lock (its logical core)
#   --cpus LIST       taskset CPUs [K+2,K+8; required at LNC=1]
#   --timeout S       seconds, at most 1140 (19 min) [1140]
#   --lane DIR        private TMPDIR, HOME, NEFF / HLO / compile caches, required
#   --log FILE        stdout + stderr of the step, appended, required
#   --name NAME       step name for the logs [step]
#   --env VAR=VALUE   extra environment for CMD (repeatable)
#   --lock-home DIR   where chip.lock, core<k>.lock, chip.want_x live [$W9_LOCK_HOME or $HOME]
#   --lock-core J     override the core-lock index
#   --want-x MODE     wait (default): wait for the flag to clear;
#                     yield: exit 75 at once if it is set (the soak's mode)
#   --dry-run         print the command that would run, run nothing
#
# Exit status: CMD's (124 timeout, 137 killed after the grace period),
# 75 yielded to an exclusive request, 2 usage error.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
MAX_STEP_S=1140

CORE='' LNC=2 CPUS='' TIMEOUT=$MAX_STEP_S LANE='' LOG='' NAME=step
LOCK_HOME=${W9_LOCK_HOME:-$HOME} LOCK_CORE='' WANTX_MODE=wait DRY=0
EXTRA_ENV=()

die() {
	echo "step.sh: $*" >&2
	exit 2
}

while (($#)); do
	case $1 in
	--core) CORE=$2; shift 2 ;;
	--lnc) LNC=$2; shift 2 ;;
	--cpus) CPUS=$2; shift 2 ;;
	--timeout) TIMEOUT=$2; shift 2 ;;
	--lane) LANE=$2; shift 2 ;;
	--log) LOG=$2; shift 2 ;;
	--name) NAME=$2; shift 2 ;;
	--env) EXTRA_ENV+=("$2"); shift 2 ;;
	--lock-home) LOCK_HOME=$2; shift 2 ;;
	--lock-core) LOCK_CORE=$2; shift 2 ;;
	--want-x) WANTX_MODE=$2; shift 2 ;;
	--dry-run) DRY=1; shift ;;
	--) shift; break ;;
	-h | --help) sed -n '2,/^set -euo/p' "$0" | sed '$d'; exit 0 ;;
	*) die "unknown option $1 (the command goes after --)" ;;
	esac
done

(($# > 0)) || die "no command (put it after --)"
[[ $CORE =~ ^[0-9]+$ ]] || die "--core must be a core index, got '$CORE'"
[[ $LNC == 1 || $LNC == 2 ]] || die "--lnc must be 1 or 2"
[[ $TIMEOUT =~ ^[0-9]+$ ]] && ((TIMEOUT > 0)) || die "--timeout must be a positive integer"
((TIMEOUT <= MAX_STEP_S)) || die "--timeout $TIMEOUT exceeds the ${MAX_STEP_S} s (19 min) step limit"
[[ -n $LANE ]] || die "--lane is required"
[[ -n $LOG ]] || die "--log is required"
[[ $NAME =~ ^[A-Za-z0-9._-]+$ ]] || die "--name must match [A-Za-z0-9._-]+"
[[ $WANTX_MODE == wait || $WANTX_MODE == yield ]] || die "--want-x must be wait or yield"
if [[ $LNC == 2 ]]; then
	((CORE <= 3)) || die "trn2.3xlarge has logical cores 0-3 at LNC=2"
	CPUS=${CPUS:-$((CORE + 2)),$((CORE + 8))}
	LOCK_CORE=${LOCK_CORE:-$CORE}
else
	((CORE <= 7)) || die "trn2.3xlarge has physical cores 0-7 at LNC=1"
	[[ -n $CPUS ]] || die "--cpus is required at LNC=1 (the K+2,K+8 map is for LNC=2 logical cores)"
	LOCK_CORE=${LOCK_CORE:-$((CORE / 2))}
fi
[[ $CPUS =~ ^[0-9]+(,[0-9]+)*$ ]] || die "--cpus must be a comma list of CPU ids"
for kv in "${EXTRA_ENV[@]+"${EXTRA_ENV[@]}"}"; do
	[[ $kv =~ ^[A-Za-z_][A-Za-z0-9_]*= ]] || die "--env wants VAR=VALUE, got '$kv'"
done

# The window-8 guard: refuse anything `timeout` cannot exec.
cmd=$1
kind=$(type -t "$cmd" || true)
case $kind in
function | alias | keyword)
	die "'$cmd' is a shell $kind; timeout would fail with rc=127 (window 8). Use a wrapper script." ;;
builtin)
	type -P "$cmd" > /dev/null || die "'$cmd' is a shell builtin with no executable on PATH; timeout cannot run it" ;;
esac
missing=
if [[ $cmd == */* ]]; then
	[[ -f $cmd && -x $cmd ]] || missing="'$cmd' is not an executable file"
else
	type -P "$cmd" > /dev/null || missing="'$cmd' is not on PATH"
fi
if [[ -n $missing ]]; then
	((DRY)) || die "$missing"
	echo "step.sh: [dry-run] note: $missing (yet)" >&2
fi

WANTX=$LOCK_HOME/chip.want_x
# neuronx-cc and the neuron tools on PATH for the step (the venvs here have no
# activate step); commands are absolute paths, so this changes no interpreter.
DLAMI=${W9_DLAMI:-/opt/aws_neuronx_venv_torch_neuronx_2_14_0}
STEP_PATH=$DLAMI/bin:/opt/aws/neuron/bin:$PATH
MARK=$LANE/tmp/.guard-yield.$NAME.$$
TRACE=$LANE/tmp/nki-trace.$NAME.$$
ENVV=(
	"NEURON_RT_VISIBLE_CORES=$CORE"
	"NEURON_LOGICAL_NC_CONFIG=$LNC"
	"TMPDIR=$LANE/tmp"
	"HOME=$LANE/home"
	"XDG_CACHE_HOME=$LANE/home/.cache"
	"TORCH_NEURONX_NEFF_CACHE_DIR=$LANE/neff"
	"TORCH_NEURONX_HLO_CACHE_DIR=$LANE/hlo"
	"NEURON_COMPILE_CACHE_URL=$LANE/neuron-cc-cache"
	"NKI_TRACE_CACHE_URL=$TRACE"
	"OMP_NUM_THREADS=2"
	"MKL_NUM_THREADS=2"
	"OPENBLAS_NUM_THREADS=1"
	"PYTHONNOUSERSITE=1"
	"PATH=$STEP_PATH"
	"PYTHONDONTWRITEBYTECODE=1"
	"W9_LOCK_HOME=$LOCK_HOME"
	"W9_STEP=$NAME"
	"W9_LANE=$LANE"
	"${EXTRA_ENV[@]+"${EXTRA_ENV[@]}"}"
)
CHAIN=(
	flock -s -o "$LOCK_HOME/chip.lock"
	flock -o "$LOCK_HOME/core$LOCK_CORE.lock"
	"$HERE/guard.sh" "$MARK" "$WANTX"
	timeout -k 30 "$TIMEOUT"
	env "${ENVV[@]}"
	taskset -c "$CPUS"
	"$@"
)

if ((DRY)); then
	printf '[dry-run] step %s (core %s, LNC=%s, CPUs %s, timeout %ss, wait while %s exists; log %s)\n  ' \
		"$NAME" "$CORE" "$LNC" "$CPUS" "$TIMEOUT" "$WANTX" "$LOG"
	printf '%q ' "${CHAIN[@]}"
	printf '\n'
	exit 0
fi

mkdir -p "$LANE"/{tmp,home/.cache,neff,hlo,neuron-cc-cache} "$(dirname "$LOG")"
ts() { date -u +%FT%TZ; }
note() { printf '%s [%s core%s] %s\n' "$(ts)" "$NAME" "$CORE" "$*" | tee -a "$LOG" >&2; }
cleanup() { rm -rf "$TRACE" "$MARK"; }
trap cleanup EXIT

while :; do
	while [[ -e $WANTX ]]; do
		if [[ $WANTX_MODE == yield ]]; then
			note "chip.want_x is set: yielding (rc 75)"
			exit 75
		fi
		note "chip.want_x is set: waiting"
		sleep 15
	done
	rm -f "$MARK"
	note "launch: LNC=$LNC CPUs=$CPUS timeout=${TIMEOUT}s: $(printf '%q ' "$@")"
	t0=$(date +%s)
	rc=0
	"${CHAIN[@]}" >> "$LOG" 2>&1 < /dev/null 8>&- || rc=$?
	t1=$(date +%s)
	if ((rc == 75)) && [[ -e $MARK ]]; then
		rm -f "$MARK"
		if [[ $WANTX_MODE == yield ]]; then
			note "chip.want_x set while queued: yielded before running (rc 75)"
			exit 75
		fi
		note "chip.want_x set while queued: released the locks, waiting again"
		continue
	fi
	break
done
note "end: rc=$rc elapsed=$((t1 - t0))s"
printf '{"t0":%s,"t1":%s,"step":"%s","core":%s,"lnc":%s,"cpus":"%s","timeout_s":%s,"rc":%s,"log":"%s"}\n' \
	"$t0" "$t1" "$NAME" "$CORE" "$LNC" "$CPUS" "$TIMEOUT" "$rc" "$LOG" >> "$LANE/steps.jsonl"
exit "$rc"
