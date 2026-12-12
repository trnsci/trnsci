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
#   --trace-cache M   the NKI trace cache (trnsci/trnsci#219) [fresh]
#                     fresh: NKI_ENABLE_TRACE_CACHE=0 and an empty per-step
#                       NKI_TRACE_CACHE_URL, removed at exit. Correctness runs
#                       (conformance, the determinism soak, -m neuron) use this,
#                       so every step traces its kernels anew (#104).
#                     persist: NKI_ENABLE_TRACE_CACHE=1 and the lane-private
#                       LANE/trace-cache/sdk<W9_SDK>-nki<nki version>/, kept
#                       across steps and windows. Timing runs use this; each
#                       window also runs a fresh control row for the bitwise
#                       check and the cold number. Needs W9_SDK (e.g. 2.34); the
#                       nki version is read from the DLAMI interpreter, and a
#                       directory stamped with other nki / neuronx-cc versions is
#                       refused (a new SDK or NKI starts an empty directory).
#                       Archive LANE/trace-cache with the NEFF caches: its keys
#                       include the kernels' install paths, so it only hits for
#                       the same paths.
#   --dry-run         print the command that would run, run nothing
#
# Exit status: CMD's (124 timeout, 137 killed after the grace period),
# 75 yielded to an exclusive request, 2 usage error.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
MAX_STEP_S=1140

CORE='' LNC=2 CPUS='' TIMEOUT=$MAX_STEP_S LANE='' LOG='' NAME=step
LOCK_HOME=${W9_LOCK_HOME:-$HOME} LOCK_CORE='' WANTX_MODE=wait DRY=0 TRACE_MODE=fresh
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
	--trace-cache) TRACE_MODE=$2; shift 2 ;;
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
[[ $TRACE_MODE == fresh || $TRACE_MODE == persist ]] || die "--trace-cache must be fresh or persist"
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
	case $kv in
	NKI_ENABLE_TRACE_CACHE=* | NKI_TRACE_CACHE_URL=*)
		die "set the NKI trace cache with --trace-cache fresh|persist, not --env ${kv%%=*}" ;;
	esac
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
# _2_14_0 on SDK 2.33, _2_14_3_1 on SDK 2.34; default: the newest present.
DLAMI=${W9_DLAMI:-$({ ls -d /opt/aws_neuronx_venv_torch_neuronx_2_14* 2> /dev/null || true; } | sort -V | tail -1)}
DLAMI=${DLAMI:-/opt/aws_neuronx_venv_torch_neuronx_2_14_3_1}
STEP_PATH=$DLAMI/bin:/opt/aws/neuron/bin:$PATH
MARK=$LANE/tmp/.guard-yield.$NAME.$$
# The NKI trace cache (#219): fresh per step for correctness runs, a persistent
# lane-private directory per SDK and NKI version for timing runs.
TRACE_STAMP=''
if [[ $TRACE_MODE == fresh ]]; then
	TRACE=$LANE/tmp/nki-trace.$NAME.$$
	TRACE_ON=0
else
	[[ ${W9_SDK:-} =~ ^[0-9]+\.[0-9]+(\.[0-9]+)?$ ]] \
		|| die "--trace-cache persist needs W9_SDK set to the Neuron SDK version (e.g. 2.34), got '${W9_SDK:-}'"
	TRACE_ON=1
	if vers=$("$DLAMI/bin/python" -I -c 'import importlib.metadata as m; print(m.version("nki"), m.version("neuronx-cc"))' 2> /dev/null); then
		read -r nki_v ncc_v <<< "$vers"
		TRACE=$LANE/trace-cache/sdk$W9_SDK-nki$nki_v
		TRACE_STAMP="nki=$nki_v neuronx-cc=$ncc_v sdk=$W9_SDK dlami=$DLAMI"
	elif ((DRY)); then
		TRACE=$LANE/trace-cache/sdk$W9_SDK-nki_
		echo "step.sh: [dry-run] note: the nki version in the trace-cache path (nki_) is read from $DLAMI/bin/python at run time" >&2
	else
		die "--trace-cache persist: cannot read the nki / neuronx-cc versions from $DLAMI/bin/python"
	fi
fi
ENVV=(
	"NEURON_RT_VISIBLE_CORES=$CORE"
	"NEURON_LOGICAL_NC_CONFIG=$LNC"
	"TMPDIR=$LANE/tmp"
	"HOME=$LANE/home"
	"XDG_CACHE_HOME=$LANE/home/.cache"
	"TORCH_NEURONX_NEFF_CACHE_DIR=$LANE/neff"
	"TORCH_NEURONX_HLO_CACHE_DIR=$LANE/hlo"
	"NEURON_COMPILE_CACHE_URL=$LANE/neuron-cc-cache"
	"NKI_ENABLE_TRACE_CACHE=$TRACE_ON"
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
	printf '[dry-run] step %s (core %s, LNC=%s, CPUs %s, timeout %ss, trace cache %s, wait while %s exists; log %s)\n  ' \
		"$NAME" "$CORE" "$LNC" "$CPUS" "$TIMEOUT" "$TRACE_MODE" "$WANTX" "$LOG"
	printf '%q ' "${CHAIN[@]}"
	printf '\n'
	exit 0
fi

mkdir -p "$LANE"/{tmp,home/.cache,neff,hlo,neuron-cc-cache} "$(dirname "$LOG")"
ts() { date -u +%FT%TZ; }
note() { printf '%s [%s core%s] %s\n' "$(ts)" "$NAME" "$CORE" "$*" | tee -a "$LOG" >&2; }
if ((TRACE_ON)); then
	# A persistent trace cache holds one SDK / NKI / compiler version only.
	mkdir -p "$TRACE"
	if [[ -s $TRACE/VERSIONS ]]; then
		[[ $(< "$TRACE/VERSIONS") == "$TRACE_STAMP" ]] \
			|| die "$TRACE was made for '$(< "$TRACE/VERSIONS")', this step runs '$TRACE_STAMP': start a new directory"
	else
		printf '%s\n' "$TRACE_STAMP" > "$TRACE/VERSIONS"
	fi
	cleanup() { rm -f "$MARK"; }
else
	cleanup() { rm -rf "$TRACE" "$MARK"; }
fi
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
	note "launch: LNC=$LNC CPUs=$CPUS timeout=${TIMEOUT}s trace-cache=$TRACE_MODE${TRACE_STAMP:+ ($TRACE)}: $(printf '%q ' "$@")"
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
printf '{"t0":%s,"t1":%s,"step":"%s","core":%s,"lnc":%s,"cpus":"%s","timeout_s":%s,"trace_cache":"%s","rc":%s,"log":"%s"}\n' \
	"$t0" "$t1" "$NAME" "$CORE" "$LNC" "$CPUS" "$TIMEOUT" "$TRACE_MODE" "$rc" "$LOG" >> "$LANE/steps.jsonl"
exit "$rc"
