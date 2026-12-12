#!/usr/bin/env bash
# gp_rerun.sh: window-9 GP million-point re-run (trnsci/trnsci#173; exemplar: GP).
#
# Does ff block-CG get within 5% of pairwise once trnsolver's _ff_cols uses
# trnblas's column-batched dot_cols / nrm2_cols (trnblas#142 / #145)? Window 8:
# conv, n = 1e5, R = 33, 20 iterations: pairwise 319.5, ff 365.2 ms / iteration
# (trnsolver#153, comment 7206304015). Target: ff <= 1.05 x pairwise.
#
#   gp_rerun.sh [--dry-run] setup
#   gp_rerun.sh [--dry-run] run --core K [--cpus A,B] [--lnc 2] [--timeout S]
#                               [--only S1,S2] [--from S] [--force] [--skip-big]
#   gp_rerun.sh status | summary | steps
#   gp_rerun.sh [--dry-run] clean    after the window: remove the L caches (about 11.5 GB)
#
# setup (host only, no device): fresh clones under $W9_ROOT/gp/src of
#   trnsolver  feat-169-reduction-ff at $TRNSOLVER_REF [e6e086e], plus the box-only
#              patch trnsolver-ff-cols-dot_cols.patch (never committed to trnsolver)
#   trnblas    feat-142-dot-cols at $TRNBLAS_REF [origin/feat-142-dot-cols]
#   trnsparse  $TRNSPARSE_REF [v0.18.0, the release; "origin/main" for main]
# and a private venv on the DLAMI interpreter whose 00_w9_src.pth puts the three
# trees first and whose zz_dlami.pth adds the DLAMI site-packages after them.
#
# run: the steps below, in order, each one step.sh call (<= 19 min, one logical
# core, the chip protocol). A step that finished with rc 0 is skipped on the
# next run (resume); --force reruns. Results: $W9_ROOT/gp/out/<step>.{log,json}.
#
#   red-1e5              reduction cost per iteration + dot_cols-vs-loop bits, n = 1e5
#   prep-1e5             build + cache the rank-1024 L, time one apply, plan iterations
#   conv-1e5-pairwise    bench_gp_precond.py conv, 20 iterations, --warm
#   conv-1e5-ff-loop     the same, reduction ff, TRNSOLVER_FF_COLS=loop (old path)
#   conv-1e5-ff-dotcols  the same, reduction ff, dot_cols / nrm2_cols (new path)
#   conv-1e5-ff-dotcols-tc0  the control row: conv-1e5-ff-dotcols with the NKI
#                        trace cache off (fresh); its sha_X must equal the
#                        cached row's, and its step time is the cold number
#   red-2p18, prep-2p18  n = 2^18: reductions; build + cache L, plan the iterations
#   conv-2p18-pairwise, conv-2p18-ff-dotcols
#   red-2p20, prep-2p20  n = 2^20 (L is 8.6 GB in fp64; the cache is on disk)
#   conv-2p20-pairwise, conv-2p20-ff-dotcols
#
# prep-* plans the conv steps at that n: 20 iterations if they fit the step
# budget (1080 s of the 1140), else fewer ("chunked": the plan says so, and the
# ms / iteration comparison stays like for like because both modes get the same
# count); --warm only if two solves fit. --skip-big leaves out the 2^20 steps.
#
# Trace cache (trnsci/trnsci#219): these are timing runs, so every step but the
# control row runs with step.sh --trace-cache persist (the lane-private
# $W9_ROOT/gp/lane-c<K>/trace-cache/sdk<W9_SDK>-nki<version>/; archive it with
# the lane's NEFF caches). The control row runs fresh, as correctness runs do.
#
# Environment: W9_ROOT [~/w9]  W9_DLAMI [the newest /opt/aws_neuronx_venv_torch_neuronx_2_14*]
#   W9_LOCK_HOME [~]  TRNSOLVER_REF  TRNBLAS_REF  TRNSPARSE_REF  GP_ITERS [20]  GP_RANK [1024]
#   W9_SDK (the Neuron SDK version, e.g. 2.34; required by run on the device)
#   GP_TRACE_CACHE [persist on the device, fresh for GP_DEVICE=cpu]
#   GP_DEVICE [neuron]; GP_DEVICE=cpu with GP_N_1e5 / GP_N_2p18 / GP_N_2p20 set small
#   rehearses the whole orchestration on the host (pytorch backends)
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=common.sh
source "$HERE/common.sh"

G=$W9_ROOT/gp
SRC=$G/src OUT=$G/out CACHE=$G/cache VENV=$G/venv
PY=$VENV/bin/python
PATCH=$HERE/trnsolver-ff-cols-dot_cols.patch
TRNSOLVER_REF=${TRNSOLVER_REF:-e6e086e}
TRNSOLVER_BRANCH=feat-169-reduction-ff
TRNBLAS_REF=${TRNBLAS_REF:-origin/feat-142-dot-cols}
TRNBLAS_BRANCH=feat-142-dot-cols
TRNSPARSE_REF=${TRNSPARSE_REF:-v0.18.0}
GP_ITERS=${GP_ITERS:-20}
GP_RANK=${GP_RANK:-1024}
GP_DEVICE=${GP_DEVICE:-neuron}
CPUFLAG=()
case $GP_DEVICE in
neuron) GP_TRACE_CACHE=${GP_TRACE_CACHE:-persist} ;;
cpu) CPUFLAG=(--cpu) GP_TRACE_CACHE=${GP_TRACE_CACHE:-fresh} ;;
*) w9_die "GP_DEVICE must be neuron or cpu" ;;
esac
[[ $GP_TRACE_CACHE == persist || $GP_TRACE_CACHE == fresh ]] || w9_die "GP_TRACE_CACHE must be persist or fresh"
TC=(--trace-cache "$GP_TRACE_CACHE")
BENCH=$SRC/trnsolver/scripts/bench_gp_precond.py
GPW=$HERE/gp_w9.py

STEPS=(
	red-1e5 prep-1e5 conv-1e5-pairwise conv-1e5-ff-loop conv-1e5-ff-dotcols conv-1e5-ff-dotcols-tc0
	red-2p18 prep-2p18 conv-2p18-pairwise conv-2p18-ff-dotcols
	red-2p20 prep-2p20 conv-2p20-pairwise conv-2p20-ff-dotcols
)

usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d'; }

# ---- setup -----------------------------------------------------------------

clone_at() { # name ref [branch-to-fetch]
	local name=$1 ref=$2 branch=${3:-} d=$SRC/$1
	if [[ ! -d $d/.git ]]; then
		w9_host git clone -q "https://github.com/trnsci/$name.git" "$d"
	fi
	if [[ -n $branch ]]; then w9_host git -C "$d" fetch -q origin "$branch"; fi
	w9_host git -C "$d" fetch -q --tags origin
	w9_host git -C "$d" checkout -q --detach "$ref"
}

cmd_setup() {
	((W9_DRY)) || mkdir -p "$SRC" "$OUT" "$CACHE"
	clone_at trnsolver "$TRNSOLVER_REF" "$TRNSOLVER_BRANCH"
	clone_at trnblas "$TRNBLAS_REF" "$TRNBLAS_BRANCH"
	clone_at trnsparse "$TRNSPARSE_REF"
	local ts=$SRC/trnsolver
	if ((W9_DRY)); then
		w9_host git -C "$ts" apply "$PATCH"
	else
		local head
		head=$(git -C "$ts" ls-remote origin "refs/heads/$TRNSOLVER_BRANCH" | cut -c1-7)
		[[ $head == "${TRNSOLVER_REF:0:7}" ]] \
			|| w9_log "note: $TRNSOLVER_BRANCH head is now $head; using pinned $TRNSOLVER_REF (set TRNSOLVER_REF to change)"
		if git -C "$ts" apply --reverse --check "$PATCH" 2> /dev/null; then
			w9_log "patch already applied"
		else
			git -C "$ts" apply --check "$PATCH" || w9_die "patch does not apply to trnsolver $TRNSOLVER_REF"
			git -C "$ts" apply "$PATCH"
		fi
	fi
	w9_layer_venv "$VENV" > /dev/null
	if ((W9_DRY)); then
		echo "[dry-run] host: write 00_w9_src.pth -> $SRC/trnsolver $SRC/trnblas $SRC/trnsparse; verify imports"
		return 0
	fi
	local site
	site=$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
	printf '%s\n' "$SRC/trnsolver" "$SRC/trnblas" "$SRC/trnsparse" > "$site/00_w9_src.pth"
	# Host-only check, without importing the packages (an import could reach the
	# Neuron runtime outside a lane's core pin): where each one resolves, its
	# git sha, and that the patch and dot_cols are there.
	"$PY" -P - "$SRC" << 'EOF' | tee "$OUT/setup.json"
import importlib.util, json, os, subprocess, sys
src = sys.argv[1]
rec = {"python": sys.version.split()[0], "torch": os.path.dirname(importlib.util.find_spec("torch").origin)}
for name in ("trnblas", "trnsolver", "trnsparse"):
    path = os.path.dirname(os.path.dirname(importlib.util.find_spec(name).origin))
    assert path.startswith(src), f"{name} resolves to {path}, not {src}"
    git = lambda *a: subprocess.run(["git", "-C", path, *a], capture_output=True, text=True).stdout
    rec[name] = {"path": path, "sha": git("rev-parse", "HEAD").strip(),
                 "modified": [d for d in git("status", "--porcelain").split() if d.endswith(".py")]}
fp64 = open(os.path.join(rec["trnblas"]["path"], "trnblas", "fp64.py")).read()
assert "def dot_cols(" in fp64 and "def nrm2_cols(" in fp64, "trnblas has no dot_cols (not feat-142-dot-cols?)"
block = open(os.path.join(rec["trnsolver"]["path"], "trnsolver", "block.py")).read()
assert "def _ff_cols_loop(" in block, "trnsolver patch not applied"
print(json.dumps(rec, indent=1))
EOF
	w9_log "setup done; next: gp_rerun.sh run --core K"
}

# ---- run -------------------------------------------------------------------

want_step() { # name -> 0 if selected
	local s=$1
	if [[ -n $ONLY ]]; then [[ ",$ONLY," == *",$s,"* ]]; return; fi
	if [[ -n $FROM ]]; then
		[[ $s == "$FROM" ]] && FROM_HIT=1
		((FROM_HIT)) || return 1
	fi
	if ((SKIP_BIG)) && [[ $s == *-2p20* ]]; then return 1; fi
	return 0
}

plan_get() { # n key -> value from prep-<n>.json
	local f=$OUT/prep-$1.json
	if [[ ! -s $f ]]; then
		if ((W9_DRY)); then
			case $2 in iters) echo "$GP_ITERS" ;; warm) echo True ;; feasible) echo True ;; esac
			return 0
		fi
		w9_die "no $f (run prep-$1 first)"
	fi
	"$PY" -P -c 'import json,sys; print(json.loads(open(sys.argv[1]).read().splitlines()[-1])[sys.argv[2]])' "$f" "$2"
}

run_step() { # name [step.sh options --] cmd...
	local name=$1
	shift
	want_step "$name" || return 0
	if [[ -e $OUT/$name.done ]] && ((!FORCE)); then
		w9_log "$name: done earlier, skipping (--force to rerun)"
		return 0
	fi
	local rc=0
	w9_step "$name" "$LANE" "$OUT/$name.log" "$@" || rc=$?
	if ((W9_DRY)); then return 0; fi
	if ((rc == 0)); then
		date -u +%FT%TZ > "$OUT/$name.done"
	else
		w9_log "$name: rc=$rc (log $OUT/$name.log); continuing with the next step"
		FAILED+=("$name:$rc")
	fi
}

CONV=()
conv_cmd() { # n tag iters warm(True/False) reduction variant -> CONV (the bench command line)
	local n=$1 tag=$2 it=$3 warm=$4 red=$5 var=$6
	CONV=("$PY" -P "$BENCH" conv --n "$n" --applies projected --reductions "$red" --maxiter "$it"
		--rank "$GP_RANK" --threads 2 --L-cache "$CACHE/L_$tag.pt" --save-dir "$OUT/X-$tag-$var"
		"${CPUFLAG[@]+"${CPUFLAG[@]}"}")
	if [[ $warm == True ]]; then CONV+=(--warm); fi
}

n_of() { # tag -> n (GP_N_<tag> overrides, for a GP_DEVICE=cpu rehearsal)
	case $1 in
	1e5) echo "${GP_N_1e5:-100000}" ;;
	2p18) echo "${GP_N_2p18:-262144}" ;;
	2p20) echo "${GP_N_2p20:-1048576}" ;;
	esac
}

cmd_run() {
	[[ -n $W9_CORE ]] || w9_die "run needs --core K"
	if [[ $GP_TRACE_CACHE == persist && -z ${W9_SDK:-} ]]; then
		w9_die "run needs W9_SDK (the Neuron SDK version, e.g. 2.34) for the persistent trace cache (#219)"
	fi
	LANE=$G/lane-c$W9_CORE
	if ((!W9_DRY)); then
		[[ -x $PY && -d $SRC/trnsolver ]] || w9_die "run setup first"
		mkdir -p "$OUT" "$CACHE"
	fi
	w9_instance_lock "$G/instance.lock"
	FAILED=()
	local tag n it warm v
	for tag in 1e5 2p18 2p20; do
		n=$(n_of "$tag")
		run_step "red-$tag" "${TC[@]}" -- "$PY" -P "$GPW" reductions --n "$n" --R 33 --reps 10 \
			--json "$OUT/red-$tag.json" "${CPUFLAG[@]+"${CPUFLAG[@]}"}"
		run_step "prep-$tag" "${TC[@]}" -- "$PY" -P "$GPW" prep --bench "$BENCH" --n "$n" --L-cache "$CACHE/L_$tag.pt" \
			--rank "$GP_RANK" --red-json "$OUT/red-$tag.json" --iters "$GP_ITERS" --json "$OUT/prep-$tag.json" \
			"${CPUFLAG[@]+"${CPUFLAG[@]}"}"
		local variants=(pairwise ff-dotcols)
		[[ $tag == 1e5 ]] && variants=(pairwise ff-loop ff-dotcols ff-dotcols-tc0)
		local any=0
		for v in "${variants[@]}"; do want_step "conv-$tag-$v" && any=1; done
		((any)) || continue
		if [[ ! -s $OUT/prep-$tag.json ]] && ((!W9_DRY)); then
			w9_log "conv-$tag-*: no prep-$tag.json (prep failed?); skipping n=$n"
			continue
		fi
		if [[ $(plan_get "$tag" feasible) != True ]]; then
			w9_log "conv-$tag-*: prep says fewer than 5 iterations fit 19 min; skipping n=$n"
			continue
		fi
		it=$(plan_get "$tag" iters)
		warm=$(plan_get "$tag" warm)
		if ((W9_DRY)) && [[ ! -s $OUT/prep-$tag.json ]]; then
			w9_log "n=$n: iterations and --warm come from prep-$tag.json at run time (shown: $it, $warm)"
		else
			w9_log "n=$n: $it iterations per conv step, warm=$warm (prep-$tag plan)"
		fi
		for v in "${variants[@]}"; do
			case $v in
			pairwise) conv_cmd "$n" "$tag" "$it" "$warm" pairwise "$v"; run_step "conv-$tag-$v" "${TC[@]}" -- "${CONV[@]}" ;;
			ff-loop) conv_cmd "$n" "$tag" "$it" "$warm" ff "$v"; run_step "conv-$tag-$v" "${TC[@]}" --env TRNSOLVER_FF_COLS=loop -- "${CONV[@]}" ;;
			ff-dotcols) conv_cmd "$n" "$tag" "$it" "$warm" ff "$v"; run_step "conv-$tag-$v" "${TC[@]}" --env TRNSOLVER_FF_COLS=batched -- "${CONV[@]}" ;;
			ff-dotcols-tc0) conv_cmd "$n" "$tag" "$it" "$warm" ff "$v"; run_step "conv-$tag-$v" --trace-cache fresh --env TRNSOLVER_FF_COLS=batched -- "${CONV[@]}" ;;
			esac
		done
	done
	if ((W9_DRY)); then return 0; fi
	"$PY" -P "$GPW" summary --out "$OUT" || true
	if ((${#FAILED[@]})); then
		w9_log "failed steps: ${FAILED[*]}"
		return 1
	fi
}

cmd_status() {
	local s
	for s in "${STEPS[@]}"; do
		if [[ -e $OUT/$s.done ]]; then
			echo "$s done $(cat "$OUT/$s.done")"
		elif [[ -e $OUT/$s.log ]]; then
			echo "$s started/failed ($(grep -o 'end: rc=[0-9]*' "$OUT/$s.log" | tail -1))"
		else
			echo "$s pending"
		fi
	done
}

ONLY='' FROM='' FROM_HIT=0 FORCE=0 SKIP_BIG=0
w9_parse_protocol "$@"
set -- "${W9_REST[@]+"${W9_REST[@]}"}"
CMD=${1:-}
(($#)) && shift
while (($#)); do
	case $1 in
	--only) ONLY=$2; shift 2 ;;
	--from) FROM=$2; shift 2 ;;
	--force) FORCE=1; shift ;;
	--skip-big) SKIP_BIG=1; shift ;;
	*) w9_die "unknown argument $1" ;;
	esac
done
case $CMD in
setup) cmd_setup ;;
run) cmd_run ;;
status) cmd_status ;;
summary) "$PY" -P "$GPW" summary --out "$OUT" ;;
clean) w9_host rm -f "$CACHE"/L_*.pt "$CACHE"/L_*.pt.part ;;
steps) printf '%s\n' "${STEPS[@]}" ;;
-h | --help | help | "") usage ;;
*) w9_die "unknown command $CMD (setup|run|status|summary|steps|clean)" ;;
esac
