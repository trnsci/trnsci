# common.sh: helpers shared by gp_rerun.sh and soak.sh. Sourced, never run.
#
# Nothing here is ever passed to `timeout`: device steps go through step.sh,
# an executable. The functions below run in the runbook's own shell only.
# shellcheck shell=bash

W9_HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# The DLAMI torch-neuronx venv: _2_14_0 on SDK 2.33, _2_14_3_1 on SDK 2.34. Default: the newest present.
W9_DLAMI=${W9_DLAMI:-$({ ls -d /opt/aws_neuronx_venv_torch_neuronx_2_14* 2> /dev/null || true; } | sort -V | tail -1)}
W9_DLAMI=${W9_DLAMI:-/opt/aws_neuronx_venv_torch_neuronx_2_14_3_1}
export W9_DLAMI
# The lock files live in the real home. Captured once here, before any step
# gives its command a private HOME.
W9_LOCK_HOME=${W9_LOCK_HOME:-$HOME}
W9_ROOT=${W9_ROOT:-$W9_LOCK_HOME/w9}
W9_MAX_STEP_S=1140
export W9_LOCK_HOME

# Protocol arguments, parsed by w9_parse_protocol into these globals; the
# remaining arguments land in W9_REST.
W9_CORE='' W9_LNC=2 W9_CPUS='' W9_TIMEOUT=$W9_MAX_STEP_S W9_DRY=0
W9_REST=()

w9_die() {
	echo "${0##*/}: $*" >&2
	exit 2
}

w9_log() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" >&2; }

w9_parse_protocol() {
	W9_REST=()
	while (($#)); do
		case $1 in
		--core) W9_CORE=$2; shift 2 ;;
		--lnc) W9_LNC=$2; shift 2 ;;
		--cpus) W9_CPUS=$2; shift 2 ;;
		--timeout) W9_TIMEOUT=$2; shift 2 ;;
		--lock-home) W9_LOCK_HOME=$2; export W9_LOCK_HOME; shift 2 ;;
		--dry-run) W9_DRY=1; shift ;;
		*) W9_REST+=("$1"); shift ;;
		esac
	done
	if [[ -n $W9_CORE ]]; then
		[[ $W9_CORE =~ ^[0-9]+$ ]] || w9_die "--core must be a core index"
		if [[ -z $W9_CPUS && $W9_LNC == 2 ]]; then W9_CPUS=$((W9_CORE + 2)),$((W9_CORE + 8)); fi
	fi
	[[ $W9_TIMEOUT =~ ^[0-9]+$ ]] && ((W9_TIMEOUT <= W9_MAX_STEP_S)) \
		|| w9_die "--timeout must be an integer <= $W9_MAX_STEP_S (19 min)"
}

# w9_step NAME LANE LOG [step.sh options --] CMD...: one device step via step.sh.
w9_step() {
	local name=$1 lane=$2 log=$3
	shift 3
	local dry=()
	((W9_DRY)) && dry=(--dry-run)
	local cpus=()
	[[ -n $W9_CPUS ]] && cpus=(--cpus "$W9_CPUS")
	"$W9_HERE/step.sh" --name "$name" --core "$W9_CORE" --lnc "$W9_LNC" "${cpus[@]+"${cpus[@]}"}" \
		--timeout "$W9_TIMEOUT" --lane "$lane" --log "$log" --lock-home "$W9_LOCK_HOME" \
		"${dry[@]+"${dry[@]}"}" "$@" 8>&-
}

# w9_host CMD...: a host-only command (setup); printed under --dry-run.
w9_host() {
	if ((W9_DRY)); then
		printf '[dry-run] host: '
		printf '%q ' "$@"
		printf '\n'
	else
		"$@"
	fi
}

# w9_instance_lock FILE: one runbook instance per FILE (fd 8, held until exit;
# steps are started with 8>&- so they do not keep it).
w9_instance_lock() {
	((W9_DRY)) && return 0
	mkdir -p "$(dirname "$1")"
	exec 8> "$1"
	flock -n 8 || w9_die "another instance holds $1"
}

# w9_layer_venv VENV: a private venv on the DLAMI interpreter, without pip,
# whose zz_dlami.pth adds the DLAMI site-packages after its own (so packages
# installed in VENV, or source trees listed in an earlier .pth, win).
w9_layer_venv() {
	local v=$1 py=$W9_DLAMI/bin/python
	if ((W9_DRY)); then
		echo "[dry-run] host: $py -m venv --without-pip $v; write $v/.../site-packages/zz_dlami.pth (site.addsitedir of the DLAMI site-packages)"
		return 0
	fi
	[[ -x $py ]] || w9_die "no DLAMI interpreter at $py (set W9_DLAMI)"
	[[ -x $v/bin/python ]] || "$py" -m venv --without-pip "$v"
	local site dl
	site=$("$v/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
	dl=$("$py" -c 'import sysconfig; p = sysconfig.get_paths(); print(" ".join(dict.fromkeys([p["purelib"], p["platlib"]])))')
	{
		printf 'import site; '
		local d
		for d in $dl; do printf "site.addsitedir('%s'); " "$d"; done
		printf '\n'
	} > "$site/zz_dlami.pth"
	echo "$site"
}
