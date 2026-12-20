# Environment of one compiler for the Table 2 jobs (sourced with COMPILER set).
# The code and builds are in compilers/<compiler>/src (setup_ant_ace.sh, setup_fhelipe.sh,
# setup_orbit.sh); environments in $SCRATCH/envs. Override any path before submitting.
: "${COMPILER:?COMPILER is not set}"
: "${REPO:=$PWD}"
export GOPATH=${GOPATH:-$SCRATCH/go} GOMODCACHE=${GOMODCACHE:-$SCRATCH/go/pkg/mod}
export GOFLAGS=${GOFLAGS:--mod=mod} GOTOOLCHAIN=${GOTOOLCHAIN:-local}
case "$COMPILER" in
    orion)
        : "${COMPILER_ENV:=$SCRATCH/envs/fhe-orion}" ;;
    ant_ace)
        : "${COMPILER_ENV:=$SCRATCH/envs/fhe-ant-ace}"
        export ACE_ROOT=${ACE_ROOT:-$REPO/compilers/ant_ace/src}
        export ACE_BUILD=${ACE_BUILD:-$ACE_ROOT/release}
        export ACE_RTLIB_BUILD=${ACE_RTLIB_BUILD:-$ACE_BUILD/rtlib/build} ;;
    fhelipe)
        : "${COMPILER_ENV:=$SCRATCH/envs/fhe-fhelipe}"
        export FHELIPE_ROOT=${FHELIPE_ROOT:-$REPO/compilers/fhelipe/src} ;;
    orbit)
        : "${COMPILER_ENV:=$SCRATCH/envs/fhe-orbit}"
        export ORBIT_ROOT=${ORBIT_ROOT:-$REPO/compilers/orbit/src}
        export HECATE=${HECATE:-$ORBIT_ROOT/frontend/dacapo}
        [[ -f $SCRATCH/gurobi.lic && -z ${GRB_LICENSE_FILE:-} ]] && export GRB_LICENSE_FILE=$SCRATCH/gurobi.lic ;;
    *) echo "unknown compiler $COMPILER" >&2; return 1 ;;
esac
# shellcheck disable=SC1091
if [[ -f $COMPILER_ENV/bin/activate ]]; then
    source "$COMPILER_ENV/bin/activate"            # venv
elif [[ -d $COMPILER_ENV/conda-meta ]]; then                # conda-forge env (micromamba)
    MAMBA_EXE=${MAMBA_EXE:-$(command -v micromamba || echo "$SCRATCH/tools/micromamba/bin/micromamba")}
    export MAMBA_ROOT_PREFIX=${MAMBA_ROOT_PREFIX:-$SCRATCH/micromamba}
    set +u; eval "$("$MAMBA_EXE" shell hook -s bash)"; micromamba activate "$COMPILER_ENV"; set -u
else
    echo "no environment for $COMPILER at $COMPILER_ENV: run its setup script" >&2; return 1
fi
