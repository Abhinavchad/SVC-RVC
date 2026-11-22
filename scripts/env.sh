# source this from Git Bash to get the same environment the .bat launchers set
_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$(cygpath -w "$_ROOT/RVC")" PYTHONSAFEPATH=1 PYTHONIOENCODING=utf-8 PATH="$_ROOT/RVC:$PATH"
PY="$_ROOT/.venv/Scripts/python.exe"
