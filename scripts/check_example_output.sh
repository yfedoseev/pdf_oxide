# Sourced by the workflow steps that run the binding examples
# (examples/operations.json names those steps).
#
#   check LABEL EXPECTED... -- COMMAND...
#
# runs COMMAND and fails the step unless it exits 0 and its standard output
# (its standard error goes to the log, unread) holds every EXPECTED text,
# matched as a fixed string. An example that prints nothing, prints only to
# standard error, or prints something else fails.

fail() {
  echo "ASSERT FAILED: $1"
  exit 1
}

check() {
  local label="$1"
  shift
  local expected=()
  while [ "$#" -gt 0 ] && [ "$1" != "--" ]; do
    expected+=("$1")
    shift
  done
  [ "${#expected[@]}" -gt 0 ] || fail "check $label: no expected text"
  [ "$#" -gt 1 ] || fail "check $label: no command after --"
  shift
  echo "::group::$label"
  local out rc=0
  out="$("$@")" || rc=$?
  printf '%s\n' "$out"
  echo "::endgroup::"
  [ "$rc" -eq 0 ] || fail "exit $rc: $label"
  local e
  for e in "${expected[@]}"; do
    printf '%s\n' "$out" | grep -qF -- "$e" || fail "missing '$e': $label"
  done
}
