# Sourced by the corpus scripts: sets CORPUS_ROOT to the first root named by
# PDF_OXIDE_CORPUS (root(s) separated like PATH). The former name
# PDF_OXIDE_TESTS_DIR is read only when PDF_OXIDE_CORPUS is unset, with a
# deprecation warning; when both are set to different values the new name
# wins and the warning names both. See scripts/corpus_env.py for the Python
# scripts.
if [ -n "${PDF_OXIDE_TESTS_DIR:-}" ]; then
  if [ -z "${PDF_OXIDE_CORPUS:-}" ]; then
    echo "warning: PDF_OXIDE_TESTS_DIR is deprecated; set PDF_OXIDE_CORPUS to the corpus root(s) instead" >&2
    PDF_OXIDE_CORPUS="$PDF_OXIDE_TESTS_DIR"
  elif [ "$PDF_OXIDE_TESTS_DIR" != "$PDF_OXIDE_CORPUS" ]; then
    echo "warning: PDF_OXIDE_TESTS_DIR ($PDF_OXIDE_TESTS_DIR) differs from PDF_OXIDE_CORPUS ($PDF_OXIDE_CORPUS); PDF_OXIDE_CORPUS wins. Unset PDF_OXIDE_TESTS_DIR." >&2
  fi
fi
: "${PDF_OXIDE_CORPUS:?PDF_OXIDE_CORPUS must name the corpus root(s), separated like PATH}"
CORPUS_ROOT="${PDF_OXIDE_CORPUS%%:*}"
