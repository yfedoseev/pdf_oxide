#!/usr/bin/env bash
# Cut the Composer package out of the monorepo: a branch whose tree is php/
# at its root, plus the license and notice files.
#
#   scripts/split_php_package.sh <branch> [<ref>]
#
# Packagist builds the dist of `oxide/pdf-oxide` from GitHub's archive of a tag
# of the package repository, so that repository holds the PHP package and
# nothing else. The split is `git subtree split --prefix=php`: the history of
# php/ alone, the same commits for the same history every time. One commit on
# top adds LICENSE-MIT, LICENSE-APACHE and NOTICE. It is dated and authored as
# <ref>'s commit, so splitting the same <ref> twice gives the same commit id.
#
# The monorepo hides nothing from `git archive`. Slimming the package is done
# here, on the package's side.
#
# <ref> defaults to HEAD. The result is left in <branch>; release.yml's
# `publish-php-split` job pushes it, with the release tag, to the package
# repository.
set -euo pipefail

branch=${1:?usage: split_php_package.sh <branch> [<ref>]}
ref=${2:-HEAD}
root=$(git rev-parse --show-toplevel)
cd "$root"

for f in LICENSE-MIT LICENSE-APACHE NOTICE php/composer.json; do
  git cat-file -e "${ref}:${f}" 2>/dev/null || { echo "error: ${ref} has no ${f}" >&2; exit 1; }
done

split=$(git subtree split --prefix=php "$ref")

# The tree of the split commit, with the three root files added to it.
index=$(mktemp)
trap 'rm -f "$index"' EXIT
GIT_INDEX_FILE=$index git read-tree "${split}^{tree}"
for f in LICENSE-MIT LICENSE-APACHE NOTICE; do
  blob=$(git rev-parse "${ref}:${f}")
  GIT_INDEX_FILE=$index git update-index --add --cacheinfo "100644,${blob},${f}"
done
tree=$(GIT_INDEX_FILE=$index git write-tree)

author_name=$(git log -1 --format=%an "$ref")
author_email=$(git log -1 --format=%ae "$ref")
date=$(git log -1 --format=%cI "$ref")
source=$(git rev-parse "$ref")
commit=$(
  GIT_AUTHOR_NAME=$author_name GIT_AUTHOR_EMAIL=$author_email GIT_AUTHOR_DATE=$date \
  GIT_COMMITTER_NAME=$author_name GIT_COMMITTER_EMAIL=$author_email GIT_COMMITTER_DATE=$date \
  git commit-tree "$tree" -p "$split" \
    -m "Package oxide/pdf-oxide from yfedoseev/pdf_oxide@${source}" \
    -m "Read-only: a split of php/ from https://github.com/yfedoseev/pdf_oxide, made by scripts/split_php_package.sh. Changes go to that repository."
)
git update-ref "refs/heads/${branch}" "$commit"
echo "split ${ref} (${source}) into ${branch} at ${commit}"
