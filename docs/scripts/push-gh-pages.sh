#!/usr/bin/env bash
# Places copies built with `publish.mjs <channel> --out <build dir>` on the gh-pages branch of
# origin, commits and pushes. If the push is rejected because gh-pages moved in the meantime,
# it fetches the new tip and places the copies again on top of it, so that concurrent publishes
# of different versions keep each other's directories and versions.json entries. Nothing is
# ever force-pushed.
#
#   push-gh-pages.sh <release|dev> <build dir> [<worktree dir>]
#
# Run from a clone of the repository. GH_TOKEN, if set, authenticates fetch and push without
# being written to the git configuration.
set -euo pipefail

if [[ $# -lt 2 || ($1 != release && $1 != dev) ]]; then
  echo "usage: $0 <release|dev> <build dir> [<worktree dir>]" >&2
  exit 2
fi
channel=$1
build=$(cd "$2" && pwd)
site=${3:-site}
scripts=$(cd "$(dirname "$0")" && pwd)
source_sha=${GITHUB_SHA:-$(git rev-parse HEAD)}
attempts=5

remote_git() {
  if [[ -n ${GH_TOKEN:-} ]]; then
    local auth
    auth=$(printf 'x-access-token:%s' "$GH_TOKEN" | base64 | tr -d '\n')
    GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=http.https://github.com/.extraheader \
      GIT_CONFIG_VALUE_0="AUTHORIZATION: basic $auth" git "$@"
  else
    git "$@"
  fi
}

branch=publish-site-$$

remove_site() {
  if [[ -e $site ]]; then git worktree remove --force "$site"; fi
  git worktree prune
  git branch -D "$branch" >/dev/null 2>&1 || true
}
trap remove_site EXIT

reset_site() {
  remove_site
  local status=0
  remote_git ls-remote --exit-code --heads origin gh-pages >/dev/null || status=$?
  if [[ $status -eq 0 ]]; then
    remote_git fetch -q --no-tags --depth=1 origin +refs/heads/gh-pages:refs/remotes/origin/gh-pages
    git worktree add -q -b "$branch" "$site" refs/remotes/origin/gh-pages
  elif [[ $status -eq 2 ]]; then
    git worktree add -q --orphan -b "$branch" "$site"
  else
    return "$status"
  fi
  # A new worktree inherits the sparse-checkout patterns of the clone; the site needs every path.
  git -C "$site" sparse-checkout disable
}

if [[ -n ${GH_TOKEN:-} && -n ${GITHUB_ACTIONS:-} ]]; then
  echo "::add-mask::$(printf 'x-access-token:%s' "$GH_TOKEN" | base64 | tr -d '\n')"
fi

for ((attempt = 1; attempt <= attempts; attempt++)); do
  reset_site
  node "$scripts/publish.mjs" "$channel" --site "$site" --from "$build"
  git -C "$site" add -A
  if git -C "$site" diff --cached --quiet; then
    echo "push-gh-pages: nothing changed on gh-pages"
    exit 0
  fi
  git -C "$site" -c user.name="github-actions[bot]" -c user.email="41898282+github-actions[bot]@users.noreply.github.com" \
    commit -q -m "docs: publish $channel from ${source_sha::7}"
  if remote_git -C "$site" push -q origin HEAD:refs/heads/gh-pages; then
    echo "push-gh-pages: pushed $(git -C "$site" rev-parse --short HEAD) to gh-pages (attempt $attempt)"
    exit 0
  fi
  if ((attempt < attempts)); then
    delay=$((attempt * 3 + RANDOM % 5))
    echo "push-gh-pages: push rejected, placing again on the new gh-pages tip in ${delay}s ($attempt/$attempts)"
    sleep "$delay"
  fi
done
echo "push-gh-pages: gave up after $attempts attempts" >&2
exit 1
