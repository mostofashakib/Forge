#!/bin/sh
# Print the git commit of a fixture's source folder. The author, dates, and
# message are fixed, so the same files always give the same commit.
set -eu
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cp -R "$1/." "$work/"
cd "$work"
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_SYSTEM=/dev/null
export GIT_AUTHOR_NAME=forge GIT_AUTHOR_EMAIL=forge@localhost GIT_AUTHOR_DATE="2026-01-01T00:00:00Z"
export GIT_COMMITTER_NAME=forge GIT_COMMITTER_EMAIL=forge@localhost GIT_COMMITTER_DATE="2026-01-01T00:00:00Z"
git init -q
git add -Af
git -c core.fileMode=false -c commit.gpgsign=false commit -qm "fixture source"
git rev-parse HEAD
