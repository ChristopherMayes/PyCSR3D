#!/bin/sh
# Writes version.typ, with the date and the commit of the last change to the paper.
# The template prints them under the title. Run this before `myst build --typst`.
cd "$(dirname "$0")/.." || exit 1
paper="derivation.md references.bib figures pdf"
format='#let date = "%cd"%n#let commit = "%H"%n#let short = "%h"'
git log -1 --date=format:'%B %-d, %Y' --format="$format" -- $paper > pdf/version.typ
if [ -n "$(git status --porcelain -- $paper)" ]; then changed=true; else changed=false; fi
echo "#let changed = $changed" >> pdf/version.typ
grep -q '#let commit' pdf/version.typ  # fails without the git history
