#!/usr/bin/env bash
# Rebuild the paper's numbers, tables, figures and the readable draft.
#   bash paper/build.sh            # needs matplotlib for the figures
# The PDF step needs Chromium with Playwright; it is skipped if absent.
set -euo pipefail
cd "$(dirname "$0")/.."
python src/paper_tables.py
pandoc paper.md --citeproc --standalone --embed-resources \
  --css paper/build/style.css --metadata link-citations=true \
  -o paper/build/paper.html
pandoc paper.md --citeproc -o paper/build/paper.docx
if node -e "require('playwright')" 2>/dev/null; then
  node -e "
const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch(); const p = await b.newPage();
  await p.goto('file://' + process.cwd() + '/paper/build/paper.html', { waitUntil: 'load' });
  await p.pdf({ path: 'paper/build/paper_draft.pdf', format: 'A4', printBackground: true,
                margin: { top: '18mm', bottom: '18mm', left: '16mm', right: '16mm' } });
  await b.close();
})();"
fi
echo "built paper/build/paper.html, paper.docx, paper_draft.pdf"
