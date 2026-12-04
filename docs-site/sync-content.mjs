#!/usr/bin/env node
/**
 * Syncs ALL documentation content into Starlight's src/content/docs/ tree.
 *
 * ARCHITECTURAL RULE: src/content/docs/ is 100% GENERATED.
 * ─────────────────────────────────────────────────────────
 * Every page originates in docs/.  Nothing is ever authored directly in
 * src/content/docs/.  The entire directory is .gitignored.
 *
 * Content categories:
 *   1. SITE pages  (docs/site/*.mdx)          — copied verbatim (already have frontmatter)
 *   2. SYNCED docs (docs/**\/*.md)             — H1 extracted as title, frontmatter added,
 *                                               image paths & links rewritten
 *
 * Not published: docs/sessions/ (working logs) and the dated
 * docs/gap_analysis_*.md snapshots.  A link to them, or to any other .md file
 * in the repository that is not a page, is sent to the file on GitHub.
 *
 * Run automatically via `npm run build` / `npm run dev`.
 */

import { readFileSync, writeFileSync, mkdirSync, existsSync, cpSync, rmSync } from 'fs';
import { dirname, join, posix } from 'path';

const REPO = join(import.meta.dirname, '..');
const DOCS = join(REPO, 'docs');
const OUT  = join(import.meta.dirname, 'src', 'content', 'docs');
const PUB  = join(import.meta.dirname, 'public');
const BASE = '/mp-dsp-python';  // Astro base path
const GITHUB = 'https://github.com/stillwater-sc/mp-dsp-python';

// ── Site pages (MDX with Starlight components) ────────────────────
// These are copied verbatim — they already contain frontmatter.
const SITE_FILES = {
  'site/index.mdx': 'index.mdx',
};

// ── Synced docs (source path relative to docs/ → dest relative to content/docs/) ──
const FILE_MAP = {
  'getting-started/index.md': 'getting-started/index.md',
  'dashboard.md':             'dashboard.md',
  'api_reference.md':         'api-reference.md',
  'publishing.md':            'development/publishing.md',
};

// ── Link lookup ───────────────────────────────────────────────────

function slugUrl(slug) {
  return `${BASE}/${slug.endsWith('/') ? slug : slug + '/'}`;
}

function buildLinkLookup() {
  const lookup = {};
  // Keys are paths relative to docs/, as a docs/ page resolves its links.
  for (const [src, dest] of Object.entries(FILE_MAP)) {
    lookup[src] = slugUrl(dest.replace(/\.md$/, '').replace(/(^|\/)index$/, '$1'));
  }
  for (const [src, dest] of Object.entries(SITE_FILES)) {
    lookup[src] = slugUrl(dest.replace(/\.mdx?$/, '').replace(/(^|\/)index$/, '$1'));
  }
  return lookup;
}

const LINK_LOOKUP = buildLinkLookup();

// ── Transforms ────────────────────────────────────────────────────

function rewriteLinks(content, srcRelative) {
  const srcDir = posix.dirname(srcRelative);
  // Match ](path.md) and ](path.md#anchor), or .mdx for a site page; the path
  // is resolved via the link lookup and a trailing #section anchor (if any) is
  // preserved verbatim, so cross-page section links survive the rewrite.
  // A link to a markdown file that exists in the repository but is not a page
  // (a session log, a gap analysis, a README) goes to that file on GitHub.
  return content.replace(/\]\(([^)#]+\.mdx?)(#[^)]*)?\)/g, (match, target, anchor = '') => {
    if (target.startsWith('http://') || target.startsWith('https://')) return match;
    const resolved = posix.normalize(posix.join(srcDir, target));
    const url = LINK_LOOKUP[resolved];
    if (url) return `](${url}${anchor})`;
    const repoPath = posix.normalize(posix.join('docs', resolved));
    if (!repoPath.startsWith('..') && existsSync(join(REPO, repoPath))) {
      return `](${GITHUB}/blob/main/${repoPath}${anchor})`;
    }
    return match;
  });
}

function extractTitle(content) {
  const match = content.match(/^#\s+(.+)$/m);
  // Titles are plain text in Starlight, so drop the inline-code backticks
  // (e.g. "`mpdsp` API reference").
  return match ? match[1].replace(/`/g, '').trim() : 'Untitled';
}

function stripFirstHeading(content) {
  return content.replace(/^#\s+.+\n*/m, '');
}

function rewriteImagePaths(content) {
  // docs/ pages use a relative "../img/..." path so the images also render in
  // GitHub's markdown view. Collapse any leading "../" to the site-absolute
  // "/mp-dsp-python/img/..." for the built site.
  return content.replace(/\]\((?:\.\.\/)*img\//g, `](${BASE}/img/`);
}

function frontmatter(title, extra = '') {
  const safeTitle = title.replace(/\\/g, '\\\\').replace(/"/g, '\\"');
  return `---\ntitle: "${safeTitle}"\n${extra}---\n\n`;
}

function addFrontmatter(content, srcRelative) {
  let body = stripFirstHeading(content);
  body = rewriteImagePaths(body);
  body = rewriteLinks(body, srcRelative);
  // Starlight builds an edit link from editLink.baseUrl plus the GENERATED
  // path (src/content/docs/...), which is not where the page is written.
  const edit = `editUrl: "${GITHUB}/edit/main/docs/${srcRelative}"\n`;
  return frontmatter(extractTitle(content), edit) + body;
}

// ── File operations ───────────────────────────────────────────────

function writeOut(destRelative, content) {
  const destPath = join(OUT, destRelative);
  mkdirSync(dirname(destPath), { recursive: true });
  writeFileSync(destPath, content);
}

function readSource(srcPath) {
  if (!existsSync(srcPath)) {
    console.warn(`  SKIP (not found): ${srcPath}`);
    return null;
  }
  return readFileSync(srcPath, 'utf-8');
}

// ── Main ──────────────────────────────────────────────────────────

// Clear stale Astro data store cache
const astroCache = join(import.meta.dirname, 'node_modules', '.astro');
if (existsSync(astroCache)) {
  rmSync(astroCache, { recursive: true });
}

// Wipe the generated directories — they are 100% generated
for (const dir of [OUT, join(PUB, 'img')]) {
  if (existsSync(dir)) rmSync(dir, { recursive: true });
}
mkdirSync(OUT, { recursive: true });

console.log('Syncing docs/ → docs-site/src/content/docs/ ...');

// 1. Copy site pages (MDX with components, already have frontmatter)
for (const [src, dest] of Object.entries(SITE_FILES)) {
  const content = readSource(join(DOCS, src));
  if (content === null) continue;
  writeOut(dest, content);
  console.log(`  site: ${src} → ${dest}`);
}

// 2. Sync docs/ markdown files (add frontmatter, rewrite links)
for (const [src, dest] of Object.entries(FILE_MAP)) {
  const content = readSource(join(DOCS, src));
  if (content === null) continue;
  writeOut(dest, addFrontmatter(content, src));
  console.log(`  sync: ${src} → ${dest}`);
}

// 3. Copy docs/img/ to public/ (served as static assets at /mp-dsp-python/img/)
const imgSrc = join(DOCS, 'img');
if (existsSync(imgSrc)) {
  const imgDest = join(PUB, 'img');
  mkdirSync(imgDest, { recursive: true });
  cpSync(imgSrc, imgDest, { recursive: true });
  console.log('  Copied docs/img/ → public/img/');
}

console.log('Done.');
