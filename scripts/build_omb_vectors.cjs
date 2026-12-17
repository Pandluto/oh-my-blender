'use strict';
const fs = require('fs');
const path = require('path');
const { createRequire } = require('module');

const ROOT = process.env.OMB_WORKSPACE_ROOT || process.cwd();
const req = process.env.OMB_NODE_PKG ? createRequire(process.env.OMB_NODE_PKG) : require;
const { Resvg } = req('@resvg/resvg-js');
const fk = req('fontkit');

const FONTS = process.env.OMB_FONTS_DIR || path.join(ROOT, 'fonts');
const inter = fk.openSync(path.join(FONTS, 'Inter-Variable.ttf'));
const OUT = path.join(ROOT, 'out/oh_my_blender_brand');
const VEC_DIR = path.join(OUT, 'vectors');
fs.mkdirSync(VEC_DIR, { recursive: true });

const n = v => +v.toFixed(4);

function renderGlyphPath(font, wght, str, sizePx, x, baselineY, trackingEm, fill) {
  const f = wght ? font.getVariation({ wght }) : font;
  const run = f.layout(str);
  const s = sizePx / f.unitsPerEm;
  let cx = 0;
  let paths = '';
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  run.glyphs.forEach((g, i) => {
    const b = g.bbox;
    const pos = run.positions[i];
    const u = cx + pos.xOffset;
    const v = pos.yOffset;
    if (b.maxX > b.minX && b.maxY > b.minY) {
      minX = Math.min(minX, u + b.minX);
      maxX = Math.max(maxX, u + b.maxX);
      minY = Math.min(minY, v + b.minY);
      maxY = Math.max(maxY, v + b.maxY);
      paths += `<path d="${g.path.toSVG()}" fill="${fill}" transform="translate(${n(u)} ${n(v)})"/>`;
    }
    cx += pos.xAdvance + trackingEm * f.unitsPerEm;
  });
  const widthPx = (maxX - minX) * s;
  const heightPx = (maxY - minY) * s;
  const tx = x - minX * s;
  const svg = `<g transform="translate(${n(tx)} ${n(baselineY)}) scale(${n(s)} ${n(-s)})" aria-label="${str}">${paths}</g>`;
  return { svg, widthPx, heightPx, xEnd: x + widthPx, topY: baselineY - maxY * s, botY: baselineY - minY * s };
}

function rasterizeSvg(svgStr, outPngPath, widthPx) {
  const resvg = new Resvg(svgStr, {
    fitTo: { mode: 'width', value: widthPx },
    font: { loadSystemFonts: true },
  });
  const pngData = resvg.render().asPng();
  fs.writeFileSync(outPngPath, pngData);
}

// 1. Standalone Transparent Corner Badges (Oh_My_Blender_White & Oh_My_Blender_Dark)
//    Exact Play-Tetrahedron knockout geometry from approved Blender_2D_Kits_White.svg
function buildCornerLockup(theme) {
  const isWhite = theme === 'white';
  const ink = isWhite ? '#FFFFFF' : '#111213';
  const frameCol = isWhite ? '#FFFFFF' : '#27272A';
  const c0 = isWhite ? '#798BA4' : '#94A3B8';
  const c1 = isWhite ? '#BDCCE0' : '#334155';
  const c2 = isWhite ? '#FFFFFF' : '#111113';
  const edgeOp = isWhite ? '0.38' : '0.28';
  const subCol = isWhite ? 'rgba(255,255,255,0.84)' : '#64748B';
  const pillCol = '#FF4D1A';

  // Typography in 884x294 viewBox (matching Blender_2D_Kits_White.svg, with generous air below 'y' descender)
  const l1 = renderGlyphPath(inter, 300, 'Oh My', 84, 321, 118, -0.024, ink);
  const l2 = renderGlyphPath(inter, 800, 'Blender', 84, 321, 216, -0.036, ink);
  const tFor = renderGlyphPath(inter, 300, 'for', 44, 650, 116, -0.022, subCol);
  const tAg = renderGlyphPath(inter, 800, 'Agent', 44, tFor.xEnd + 13, 116, -0.032, ink);

  const totalW = Math.ceil(Math.max(l2.xEnd, tAg.xEnd) + 32);
  const totalH = 294;

  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${totalW * 2}" height="${totalH * 2}" viewBox="0 0 ${totalW} ${totalH}" fill="none">
  <defs>
    <mask id="inside" maskUnits="userSpaceOnUse" x="100" y="100" width="320" height="320">
      <rect x="100" y="100" width="320" height="320" fill="white"/>
      <rect x="255" y="316" width="82" height="38" rx="19" fill="black"/>
    </mask>
    <mask id="c1" maskUnits="userSpaceOnUse" x="100" y="100" width="320" height="320">
      <rect x="100" y="100" width="320" height="320" fill="white"/>
      <path d="M211 204l52 52 -52 52" fill="none" stroke="black" stroke-width="40" stroke-linecap="round" stroke-linejoin="round"/>
    </mask>
    <mask id="c2" maskUnits="userSpaceOnUse" x="100" y="100" width="320" height="320">
      <rect x="100" y="100" width="320" height="320" fill="white"/>
      <path d="M244 204l52 52 -52 52" fill="none" stroke="black" stroke-width="40" stroke-linecap="round" stroke-linejoin="round"/>
    </mask>
  </defs>
  <g transform="translate(-119 -109)">
    <g mask="url(#inside)">
      <path d="M124 114L394 256L124 398Z" fill="none" stroke="${frameCol}" stroke-width="5" stroke-linejoin="round"/>
      <path d="M124 114L208 256H394M208 256L124 398" fill="none" stroke="${frameCol}" stroke-width="3" opacity="${edgeOp}"/>
      <g mask="url(#c1)">
        <path d="M178 204l52 52 -52 52" fill="none" stroke="${c0}" stroke-width="31" stroke-linecap="round" stroke-linejoin="round"/>
      </g>
      <g mask="url(#c2)">
        <path d="M211 204l52 52 -52 52" fill="none" stroke="${c1}" stroke-width="31" stroke-linecap="round" stroke-linejoin="round"/>
      </g>
      <path d="M244 204l52 52 -52 52" fill="none" stroke="${c2}" stroke-width="31" stroke-linecap="round" stroke-linejoin="round"/>
    </g>
    <rect x="260" y="321" width="72" height="28" rx="14" fill="${pillCol}"/>
  </g>
  ${l1.svg}
  ${l2.svg}
  ${tFor.svg}
  ${tAg.svg}
</svg>
`;
  const tag = isWhite ? 'Oh_My_Blender_White' : 'Oh_My_Blender_Dark';
  fs.writeFileSync(path.join(VEC_DIR, `${tag}.svg`), svg, 'utf-8');
  rasterizeSvg(svg, path.join(VEC_DIR, `${tag}.png`), totalW * 2);
  console.log(`[vector] ${tag}.svg & .png (${totalW * 2}x${totalH * 2})`);
}

// 2. Square Icons (logo-light, logo-dark, logo-mark-light, logo-mark-dark + 1024px PNGs)
function buildSquareIcons() {
  const markInner = (dark) => {
    const bgKo = dark ? '#121215' : '#FAFAF8';
    const facet = dark ? '#FFFFFF' : '#141416';
    const facetOp = dark ? '0.024' : '0.018';
    const ch0 = dark ? '#475569' : '#94A3B8';
    const ch1 = dark ? '#94A3B8' : '#334155';
    const ch2 = dark ? '#F8FAFC' : '#111113';
    const frame = dark ? '#E2E8F0' : '#27272A';
    const edge = dark ? '#FFFFFF' : '#27272A';
    return `  <polygon points="124.0,114.0 394.0,256.0 208.0,256.0" fill="${facet}" fill-opacity="${facetOp}"/>
  <path d="M 178.0 204 L 230.0 256 L 178.0 308" stroke="${ch0}" stroke-width="31" stroke-linecap="round" stroke-linejoin="round"/>
  <path d="M 211.0 204 L 263.0 256 L 211.0 308" stroke="${bgKo}" stroke-width="39" stroke-linecap="round" stroke-linejoin="round"/>
  <path d="M 211.0 204 L 263.0 256 L 211.0 308" stroke="${ch1}" stroke-width="31" stroke-linecap="round" stroke-linejoin="round"/>
  <path d="M 244.0 204 L 296.0 256 L 244.0 308" stroke="${bgKo}" stroke-width="39" stroke-linecap="round" stroke-linejoin="round"/>
  <path d="M 244.0 204 L 296.0 256 L 244.0 308" stroke="${ch2}" stroke-width="31" stroke-linecap="round" stroke-linejoin="round"/>
  <polygon points="124.0,114.0 394.0,256.0 124.0,398.0" stroke="${frame}" stroke-opacity="0.88" stroke-width="4.2" stroke-linejoin="round"/>
  <g stroke="${edge}" stroke-opacity="0.28" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round">
    <line x1="124.0" y1="114.0" x2="208.0" y2="256.0"/>
    <line x1="124.0" y1="398.0" x2="208.0" y2="256.0"/>
    <line x1="208.0" y1="256.0" x2="394.0" y2="256.0"/>
  </g>
  <rect x="256" y="317" width="80" height="36" rx="18" fill="${bgKo}"/>
  <rect x="260" y="321" width="72" height="28" rx="14" fill="#FF4D1A"/>`;
  };

  for (const dark of [false, true]) {
    const mode = dark ? 'dark' : 'light';
    const cardBg = dark ? '#121215' : '#FAFAF8';
    const cardStroke = dark ? '#FFFFFF' : '#141416';
    const cardStrokeOp = dark ? '0.10' : '0.09';

    const logoSvg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" width="512" height="512" fill="none">
  <rect x="24" y="24" width="464" height="464" rx="112" fill="${cardBg}"/>
  <rect x="25.5" y="25.5" width="461" height="461" rx="110.5" stroke="${cardStroke}" stroke-opacity="${cardStrokeOp}" stroke-width="3"/>
${markInner(dark)}
</svg>
`;
    const markSvg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" width="512" height="512" fill="none">
${markInner(dark)}
</svg>
`;
    fs.writeFileSync(path.join(VEC_DIR, `logo-${mode}.svg`), logoSvg, 'utf-8');
    fs.writeFileSync(path.join(VEC_DIR, `logo-mark-${mode}.svg`), markSvg, 'utf-8');
    rasterizeSvg(logoSvg, path.join(VEC_DIR, `logo-1024-${mode}.png`), 1024);
    console.log(`[vector] logo-${mode}.svg, logo-mark-${mode}.svg, logo-1024-${mode}.png`);
  }
}

// 3. GitHub README Banners (960x220 light & dark, updated to 244 FX TRANSLATIONS & crisp typography)
function buildBanners() {
  for (const dark of [false, true]) {
    const mode = dark ? 'dark' : 'light';
    const bg = dark ? '#0F1014' : '#FAFAF8';
    const border = dark ? '#FFFFFF' : '#141416';
    const borderOp = dark ? '0.08' : '0.10';
    const cardBg = dark ? '#121215' : '#FAFAF8';
    const cardStroke = dark ? '#FFFFFF' : '#141416';
    const cardStrokeOp = dark ? '0.10' : '0.09';
    const facet = dark ? '#FFFFFF' : '#141416';
    const facetOp = dark ? '0.024' : '0.018';
    const ch0 = dark ? '#475569' : '#94A3B8';
    const ch1 = dark ? '#94A3B8' : '#334155';
    const ch2 = dark ? '#F8FAFC' : '#111113';
    const frame = dark ? '#E2E8F0' : '#27272A';
    const edge = dark ? '#FFFFFF' : '#27272A';
    const titleCol = dark ? '#F8FAFC' : '#111113';
    const pillFillOp = dark ? '0.16' : '0.10';
    const pillStrokeOp = dark ? '0.52' : '0.35';
    const pillTextCol = dark ? '#FF6B42' : '#DF3B0B';
    const subCol = dark ? '#94A3B8' : '#52525B';
    const metaCol = dark ? '#64748B' : '#71717A';

    const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 220" width="960" height="220" fill="none">
  <rect width="960" height="220" rx="24" fill="${bg}"/>
  <rect x="1" y="1" width="958" height="218" rx="23" stroke="${border}" stroke-opacity="${borderOp}" stroke-width="2"/>

  <!-- Embedded Official Play-Tetrahedron Mark -->
  <g transform="translate(30, 24) scale(0.336)">
    <rect x="24" y="24" width="464" height="464" rx="112" fill="${cardBg}"/>
    <rect x="25.5" y="25.5" width="461" height="461" rx="110.5" stroke="${cardStroke}" stroke-opacity="${cardStrokeOp}" stroke-width="3"/>
    <polygon points="124.0,114.0 394.0,256.0 208.0,256.0" fill="${facet}" fill-opacity="${facetOp}"/>
    <path d="M 178.0 204 L 230.0 256 L 178.0 308" stroke="${ch0}" stroke-width="31" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="M 211.0 204 L 263.0 256 L 211.0 308" stroke="${cardBg}" stroke-width="39" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="M 211.0 204 L 263.0 256 L 211.0 308" stroke="${ch1}" stroke-width="31" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="M 244.0 204 L 296.0 256 L 244.0 308" stroke="${cardBg}" stroke-width="39" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="M 244.0 204 L 296.0 256 L 244.0 308" stroke="${ch2}" stroke-width="31" stroke-linecap="round" stroke-linejoin="round"/>
    <polygon points="124.0,114.0 394.0,256.0 124.0,398.0" stroke="${frame}" stroke-opacity="0.88" stroke-width="4.2" stroke-linejoin="round"/>
    <g stroke="${edge}" stroke-opacity="0.28" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round">
      <line x1="124.0" y1="114.0" x2="208.0" y2="256.0"/>
      <line x1="124.0" y1="398.0" x2="208.0" y2="256.0"/>
      <line x1="208.0" y1="256.0" x2="394.0" y2="256.0"/>
    </g>
    <rect x="256" y="317" width="80" height="36" rx="18" fill="${cardBg}"/>
    <rect x="260" y="321" width="72" height="28" rx="14" fill="#FF4D1A"/>
  </g>

  <!-- Title Lockup -->
  <text x="234" y="96" fill="${titleCol}" font-family="Inter, Segoe UI, -apple-system, sans-serif" font-size="44" font-weight="800" letter-spacing="-0.8">
    Oh My Blender
  </text>
  <rect x="572" y="59" width="122" height="36" rx="18" fill="#FF4D1A" fill-opacity="${pillFillOp}" stroke="#FF4D1A" stroke-opacity="${pillStrokeOp}" stroke-width="1.5"/>
  <text x="633" y="83" text-anchor="middle" fill="${pillTextCol}" font-family="Consolas, JetBrains Mono, monospace" font-size="17" font-weight="700">
    for Agent
  </text>

  <text x="236" y="139" fill="${subCol}" font-family="Inter, Segoe UI, -apple-system, sans-serif" font-size="19" font-weight="500">
    Agent-driven 2D &amp; 3D motion framework for Blender · editable .blend output
  </text>
  <text x="236" y="174" fill="${metaCol}" font-family="Consolas, JetBrains Mono, monospace" font-size="13.2" font-weight="600" letter-spacing="0.4">
    HEADLESS · 17 BLEND MODES · 62 TEST SUITES · 244 FX TRANSLATIONS · GPL-3.0-or-later
  </text>
</svg>
`;
    fs.writeFileSync(path.join(VEC_DIR, `banner-${mode}.svg`), svg, 'utf-8');
    rasterizeSvg(svg, path.join(VEC_DIR, `banner-${mode}-preview.png`), 1920);
    console.log(`[vector] banner-${mode}.svg & preview PNG`);
  }
}

// 4. GitHub Social Preview (1280x640, upgraded from Blender 2D Kits -> Oh My Blender)
function buildSocialPreview() {
  const titleG = renderGlyphPath(inter, 800, 'Oh My Blender', 68, 522, 252, -0.032, '#111113');
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 640" width="1280" height="640" fill="none">
  <rect width="1280" height="640" fill="#FAFAF8"/>
  <!-- Ultra-subtle Swiss editorial grid frame -->
  <rect x="28" y="28" width="1224" height="584" rx="28" stroke="#141416" stroke-opacity="0.08" stroke-width="2"/>
  <line x1="470" y1="68" x2="470" y2="572" stroke="#141416" stroke-opacity="0.07" stroke-width="1.5"/>

  <!-- Left: Big Iconic Play-Tetrahedron Mark -->
  <g transform="translate(68, 134) scale(0.725)">
    <rect x="24" y="24" width="464" height="464" rx="112" fill="#FAFAF8"/>
    <rect x="25.5" y="25.5" width="461" height="461" rx="110.5" stroke="#141416" stroke-opacity="0.09" stroke-width="3"/>
    <polygon points="124.0,114.0 394.0,256.0 208.0,256.0" fill="#141416" fill-opacity="0.018"/>
    <path d="M 178.0 204 L 230.0 256 L 178.0 308" stroke="#94A3B8" stroke-width="31" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="M 211.0 204 L 263.0 256 L 211.0 308" stroke="#FAFAF8" stroke-width="39" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="M 211.0 204 L 263.0 256 L 211.0 308" stroke="#334155" stroke-width="31" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="M 244.0 204 L 296.0 256 L 244.0 308" stroke="#FAFAF8" stroke-width="39" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="M 244.0 204 L 296.0 256 L 244.0 308" stroke="#111113" stroke-width="31" stroke-linecap="round" stroke-linejoin="round"/>
    <polygon points="124.0,114.0 394.0,256.0 124.0,398.0" stroke="#27272A" stroke-opacity="0.88" stroke-width="4.2" stroke-linejoin="round"/>
    <g stroke="#27272A" stroke-opacity="0.28" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round">
      <line x1="124.0" y1="114.0" x2="208.0" y2="256.0"/>
      <line x1="124.0" y1="398.0" x2="208.0" y2="256.0"/>
      <line x1="208.0" y1="256.0" x2="394.0" y2="256.0"/>
    </g>
    <rect x="256" y="317" width="80" height="36" rx="18" fill="#FAFAF8"/>
    <rect x="260" y="321" width="72" height="28" rx="14" fill="#FF4D1A"/>
  </g>

  <!-- Right: Clean Editorial Typography -->
  <rect x="524" y="138" width="144" height="36" rx="18" fill="#FF4D1A" fill-opacity="0.11" stroke="#FF4D1A" stroke-opacity="0.38" stroke-width="1.5"/>
  <text x="596" y="162" text-anchor="middle" fill="#DF3B0B" font-family="Consolas, JetBrains Mono, monospace" font-size="16" font-weight="700">
    for Agent
  </text>

  ${titleG.svg}

  <text x="524" y="316" fill="#3F3F46" font-family="Inter, Segoe UI, -apple-system, sans-serif" font-size="25" font-weight="500">
    Agent-driven 2D &amp; 3D motion framework for Blender.
  </text>
  <text x="524" y="354" fill="#71717A" font-family="Inter, Segoe UI, -apple-system, sans-serif" font-size="20" font-weight="400">
    Editable .blend output · CLI &amp; MCP server for Codex &amp; Claude Code.
  </text>

  <!-- Hard Engineering Proof Pills -->
  <g transform="translate(524, 418)">
    <rect x="0" y="0" width="206" height="58" rx="14" fill="#111113"/>
    <text x="20" y="26" fill="#94A3B8" font-family="Consolas, monospace" font-size="12" font-weight="600">REMOTION PORT MAE</text>
    <text x="20" y="47" fill="#FAFAF8" font-family="Consolas, monospace" font-size="18" font-weight="700">0.24 / 255</text>

    <rect x="222" y="0" width="214" height="58" rx="14" fill="#F1F1EE" stroke="#141416" stroke-opacity="0.10" stroke-width="1.5"/>
    <text x="242" y="26" fill="#71717A" font-family="Consolas, monospace" font-size="12" font-weight="600">PIXEL VERIFICATION</text>
    <text x="242" y="47" fill="#111113" font-family="Consolas, monospace" font-size="18" font-weight="700">62 Test Suites</text>

    <rect x="452" y="0" width="218" height="58" rx="14" fill="#F1F1EE" stroke="#141416" stroke-opacity="0.10" stroke-width="1.5"/>
    <text x="472" y="26" fill="#71717A" font-family="Consolas, monospace" font-size="12" font-weight="600">RUNTIME</text>
    <text x="472" y="47" fill="#FF4D1A" font-family="Consolas, monospace" font-size="18" font-weight="700">Blender 5.3</text>
  </g>

  <text x="524" y="544" fill="#71717A" font-family="Consolas, JetBrains Mono, monospace" font-size="16" font-weight="600">
    244 FX translations  /  CLI &amp; MCP  /  GPL-3.0-or-later
  </text>
</svg>
`;
  fs.writeFileSync(path.join(VEC_DIR, 'social-preview.svg'), svg, 'utf-8');
  rasterizeSvg(svg, path.join(VEC_DIR, 'social-preview.png'), 1280);
  console.log('[vector] social-preview.svg & .png (1280x640)');
}

buildCornerLockup('white');
buildCornerLockup('dark');
buildSquareIcons();
buildBanners();
buildSocialPreview();
console.log('[DONE] All Oh My Blender vector assets built!');
