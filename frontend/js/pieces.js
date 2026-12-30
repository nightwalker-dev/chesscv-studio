// Chunky, rounded claymorphism SVG chess pieces (zero external assets).

export function pieceSvg(code) {
  if (!code) return '';
  const isWhite = code === code.toUpperCase();
  const fill = isWhite ? '#fffaf2' : '#3a3452';
  const stroke = isWhite ? '#584e73' : '#1b1729';
  const shine = isWhite ? '#ffffff' : '#6c6294';
  const t = code.toLowerCase();

  const shapes = {
    p: `<circle cx="32" cy="19" r="9"/><path d="M22 46c0-9 5-14 10-14s10 5 10 14z"/><rect x="16" y="45" width="32" height="9" rx="4.5"/>`,
    r: `<rect x="18" y="13" width="28" height="10" rx="3"/><rect x="21" y="23" width="22" height="22" rx="4"/><rect x="14" y="45" width="36" height="9" rx="4.5"/><path d="M24 13v4M32 13v4M40 13v4" stroke-width="2.5"/>`,
    n: `<path d="M20 46c0-10 3-17 9-21l-5-4 8-8c9 0 15 8 15 19v14z"/><circle cx="33" cy="21" r="2.2" fill="${stroke}"/><rect x="15" y="45" width="34" height="9" rx="4.5"/>`,
    b: `<circle cx="32" cy="12" r="4"/><path d="M22 46c0-12 4-25 10-29 6 4 10 17 10 29z"/><path d="M28 24l8 8" stroke-width="2.5"/><rect x="16" y="45" width="32" height="9" rx="4.5"/>`,
    q: `<circle cx="15" cy="19" r="4"/><circle cx="32" cy="13" r="4.5"/><circle cx="49" cy="19" r="4"/><path d="M16 23l6 22h20l6-22-9 9-7-14-7 14z"/><rect x="15" y="45" width="34" height="9" rx="4.5"/>`,
    k: `<path d="M32 8v10M27 13h10" stroke-width="3.6" stroke-linecap="round"/><path d="M18 45c-4-12 0-22 9-22 2 0 4 1 5 3 1-2 3-3 5-3 9 0 13 10 9 22z"/><rect x="15" y="45" width="34" height="9" rx="4.5"/>`,
  };

  return `<svg viewBox="0 0 64 64" aria-hidden="true">
    <g fill="${fill}" stroke="${stroke}" stroke-width="3.2" stroke-linejoin="round" stroke-linecap="round">
      ${shapes[t] || ''}
    </g>
    <ellipse cx="26" cy="22" rx="4" ry="2.2" fill="${shine}" opacity="0.45" transform="rotate(-20 26 22)"/>
  </svg>`;
}
