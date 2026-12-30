"""Generate reproducible SVG summary chart for README from audited JSON results."""

import json
from pathlib import Path


def main():
    g = json.loads(Path('data/analysis/gain_voltage_probe_summary.json').read_text(encoding='utf-8'))['results']['1x']['aggregate']
    b = json.loads(Path('data/analysis/zvoltage_budget_summary.json').read_text(encoding='utf-8'))['stage_totals']['after384']['greedy']

    vals1 = [25.0] + [
        100.0 * sum(g[p][k]['accuracy'] for p in ('0', '1', '2')) / 3.0
        for k in ('smooth_8', 'output_8_voltage', 'output_128_voltage', 'internal_voltage_f_128')
    ]
    labels1 = ['Chance', 'Spike 8', 'Out 8-V', 'Out 128-V', 'Int 128-V']
    cols1 = ['#6e7681', '#f85149', '#d29922', '#58a6ff', '#3fb950']

    tkeys = ['identity', 'increment', 'decrement', 'double']
    tlabs = ['identity (x)', 'x+1', 'x-1', '2*x']
    live = [100.0 * b['live'][k]['successes'] / b['live'][k]['attempts'] for k in tkeys]
    wrong = [100.0 * b['wrong'][k]['successes'] / b['wrong'][k]['attempts'] for k in tkeys]
    zero = [100.0 * b['zero'][k]['successes'] / b['zero'][k]['attempts'] for k in tkeys]

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="420" viewBox="0 0 1120 420" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif">',
        '<rect width="1120" height="420" rx="12" fill="#0d1117"/>',
        '<rect x="24" y="52" width="510" height="330" rx="8" fill="#161b22" stroke="#30363d"/>',
        '<rect x="564" y="52" width="532" height="330" rx="8" fill="#161b22" stroke="#30363d"/>',
        '<text x="279" y="34" fill="#f0f6fc" font-size="16" font-weight="700" text-anchor="middle">A. Where Task Signal Lives in MaleCNS (1x LIF, Heldout)</text>',
        '<text x="830" y="34" fill="#f0f6fc" font-size="16" font-weight="700" text-anchor="middle">B. Z-Voltage 128-Neuron Readout (384 ep, Greedy Heldout)</text>',
    ]
    for y in (0, 25, 50, 75, 100):
        yy = 330.0 - y * 2.4
        svg.append(f'<line x1="66" y1="{yy:.1f}" x2="518" y2="{yy:.1f}" stroke="#30363d" stroke-dasharray="3,3"/>')
        svg.append(f'<text x="58" y="{yy + 4:.1f}" fill="#8b949e" font-size="11" text-anchor="end">{y}%</text>')
        svg.append(f'<line x1="606" y1="{yy:.1f}" x2="1078" y2="{yy:.1f}" stroke="#30363d" stroke-dasharray="3,3"/>')
        svg.append(f'<text x="598" y="{yy + 4:.1f}" fill="#8b949e" font-size="11" text-anchor="end">{y}%</text>')

    for i, (label, val, color) in enumerate(zip(labels1, vals1, cols1)):
        x = 86 + i * 86
        h = val * 2.4
        y = 330.0 - h
        svg.append(f'<rect x="{x}" y="{y:.1f}" width="54" height="{h:.1f}" rx="4" fill="{color}"/>')
        svg.append(f'<text x="{x + 27}" y="{y - 8:.1f}" fill="#f0f6fc" font-size="12" font-weight="700" text-anchor="middle">{val:.1f}%</text>')
        svg.append(f'<text x="{x + 27}" y="354" fill="#c9d1d9" font-size="12" text-anchor="middle">{label}</text>')

    for i, (tlab, lv, wr, zr) in enumerate(zip(tlabs, live, wrong, zero)):
        x = 628 + i * 112
        for dx, val, col, show in ((0, lv, '#3fb950', True), (30, wr, '#f85149', True), (60, zr, '#6e7681', False)):
            h = val * 2.4
            y = 330.0 - h
            svg.append(f'<rect x="{x + dx}" y="{y:.1f}" width="26" height="{h:.1f}" rx="3" fill="{col}"/>')
            if show:
                svg.append(f'<text x="{x + dx + 13}" y="{y - 7:.1f}" fill="{col}" font-size="11" font-weight="700" text-anchor="middle">{val:.0f}%</text>')
        svg.append(f'<text x="{x + 43}" y="354" fill="#c9d1d9" font-size="12" text-anchor="middle">{tlab}</text>')

    svg += [
        '<line x1="606" y1="270" x2="1078" y2="270" stroke="#d29922" stroke-width="1.5" stroke-dasharray="6,4"/>',
        '<rect x="735" y="64" width="12" height="12" rx="2" fill="#3fb950"/><text x="753" y="74" fill="#c9d1d9" font-size="11">Live (47.9%)</text>',
        '<rect x="845" y="64" width="12" height="12" rx="2" fill="#f85149"/><text x="863" y="74" fill="#c9d1d9" font-size="11">Wrong (10.4%)</text>',
        '<rect x="965" y="64" width="12" height="12" rx="2" fill="#6e7681"/><text x="983" y="74" fill="#c9d1d9" font-size="11">Zero neural</text>',
        '</svg>',
    ]
    out = Path('docs/assets/zvoltage_breakthrough.svg')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text('\n'.join(svg) + '\n', encoding='utf-8')
    print('Saved', out)


if __name__ == '__main__':
    main()
