"""Redraw the PAMPA matched-pair figures from the supplied source bundle."""

import argparse
import io
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, PercentFormatter
from PIL import Image

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem, Draw
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'CycPeptMP/cycpeptmp-main/local_dependencies'))
    from rdkit import Chem
    from rdkit.Chem import AllChem, Draw


DRAW = Path(__file__).resolve().parent
SOURCE = DRAW / 'local_pair/Figure1_matched_pair_perturbation'
OUTPUT = SOURCE.with_name(f'{SOURCE.name}_publication')
INK, FAINT, TEAL, RUST = '#202830', '#dce3e7', '#176981', '#ae4e2c'
CATEGORIES = {
    'N_methyl_simple': 'N-methylation',
    'DL_simple': 'D/L conversion',
    'natural_substitution': 'Natural to natural',
    'other_natural_to_nonstandard': 'Natural ↔ nonstd.',
    'other_or_complex': 'Other or complex',
}
# Preserve the supplied examples, depiction order and highlighted regions.
EXAMPLES = [
    (1552, 1696, 'D/L conversion', 'Leu → D-Leu'),
    (2713, 2732, 'N-methylation', 'Leu → N-methyl-Leu'),
    (1543, 1549, 'Natural substitution', 'Ala → Phe'),
]

mpl.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans', 'Arial'],
    'font.size': 8, 'font.weight': 'bold', 'axes.labelsize': 8.5,
    'axes.labelweight': 'bold', 'axes.titleweight': 'bold',
    'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7.2,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.65,
    'axes.edgecolor': INK, 'text.color': INK, 'axes.labelcolor': INK,
    'xtick.color': INK, 'ytick.color': INK, 'xtick.major.size': 2.6,
    'ytick.major.size': 2.6, 'xtick.major.width': 0.65, 'ytick.major.width': 0.65,
    'xtick.major.pad': 2.5, 'ytick.major.pad': 2.5,
    'pdf.fonttype': 42, 'svg.fonttype': 'none', 'legend.frameon': False,
})


def save(fig, name, out, auditor):
    stem = out / name
    fig.canvas.draw()
    if auditor:
        auditor(fig, json_out=out / 'qa' / f'{name}.alignment.json',
                require_panel_labels=False, strict=True)
    fig.savefig(stem.with_suffix('.pdf'), dpi=600, transparent=True)
    fig.savefig(stem.with_suffix('.svg'), dpi=600, transparent=True)
    fig.savefig(stem.with_suffix('.png'), dpi=600, transparent=True)
    fig.savefig(stem.with_suffix('.tiff'), dpi=600, transparent=True,
                pil_kwargs={'compression': 'raw'})

    # Hide other panels while measuring and exporting each panel separately.
    panel_dir = out / 'individual_panels'
    panel_dir.mkdir(exist_ok=True)
    for index, ax in enumerate(fig.axes):
        for other in fig.axes:
            other.set_visible(other is ax)
        fig.canvas.draw()
        bbox = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(
            fig.dpi_scale_trans.inverted()).padded(0.05)
        panel_stem = panel_dir / f'{name}_{chr(ord("a") + index)}'
        for extension in ('.pdf', '.svg', '.png', '.tiff'):
            options = {'pil_kwargs': {'compression': 'raw'}} if extension == '.tiff' else {}
            fig.savefig(panel_stem.with_suffix(extension), dpi=600, transparent=True,
                        bbox_inches=bbox, **options)
    plt.close(fig)


def read_data(source):
    data = pd.read_csv(source / 'Figure1_data_used.csv')
    if set(data['assay']) != {'PAMPA'}:
        raise ValueError('The plotted source table must contain eligible PAMPA pairs only.')
    if set(data['category']) != set(CATEGORIES) or data.duplicated(['id_a', 'id_b']).any():
        raise ValueError('Check pair uniqueness and edit categories.')
    exp = data['experimental_delta'].to_numpy()
    pred = data['predicted_delta'].to_numpy()
    if not np.isfinite([exp, pred]).all() or not np.allclose(abs(pred-exp), data['delta_absolute_error']):
        raise ValueError('Check the predicted and experimental differences and their absolute error.')
    return data


def direction_bootstrap(data, masks):
    neighbors = {}
    for a, b in zip(data['id_a'], data['id_b']):
        neighbors.setdefault(a, []).append(b)
        neighbors.setdefault(b, []).append(a)
    components = {}
    for root in neighbors:
        if root in components:
            continue
        stack = [root]
        components[root] = root
        while stack:
            for node in neighbors[stack.pop()]:
                if node not in components:
                    components[node] = root
                    stack.append(node)
    groups, labels = pd.factorize(data['id_a'].map(components))
    correct = np.sign(data['experimental_delta']) == np.sign(data['predicted_delta'])
    rng = np.random.default_rng(2026)
    draws = rng.integers(len(labels), size=(2000, len(labels)))
    estimates = []
    for mask in masks:
        totals = np.bincount(groups[mask], minlength=len(labels))
        hits = np.bincount(groups[mask & correct], minlength=len(labels))
        boot_totals = totals[draws].sum(axis=1)
        interval = np.percentile(hits[draws].sum(axis=1)[boot_totals > 0] / boot_totals[boot_totals > 0], [2.5, 97.5])
        estimates.append((int(hits.sum()), int(totals.sum()), interval))
    return estimates, len(labels)


def draw_metrics(data, out, auditor):
    exp = data['experimental_delta'].to_numpy()
    pred = data['predicted_delta'].to_numpy()
    error = pred - exp
    valid = exp != 0
    correct = exp * pred > 0
    fig, axes = plt.subplots(2, 2, figsize=(180/25.4, 128/25.4))
    fig.subplots_adjust(left=0.195, right=0.977, bottom=0.079, top=0.951, wspace=0.30, hspace=0.43)
    a, b, c, d = axes.flat

    limit = max(abs(exp).max(), abs(pred).max()) + 0.16
    lim = [-limit, limit]
    a.axhline(0, color=FAINT, lw=0.55)
    a.axvline(0, color=FAINT, lw=0.55)
    a.plot(lim, lim, '--', lw=0.8, color='#858e95')
    slope, intercept = np.polyfit(exp, pred, 1)
    fit_x = np.array([exp.min(), exp.max()])
    a.plot(fit_x, intercept + slope*fit_x, color=TEAL, lw=1.05)
    a.scatter(exp[correct], pred[correct], s=11, c=TEAL, alpha=0.48, linewidths=0)
    a.scatter(exp[valid & ~correct], pred[valid & ~correct], s=12, c=RUST, marker='x', linewidths=0.65, alpha=0.82)
    a.scatter(exp[~valid], pred[~valid], s=12, facecolors='white', edgecolors='#555e65', linewidths=0.65)
    a.set(xlim=lim, ylim=lim, xticks=np.arange(-3, 4), yticks=np.arange(-3, 4),
          xlabel='Measured Δlog₁₀(P)', ylabel='Predicted Δlog₁₀(P)')
    pearson = data['experimental_delta'].corr(data['predicted_delta'], method='pearson')
    rho = data['experimental_delta'].corr(data['predicted_delta'], method='spearman')
    a.text(.035, .95, f'n = {len(data)} pairs\nPearson r = {pearson:.3f}\nSpearman ρ = {rho:.3f}\nFit slope = {slope:.2f}',
           transform=a.transAxes, va='top', fontsize=7, linespacing=1.25)
    a.legend(handles=[Line2D([], [], color='#858e95', ls='--', lw=.8, label='Identity'),
                      Line2D([], [], ls='', color=RUST, marker='x', markersize=4, label='Sign mismatch')],
             loc='lower right', handlelength=1.6, borderaxespad=.4, labelspacing=.38)

    pair_mean = (pred + exp) / 2
    bias = error.mean()
    lower, upper = bias + np.array([-1, 1]) * 1.96 * error.std(ddof=1)
    b.scatter(pair_mean, error, s=11, c=TEAL, alpha=0.48, linewidths=0)
    for y, color, style in [(bias, TEAL, '-'), (lower, '#858e95', '--'), (upper, '#858e95', '--')]:
        b.axhline(y, color=color, lw=.85, ls=style, zorder=1)
    b.set(xlim=(-3.05, 2.58), ylim=(-1.65, 2.44), xticks=range(-3, 3),
          yticks=[-1.5, -1, -.5, 0, .5, 1, 1.5, 2],
          xlabel='Mean of both Δlog₁₀(P) estimates', ylabel='Predicted − measured Δlog₁₀(P)')
    b.text(.964, .94, f'Bias = {bias:+.3f}\n95% LoA: {lower:+.3f} to {upper:+.3f}',
           transform=b.transAxes, va='top', ha='right', fontsize=7.5, linespacing=1.30)

    groups = [data.loc[data['category'] == key, 'delta_absolute_error'].to_numpy() for key in CATEGORIES]
    rows = np.arange(len(groups))[::-1]
    rng = np.random.default_rng(88)
    for y, values in zip(rows, groups):
        c.scatter(values, y + rng.uniform(-.21, .21, len(values)), s=9, c=TEAL, alpha=.30, linewidths=0, zorder=3)
    c.boxplot(groups, positions=rows, vert=False, widths=.45, showfliers=False, patch_artist=True,
              boxprops={'edgecolor': TEAL, 'facecolor': '#eaf2f4', 'linewidth': .7},
              whiskerprops={'color': TEAL, 'linewidth': .7}, capprops={'color': TEAL, 'linewidth': .7},
              medianprops={'color': INK, 'linewidth': 1.0}, zorder=2)
    c.set(xlim=(-.04, 2.38), ylim=(-.53, 4.56), xticks=np.arange(0, 2.1, .5), yticks=rows,
          yticklabels=[f'{label} ({len(values)})' for label, values in zip(CATEGORIES.values(), groups)],
          xlabel='Absolute prediction error in Δlog₁₀(P)')
    c.spines['left'].set_visible(False)
    c.tick_params(axis='y', length=0, pad=4)
    c.grid(axis='x', color=FAINT, lw=.55, zorder=0)

    masks = [valid, valid & (abs(exp) < .5), valid & (abs(exp) >= .5)]
    estimates, num_clusters = direction_bootstrap(data, masks)
    for y, label, (hits, n, interval) in zip([2, 1, 0], ['All nonzero changes', '0 < |measured Δ| < 0.5', '|measured Δ| ≥ 0.5'], estimates):
        rate = hits/n
        d.hlines(y, *interval, color=TEAL, lw=1.05)
        d.plot(rate, y, 'o', color=TEAL, markersize=4.3)
        d.text(.459, y+.27, label, va='center', fontsize=7.5)
        d.text(1.016, y+.27, f'{hits}/{n} ({rate:.1%})', ha='right', va='center', fontsize=7.5, weight='bold')
    d.set(xlim=(.45, 1.03), ylim=(-.41, 2.56), xticks=np.arange(.5, 1.01, .1), yticks=[],
          xlabel='Direction agreement')
    d.spines['left'].set_visible(False)
    d.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    save(fig, 'Figure1_PAMPA_matched_pairs', out, auditor)
    return num_clusters


def draw_structures(data, source, out, auditor):
    molecule_dir = out / 'individual_molecules'
    molecule_dir.mkdir(exist_ok=True)
    fig, axes = plt.subplots(3, 1, figsize=(180/25.4, 180/25.4))
    fig.subplots_adjust(left=.067, right=.957, bottom=.025, top=.975, hspace=.18)
    axis_w, axis_h = axes[0].get_position().size * fig.get_size_inches()
    # Atom indices refer to the SMILES of the three specified pairs.
    highlights = [([10], [10]), ([15], [15, 16]), ([49], list(range(49, 56)))]
    expected_edits = ['L -> [dL]', 'L -> [meL]', 'A -> F']
    for index, (ax, (a, b, title, edit)) in enumerate(zip(axes, EXAMPLES)):
        row = data.loc[(data['id_a'] == a) & (data['id_b'] == b)].squeeze()
        if row['edit'] != expected_edits[index]:
            raise ValueError(f'Unexpected edit for pair {a}–{b}; check the highlighted atoms.')
        molecules = [Chem.MolFromSmiles(row['smiles_a']), Chem.MolFromSmiles(row['smiles_b'])]
        if any(mol is None for mol in molecules):
            raise ValueError(f'Invalid SMILES for pair {a}–{b}.')
        AllChem.Compute2DCoords(molecules[0])
        AllChem.GenerateDepictionMatching2DStructure(molecules[1], molecules[0], acceptFailure=True)
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.set_axis_off()
        ax.text(0, .82, edit, fontsize=8, weight='bold')
        ax.text(0, .70, f'Measured Δ   {row.experimental_delta:+.2f}', fontsize=7.4)
        ax.text(0, .59, f'Predicted Δ  {row.predicted_delta:+.2f}', fontsize=7.4)
        ax.text(0, .25, 'Local detail', fontsize=7.4, color=RUST, weight='bold')
        for j, (center, ident, mol) in enumerate(zip([.432, .825], [a, b], molecules)):
            atoms = highlights[index][j]
            if max(atoms) >= mol.GetNumAtoms():
                raise ValueError(f'Invalid highlight indices for peptide {ident}.')
            bonds = [bond.GetIdx() for bond in mol.GetBonds()
                     if bond.GetBeginAtomIdx() in atoms and bond.GetEndAtomIdx() in atoms]
            drawer = Draw.MolDraw2DCairo(900, 620)
            drawer.drawOptions().bondLineWidth = 2
            drawer.drawOptions().clearBackground = False
            color = (0.95, 0.48, 0.36)
            drawer.DrawMolecule(mol, highlightAtoms=atoms, highlightBonds=bonds,
                                highlightAtomColors={i: color for i in atoms},
                                highlightBondColors={i: color for i in bonds})
            points = [drawer.GetDrawCoords(i) for i in atoms]
            drawer.FinishDrawing()
            depiction = Image.open(io.BytesIO(drawer.GetDrawingText())).convert('RGBA')
            molecule_name = f'case_{index + 1}_ID_{ident}'
            molecule_options = dict(highlightAtoms=atoms, highlightBonds=bonds,
                                    highlightAtomColors={i: color for i in atoms},
                                    highlightBondColors={i: color for i in bonds})
            for drawer_class, extension in ((Draw.MolDraw2DCairo, '.png'),
                                            (Draw.MolDraw2DSVG, '.svg')):
                single = drawer_class(1800, 1500)
                single.drawOptions().bondLineWidth = 7.0
                single.drawOptions().fixedFontSize = 52
                single.drawOptions().clearBackground = False
                single.DrawMolecule(mol, **molecule_options)
                single.FinishDrawing()
                content = single.GetDrawingText()
                if extension == '.svg':
                    (molecule_dir / f'{molecule_name}.svg').write_text(content, encoding='utf-8')
                else:
                    standalone = Image.open(io.BytesIO(content)).convert('RGBA')
                    standalone.save(molecule_dir / f'{molecule_name}.png', dpi=(600, 600))
                    standalone.save(molecule_dir / f'{molecule_name}.tiff', dpi=(600, 600),
                                    compression='raw')
                    single_fig = plt.figure(figsize=(3, 2.5))
                    single_ax = single_fig.add_axes((0, 0, 1, 1))
                    single_ax.imshow(standalone, aspect='equal')
                    single_ax.set_axis_off()
                    single_fig.savefig(molecule_dir / f'{molecule_name}.pdf', dpi=600,
                                       transparent=True)
                    plt.close(single_fig)
            # Both main structures and detail insets use equal physical x/y scales.
            w = .25
            h = w * axis_w / axis_h * depiction.height / depiction.width
            ax.imshow(depiction, extent=(center-w/2, center+w/2, .72-h/2, .72+h/2),
                      aspect='auto', interpolation='lanczos')
            ax.text(center, .40, f'ID {ident}', ha='center', fontsize=7.3)
            x0 = max(0, int(min(p.x for p in points) - 115))
            y0 = max(0, int(min(p.y for p in points) - 115))
            x1 = min(depiction.width, int(max(p.x for p in points) + 115))
            y1 = min(depiction.height, int(max(p.y for p in points) + 115))
            detail = depiction.crop((x0, y0, x1, y1))
            detail_scale = min(.20*axis_w/detail.width, .30*axis_h/detail.height)
            dw = detail.width * detail_scale / (2*axis_w)
            dh = detail.height * detail_scale / (2*axis_h)
            ax.imshow(detail, extent=(center-dw, center+dw, .17-dh, .17+dh),
                      aspect='auto', interpolation='lanczos')
        ax.annotate('', xy=(.666, .72), xytext=(.59, .72),
                    arrowprops={'arrowstyle': '->', 'color': INK, 'lw': .85})
    save(fig, 'FigureS_PAMPA_structural_examples', out, auditor)


def draw_case_changes(data, out):
    out.mkdir(parents=True, exist_ok=True)
    colors = ['#5884aa', '#dc9a77']
    label_colors = ['#245c91', '#ad4e26']
    for index, (a, b, _, _) in enumerate(EXAMPLES, start=1):
        row = data.loc[(data['id_a'] == a) & (data['id_b'] == b)].squeeze()
        values = [float(row['experimental_delta']), float(row['predicted_delta'])]
        extent = max(0.2, np.ceil((max(abs(value) for value in values) + 0.05) / 0.2) * 0.2)
        fig, ax = plt.subplots(figsize=(2.25, 2.25))
        fig.subplots_adjust(left=.22, right=.95, bottom=.18, top=.79)
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#dfe5eb', linewidth=.7)
        ax.axhline(0, color='#8794a0', linewidth=.8)
        ax.bar([0, 1], values, width=.58, color=colors, zorder=3)
        ax.set_xticks([0, 1], ['Measured', 'Predicted'])
        ax.set_xlim(-.55, 1.55)
        ax.set_ylim((0, extent) if min(values) >= 0 else (-extent, 0))
        ax.yaxis.set_major_locator(MultipleLocator(.2))
        ax.tick_params(axis='x', colors='black', labelsize=9, length=0, pad=5)
        ax.tick_params(axis='y', colors='black', labelsize=9, length=0, pad=4)
        ax.spines['left'].set_color('#8794a0')
        ax.spines['bottom'].set_color('#8794a0')
        ax.set_title('Permeability change', fontsize=10.5, color='black', pad=14)
        for x, value, color in zip([0, 1], values, label_colors):
            offset = 14 if index == 2 and x == 0 else 5
            ax.annotate(f'{value:+.2f}', (x, value), xytext=(0, offset if value >= 0 else -offset),
                        textcoords='offset points', ha='center',
                        va='bottom' if value >= 0 else 'top', color=color,
                        fontsize=10, weight='bold')
        stem = out / f'case_{index}_permeability_change'
        for extension in ('.pdf', '.svg', '.png', '.tiff'):
            options = {'pil_kwargs': {'compression': 'raw'}} if extension == '.tiff' else {}
            fig.savefig(stem.with_suffix(extension), dpi=600, transparent=True, **options)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', type=Path, default=SOURCE)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    parser.add_argument('--audit-dir', type=Path, help='Directory containing audit_panel_alignment.py')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    auditor = None
    if args.audit_dir:
        sys.path.insert(0, str(args.audit_dir.resolve()))
        from audit_panel_alignment import require_matplotlib_panel_alignment
        auditor = require_matplotlib_panel_alignment
        (args.output_dir / 'qa').mkdir(exist_ok=True)
    data = read_data(args.source_dir)
    clusters = draw_metrics(data, args.output_dir, auditor)
    draw_structures(data, args.source_dir, args.output_dir, auditor)
    draw_case_changes(data, args.output_dir / 'individual_molecules')
    print(f'Plotted {len(data)} PAMPA pairs across {clusters} connected components.')


if __name__ == '__main__':
    main()
