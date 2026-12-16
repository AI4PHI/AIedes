"""Counter figures of the paper and SI, from a completed experiment (no training).

    PYTHONPATH=src python -m experiments.counter.img_for_paper.make_figures --regenerate

Before plotting, the script checks that the inference code and the observed
inputs are those recorded in results/experiment.json. Figures are written to
results/figures/; a previous version is moved to results/../figure_versions/.
"""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import shutil
import tempfile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from AIedes.utils.counter_experiment import complete, mark_complete, write_json, read_json, digest, ROOT
from .make_ablation import make_ablation
from .make_scatter import make_scatter
from .make_timeseries import make_timeseries

# Source files changed after the experiment without changing its results, with their current sha256.
# counter_train.py: optional num_threads argument (default 1, the value fixed during the experiment).
ACCEPTED_CHANGES = {
    'src/AIedes/train/counter_train.py': '998be81b11f6fe8b6d75aa7d22c86fa74af3e92587d85c372c7f000f989353bc',
}

NOTES = {
    'nn_results_by_dropout*.pdf': 'All screened configurations; mean +/- SE across the five trap folds; no performance filtering.',
    'window_sensitivity.pdf': 'WMSLE only; architectures and dropout rates averaged within each fold, then mean +/- SE across folds.',
    'R2_scatter_plot.pdf': 'Held-out-trap predictions (mean of five seeds) on raw and log1p scales, with fitted and equality lines.',
    'most_populated_traps_time_series.pdf': 'Nine AIMSurv traps (held-out seed ensembles, 2020) and three VectorNet traps (25 fold/seed models, 2021); ISO weeks on a shared June-December axis, centred three-week smoothing.',
    'bland_altman_test.pdf': 'Held-out-trap predictions; mean difference +/- 1.96 SD.',
}


def check_inputs(experiment):
    for relative, sha in experiment['code'].items():
        if relative.startswith('src/') and digest(ROOT / relative) not in (sha, ACCEPTED_CHANGES.get(relative)):
            raise ValueError(f'Inference source changed: {relative}')
    for key in ('weekly_data', 'external_data'):
        path = Path(experiment['config'][key])  # absolute path on the machine that ran the experiment
        if not path.is_file():
            path = Path(__file__).resolve().parents[1] / 'data' / path.name
        if digest(path) != experiment['inputs'][key]:
            raise ValueError(f'Observed input changed: {key}')


def make_figures(output, experiment_id, regenerate=False):
    output = Path(output).resolve()
    experiment = read_json(output / 'experiment.json')
    if experiment['experiment_id'] != experiment_id:
        raise ValueError('Experiment identity differs')
    stages = ('reports', 'evaluation', 'selection', 'data_audit')
    for stage in stages:
        if not complete(output / stage, experiment_id):
            raise ValueError(f'Complete {stage} before figures')
    folder = output / 'figures'
    if folder.exists() and complete(folder, experiment_id) and not regenerate:
        return
    check_inputs(experiment)
    selected = read_json(output / 'selection/selected.json')['main']
    if selected['loss'] != 'WMSLE':
        raise ValueError('Main prediction figures require the selected WMSLE model')
    with tempfile.TemporaryDirectory(prefix='.figures-', dir=output) as temporary:
        staging = Path(temporary)
        for generate in (make_ablation, make_scatter, make_timeseries):
            print(f'Generating {generate.__name__} with model {selected["id"]}', flush=True)
            with plt.rc_context(rc=matplotlib.rcParamsDefault):
                generate(output, staging)
        write_json(staging / 'figure_notes.json', {'selected_model': selected, **NOTES})
        source_dir = Path(__file__).parent
        sources = list(source_dir.glob('*.py')) + [p for p in (source_dir / 'assets').rglob('*') if p.is_file()]
        for source in sources:
            target = staging / 'source_snapshot' / source.relative_to(source_dir)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        write_json(staging / 'figure_provenance.json', {
            'experiment_id': experiment_id,
            'generated_at_utc': datetime.now(timezone.utc).isoformat(),
            'selected_model': selected,
            'plotting_sources': {str(p.relative_to(source_dir)): digest(p) for p in sources},
            'verified_stage_manifests': {stage: digest(output / stage / 'done.json') for stage in stages}})
        inventory = [str(p.relative_to(staging)) for p in staging.rglob('*') if p.is_file()]
        mark_complete(staging, experiment_id, inventory)
        if folder.exists():
            archive = output.parent / 'figure_versions' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
            archive.parent.mkdir(exist_ok=True)
            folder.rename(archive)
            print(f'Previous figures moved to {archive}', flush=True)
        shutil.move(str(staging), folder)
    print(f'Figures ready: {folder}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1] / 'results')
    parser.add_argument('--regenerate', action='store_true')
    args = parser.parse_args()
    make_figures(args.output, read_json(args.output / 'experiment.json')['experiment_id'], args.regenerate)
