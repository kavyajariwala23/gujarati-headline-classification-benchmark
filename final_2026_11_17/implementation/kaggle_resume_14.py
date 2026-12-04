"""Kaggle notebook launch cell for the 14 encoder jobs missing on 17 Nov 2026.

Run after the setup and checkpoint-cleanup cells. It does not alter the frozen
schedule, source data, validation policy, or test selection rule.
"""

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path


root = Path('/kaggle/working/shc_work')
script = root / 'runner/colab_sweep.py'
s = script.read_text(encoding='utf-8')
nl = chr(10)
if '--skip-jobs' not in s:
    anchor = '    parser.add_argument("--bundle", type=Path, required=True)' + nl
    assert s.count(anchor) == 1
    s = s.replace(anchor, anchor + '    parser.add_argument("--skip-jobs", nargs="*", default=[])' + nl)
    anchor = '        output_path = args.results_dir / f"{stem}_test.json"' + nl
    assert s.count(anchor) == 1
    s = s.replace(anchor, nl.join(['        if stem in args.skip_jobs:', '            continue', '']) + anchor)
    script.write_text(s, encoding='utf-8')
assert '--drop-checkpoint-after-test' in s
assert 'if stem in args.skip_jobs:' in s
print('runner_sha256', hashlib.sha256(script.read_bytes()).hexdigest(), flush=True)

schedule = json.loads((root / 'runner/encoder_sweep_schedule.json').read_text(encoding='utf-8'))


def stem(job):
    return f"{job['model']}_seed{job['seed']}_budget{round(100*job['fraction']):03d}"


def launch(label, seed, gpu, keep):
    scheduled = [j for j in schedule['jobs'] if j['seed'] == seed]
    all_stems = [stem(j) for j in scheduled]
    assert set(keep).issubset(all_stems), label
    skip = [name for name in all_stems if name not in keep]
    result_dir = Path(f'/kaggle/working/shc_results_{label}')
    job_root = Path(f'/kaggle/working/shc_jobs_{label}')
    archive = Path(f'/kaggle/working/shc_results_{label}.zip')
    log = Path(f'/kaggle/working/shc_resume_{label}.log')
    handle = log.open('w', encoding='utf-8')
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = str(gpu)
    cmd = [sys.executable, str(script), '--project', str(root / 'project'),
           '--runner-dir', str(root / 'runner'), '--results-dir', str(result_dir),
           '--job-root', str(job_root), '--max-new-jobs', str(len(keep)),
           '--seeds', str(seed), '--drop-checkpoint-after-test', '--bundle',
           str(archive), '--skip-jobs', *skip]
    process = subprocess.Popen(cmd, env=env, stdout=handle,
                               stderr=subprocess.STDOUT, start_new_session=True)
    print('STARTED', label, 'GPU', gpu, 'PID', process.pid,
          'planned_new', len(keep), flush=True)
    return process, handle


def watch(processes):
    while any(process.poll() is None for process, _ in processes.values()):
        for label, (process, _) in processes.items():
            log = Path(f'/kaggle/working/shc_resume_{label}.log')
            lines = log.read_text(encoding='utf-8', errors='replace').splitlines() if log.exists() else []
            milestones = [line for line in lines if line.startswith(('START ', 'RESULT ', 'COMPLETE_BATCH'))
                          or 'validation_macro_f1=' in line]
            print('STATUS', time.strftime('%H:%M:%S'), label, process.poll(),
                  milestones[-1] if milestones else 'loading', flush=True)
        time.sleep(120)
    for label, (process, handle) in processes.items():
        handle.close()
        print('FINISHED', label, 'returncode', process.returncode, flush=True)
    assert all(process.returncode == 0 for process, _ in processes.values())


phase_one = {}
for seed, gpu in ((42, 0), (2025, 1)):
    label = str(seed)
    phase_one[label] = launch(label, seed, gpu, {f'mbert_seed{seed}_budget100'})
watch(phase_one)

phase_two = {
    '13_indicbertv2': launch('13_indicbertv2', 13, 0,
                           {stem(j) for j in schedule['jobs'] if j['seed'] == 13 and j['model'] == 'indicbertv2'}),
    '13_mbert': launch('13_mbert', 13, 1,
                       {stem(j) for j in schedule['jobs'] if j['seed'] == 13 and j['model'] == 'mbert'}),
}
watch(phase_two)
print('ALL_14_MISSING_JOBS_FINISHED', flush=True)
