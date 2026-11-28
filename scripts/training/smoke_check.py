"""Tiny real CPU end-to-end check, including CFVR/LCMD, reload and evaluation.

Uses a restricted real-data oracle and two-member, two-epoch fits. The restricted
oracle is for integration verification only; it is not a benchmark experiment.
"""
import argparse
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
from _experiment import ROOT, load_config, prepare_training


def main():
    import torch
    import numpy as np
    from training_data import LabelOracle
    from mfip import load_run
    from mfip.active_learning import run_active_learning, CostModel, SelectionConfig, ActiveLearningConfig
    from mfip import InferenceConfig
    from evaluate import evaluate_run, MemberPrediction
    from mfip.training import evaluate_ensemble
    from plot_active_learning import plot_runs
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    torch.set_num_threads(1)
    settings=load_config()
    benchmark, _, records, validation, model, training=prepare_training(settings,pilot=True)
    initial_ids={r['structure_id'] for r in records}
    species=set(model.species)
    candidates=[r for r in benchmark.geometries()
                if set(r['atomic_numbers']) <= species and r['structure_id'] not in initial_ids]
    candidates=sorted(candidates,key=lambda r:(r['nsites'],r['structure_id']))[:4]
    if len(candidates)<2 or not validation: raise ValueError('Insufficient pilot data')
    geometry={r['structure_id']: {k:r[k] for k in
              ('structure_id','nsites','atomic_numbers','positions','cell','pbc')}
              for r in records+candidates}
    stored=benchmark._labels('acquisition_pool')
    labels={sid:stored[sid] for sid in geometry}
    cost=CostModel(method='uniform')
    context={'run_id':'integration_pilot'}
    def factory(run_id=None, cost_model=cost, budget=None, initialize_seed=True):
        oracle=LabelOracle(list(geometry.values()),labels,cost_model=cost_model,budget=budget,context=context)
        if initialize_seed:
            oracle.query_batch([(sid,f) for sid in sorted(initial_ids) for f in ('pbe','r2scan')])
        return oracle
    oracle=factory()
    result=run_active_learning(oracle,validation,model_config=model,
        normalization_config=settings.normalization_config,training_config=training,
        inference_config=InferenceConfig(device='cpu',prediction_batch_size=2,embedding_batch_size=2),
        selection_config=SelectionConfig(k=1),loop_config=ActiveLearningConfig(rounds=1),run_dir=args.output)
    assert result['status']=='completed', result['status']
    assert len(result['rounds'])==2
    assert len(result['rounds'][0]['selected_queries'])==1
    assert result['rounds'][1]['training_record_count']==len(records)+1
    loaded=load_run(args.output/'round_1',device='cpu')
    loaded.restore_oracle(factory)
    class PilotBenchmark:
        make_oracle=staticmethod(factory)
        def validation_records(self): return validation
        def final_test_records(self): return validation
    with patch('training_data.Benchmark',return_value=PilotBenchmark()):
        rows=evaluate_run(args.output,all_rounds=True)
    assert len(rows)==6
    assert all(np.isfinite(r['r2scan_force_eV_A_mae']) for r in rows)
    # Member evaluator agrees with the actual ensemble-member arrays.
    pred=loaded.ensemble.predict(validation)
    for i,member in enumerate(loaded.ensemble.members):
        one=MemberPrediction(member).predict(validation)
        np.testing.assert_allclose(one['energy_mean'],pred['energy_members'][i],rtol=1e-5,atol=1e-5)
        np.testing.assert_allclose(one['forces_mean'],pred['forces_members'][i],rtol=1e-5,atol=1e-5)
    figure=plot_runs([args.output])
    figure.savefig(args.output/'smoke_validation.png',dpi=120)
    print('PASS: two fresh fits, CFVR + weighted LCMD, final labels, reload, oracle replay, member evaluation and plot')

if __name__=='__main__': main()
