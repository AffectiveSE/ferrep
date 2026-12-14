"""Tests of the final benchmark and of the measured costs."""
import copy
import fcntl
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import test_phased_budget as fixtures
from ferrep import prior_cost
from ferrep.final_budget import create, decision
from ferrep.final_report import audit, audit_report, compare
from ferrep.final_run import execute, close_interrupted
from ferrep.storage import ContractError, digest, read, seal, unseal, write


def synthetic_cost(group, seconds, bound, shared=None):
    """Explicit fake timing fixture, never exported as scientific evidence."""
    return dict(schema=prior_cost.SCHEMA, group=group,
                purpose='shared_preparation' if shared is None else 'method_measurement',
                identity={'synthetic_test_only': True}, maximum=3600,
                prior_costs=[] if shared is None else [dict(id=digest(shared), seconds=prior_cost.total(shared))],
                sessions=[dict(id=group, previous=None, started_unix=1., state='complete', seconds=seconds,
                               command_sha256='0' * 64, returncode=0,
                               bindings=[dict(kind=k, sha256=v) for k, v in sorted(bound)])])


class PublicFinalTests(unittest.TestCase):
    def setUp(self):
        self.f = fixtures.PhasedBudgetTests('test_all_training_before_any_test_and_stored_reference_only')
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)
        # Arbitrary dataset names; no built-in list of datasets or FER models.
        spec = read(self.f.spec)
        for entry, name in zip(spec['datasets'], ('alpha', 'beta', 'gamma')):
            entry['name'] = name
        write(self.f.spec, spec, replace=True)
        write(self.f.bounds, {e['name']: dict(minimum=1, ceiling=2) for e in spec['datasets']}, replace=True)
        i = unseal(read(self.f.alloc))['inputs']
        shared = synthetic_cost('shared', sum(e['preparation']['charged_seconds'] for e in i['datasets']) + 2,
                                {('preparation', digest(e['preparation'])) for e in i['datasets']})
        own = synthetic_cost('toy', sum(c['charged_seconds'] for c in i['checks'] + i['calibrations']) + 3,
                             {('check', digest(c)) for c in i['checks']}
                             | {('calibration', digest(c)) for c in i['calibrations']}, shared)
        self.shared = self.f.root / 'shared.json'
        self.own = self.f.root / 'own.json'
        self.plan = self.f.root / 'final-plan.json'
        write(self.shared, seal(shared))
        write(self.own, seal(own))
        self.create()

    def create(self, **kw):
        options = dict(spec_path=self.f.spec, bounds_path=self.f.bounds, check_paths=[self.f.check],
                       calibration_paths=self.f.calibrations, shared_cost_path=self.shared, method_cost_path=self.own,
                       output=self.plan)
        options.update(kw)
        return create(**options)

    def run_final(self, **kw):
        opts = dict(spec_path=self.f.spec, plan_path=self.plan,
                    adapter_path=self.f.adapter, adapter_class='Model', output=self.f.out)
        opts.update(kw)
        return execute(**opts)

    def test_generic_complete_cost_and_read_only_comparison(self):
        self.assertEqual(self.run_final()['status'], 'complete')
        v = audit(self.f.out / 'report.json')
        self.assertEqual([e['name'] for e in v['results']], ['alpha', 'beta', 'gamma'])
        d = v['job']['plan']['decision']
        self.assertEqual(v['total_charged_seconds'], d['shared_preparation_seconds'] + d['method_measurement_seconds'] +
                         d['planning_seconds'] + sum(s['charged_seconds'] for s in v['ledger']['sessions']))
        self.assertEqual((self.f.root / 'trace.txt').read_text().splitlines(),
                         ['train 1', 'train 2'] * 3 + ['test'] * 3)
        original = (self.f.out / 'report.json').read_bytes()
        with self.assertRaisesRegex(ContractError, 'resume'):
            self.run_final()
        self.assertTrue(self.run_final(resume=True)['reused'])
        self.assertEqual(original, (self.f.out / 'report.json').read_bytes())
        other = self.f.root / 'another'
        self.assertEqual(self.run_final(output=other)['status'], 'complete')
        self.f.adapter.unlink()
        for e in self.f.entries:
            shutil.rmtree(e['cache'])
        self.assertEqual(compare([self.f.out / 'report.json', other / 'report.json'])['status'], 'compatible')
        for cmd, args in [('audit', [str(self.f.out / 'report.json')]),
                          ('compare', [str(self.f.out / 'report.json'), str(other / 'report.json')])]:
            proc = subprocess.run([sys.executable, '-m', 'ferrep', cmd, *args], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_resume_failure_and_barrier_never_retrain(self):
        self.assertEqual(self.run_final(max_epochs=1)['status'], 'paused')
        self.assertFalse((self.f.out / 'barrier.json').exists())
        from ferrep import final_run
        original = final_run.run

        def fail(**kw):
            if kw['phase'] == 'test':
                raise ContractError('simulated test failure')
            return original(**kw)
        with patch('ferrep.final_run.run', side_effect=fail):
            self.assertEqual(self.run_final(resume=True)['status'], 'failed')
        gate = (self.f.out / 'barrier.json').read_bytes()
        trace = (self.f.root / 'trace.txt').read_text()
        self.assertEqual(self.run_final(resume=True)['status'], 'complete')
        self.assertEqual(gate, (self.f.out / 'barrier.json').read_bytes())
        self.assertEqual((self.f.root / 'trace.txt').read_text(), trace + 'test\n' * 3)
        self.assertIn('failed', [s['state'] for s in audit(self.f.out / 'report.json')['ledger']['sessions']])

    def test_cost_binding_failure_reset_and_low_budget(self):
        p = unseal(read(self.plan))
        d = p['decision']
        i = p['inputs']
        nested = sum(e['preparation']['charged_seconds'] for e in i['datasets']) + \
            sum(c['charged_seconds'] for c in i['checks'] + i['calibrations'])
        self.assertAlmostEqual(d['prior_charged_seconds'], nested + 5 + i['planning_seconds'])
        for mutation in ('missing', 'wrong_shared', 'duplicate', 'unclosed', 'too_small'):
            b = copy.deepcopy(p['outer_ledgers'])
            if mutation == 'missing':
                b['method']['sessions'][0]['bindings'] = []
            if mutation == 'wrong_shared':
                b['method']['prior_costs'][0]['id'] = '0' * 64
            if mutation == 'duplicate':
                b['method']['sessions'][0]['id'] = b['shared']['sessions'][0]['id']
            if mutation == 'unclosed':
                b['method']['sessions'][0].update(state='running', seconds=None)
            if mutation == 'too_small':
                b['method']['sessions'][0]['seconds'] = 0.
            with self.assertRaises(ContractError):
                decision(i, b)
        b = copy.deepcopy(p['outer_ledgers'])
        b['method']['sessions'][0]['seconds'] = 3500.
        self.assertEqual(decision(i, b)['status'], 'infeasible')

    def test_interruption_reservation_and_identity_refusal(self):
        self.run_final(max_epochs=1)
        with self.assertRaisesRegex(ContractError, 'class'):
            self.run_final(resume=True, adapter_class='Other')
        ledger = read(self.f.out / 'ledger.json')
        ledger['sessions'][-1]['charged_seconds'] = 2000.
        write(self.f.out / 'ledger.json', ledger, replace=True)
        self.assertEqual(self.run_final(resume=True)['status'], 'budget_exhausted')
        self.assertFalse((self.f.out / 'report.json').exists())
        sample = dict(sessions=[dict(started_unix=10, charged_seconds=None)])
        close_interrupted(sample, 20)
        self.assertEqual(sample['sessions'][0]['charged_seconds'], 20.)
        with self.assertRaises(ContractError):
            close_interrupted(dict(sessions=[dict(started_unix=20, charged_seconds=None)]), 10)

    def test_cache_overlap_and_lock_refused(self):
        with self.assertRaisesRegex(ContractError, 'cache'):
            self.run_final(output=Path(self.f.entries[0]['cache']) / 'output')
        with self.assertRaisesRegex(ContractError, 'cache'):
            self.create(output=Path(self.f.entries[0]['cache']) / 'forbidden.json')
        self.assertFalse((Path(self.f.entries[0]['cache']) / 'forbidden.json').exists())
        self.f.out.mkdir()
        with (self.f.out / '.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaisesRegex(ContractError, 'running'):
                self.run_final()

    def test_tampered_complete_report_and_selection_events(self):
        self.run_final()
        v = audit(self.f.out / 'report.json')
        for mutation in ('cost', 'early', 'selection', 'child', 'missing_selection', 'schema'):
            bad = copy.deepcopy(v)
            if mutation == 'cost':
                bad['total_charged_seconds'] -= 5
            elif mutation == 'early':
                bad['ledger']['events'].insert(0, dict(phase='test', dataset='alpha'))
            elif mutation == 'selection':
                bad['barrier']['selections'][0]['selection']['selected']['epoch'] = 99
            elif mutation == 'missing_selection':
                bad['ledger']['events'] = [e for e in bad['ledger']['events'] if e['phase'] != 'selection_frozen']
            elif mutation == 'schema':
                bad['schema'] = 'ferrep.final-benchmark.v1'
            else:
                bad['results'][0]['result']['metrics']['accuracy'] = .111
            with self.assertRaises(ContractError):
                audit_report(bad)

    def test_atomic_selection_event_recovery(self):
        from ferrep import final_run
        original = final_run.write

        def crash(path, value, **kw):
            if (Path(path).name == 'ledger.json' and value['events']
                    and value['events'][-1]['phase'] == 'selection_frozen'):
                raise KeyboardInterrupt('crash between selection and event')
            return original(path, value, **kw)
        with patch('ferrep.final_run.write', side_effect=crash), self.assertRaises(KeyboardInterrupt):
            self.run_final()
        self.assertEqual(self.run_final(resume=True)['status'], 'complete')
        audit(self.f.out / 'report.json')

    def test_legacy_read_compatibility_and_incompatible_comparison(self):
        from ferrep.final_budget_legacy import FINAL_POLICY, decision as old_decision
        self.run_final()
        v = audit(self.f.out / 'report.json')
        old = copy.deepcopy(v)
        p = old['job']['plan']
        i = copy.deepcopy(p['inputs'])
        i['planning_seconds'] = 0.
        outer = {k: dict(group=c['group'], sessions=[
            dict(id=s['id'], seconds=s['seconds'], started_unix=s['started_unix'], state='complete', stages=[])
            for s in c['sessions']]) for k, c in p['outer_ledgers'].items()}
        old['job']['plan'] = dict(schema='ferrep.final-plan.v1', policy=FINAL_POLICY,
                                  inputs=i, outer_ledgers=outer, decision=old_decision(i, outer))
        old['schema'] = 'ferrep.final-benchmark.v1'
        old['job']['run_id'] += 'historical'
        old['ledger']['job_id'] = digest(old['job'])
        old['barrier']['suite_job_id'] = digest(old['job'])
        old['total_charged_seconds'] = old['job']['plan']['decision']['prior_charged_seconds'] + \
            sum(s['charged_seconds'] for s in old['ledger']['sessions'])
        path = self.f.root / 'legacy.json'
        write(path, seal(old))
        before = path.read_bytes()
        audit(path)
        self.assertEqual(compare([path, self.f.out / 'report.json'])['status'], 'compatible')
        self.assertEqual(path.read_bytes(), before)
        destination = self.f.root / 'imported-cost.json'
        imported = prior_cost.import_preparation(reference=path, output=destination)
        self.assertEqual(imported['charged_seconds'], old['job']['plan']['decision']['shared_preparation_seconds'])
        cost = unseal(read(destination))
        prior_cost.audit(cost)
        bad = copy.deepcopy(cost)
        bad['sessions'][-1]['seconds'] += 1
        with self.assertRaisesRegex(ContractError, 'source ledger'):
            prior_cost.audit(bad)
        self.assertEqual(path.read_bytes(), before)
        # A new plan can bind the original cache proof and imported full charge.
        own = unseal(read(self.own))
        own['prior_costs'] = [dict(id=digest(cost), seconds=prior_cost.total(cost))]
        write(self.f.root / 'rebound-own.json', seal(own))
        self.assertEqual(self.create(shared_cost_path=destination, method_cost_path=self.f.root / 'rebound-own.json',
                                     output=self.f.root / 'reuse-plan.json')['status'], 'feasible')
        # v2 import preserves the exact cost identity, without translating it.
        current = self.f.root / 'current-import.json'
        prior_cost.import_preparation(reference=self.f.out / 'report.json', output=current)
        self.assertEqual(unseal(read(current)), v['job']['plan']['outer_ledgers']['shared'])
        with patch('ferrep.final_report.audit') as mocked, patch('ferrep.final_report.summary', return_value={}):
            # A different grouping/evaluation identity must suppress the numerical delta.
            other = copy.deepcopy(v)
            child = unseal(other['results'][0]['result'])
            child['protocol']['seed'] += 1
            other['results'][0]['result'] = seal(child)
            mocked.side_effect = [old, other]
            result = compare(['old', 'changed'])
            self.assertEqual(result['status'], 'incompatible')
            self.assertEqual(result['uar_differences_from_first'], [None])
        other = copy.deepcopy(v)
        child = unseal(other['results'][0]['result'])
        child['environment']['cpu'] = 'different-hardware'
        other['results'][0]['result'] = seal(child)
        with (patch('ferrep.final_report.audit', side_effect=[old, other]),
              patch('ferrep.final_report.summary', return_value={})):
            result = compare(['old', 'other'])
            self.assertEqual(result['status'], 'compatible')
            self.assertEqual(result['compatibility'][0]['cost'], 'incompatible')


class MeasuredCostTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def measure(self, command, **kw):
        opts = dict(output=self.root / 'cost', group='shared',
                    purpose='shared_preparation', command=command, maximum=60)
        opts.update(kw)
        return prior_cost.measure(**opts)

    def test_command_failure_and_retry_accumulate_without_reset(self):
        r = self.measure([sys.executable, '-c', 'raise SystemExit(4)'])
        self.assertEqual(r['status'], 'failed')
        first = r['charged_seconds']
        with self.assertRaises(ContractError):
            self.measure([sys.executable, '-c', 'pass'])
        r = self.measure([sys.executable, '-c', 'pass'], resume=True)
        self.assertEqual(r['status'], 'complete')
        self.assertGreater(r['charged_seconds'], first)
        value = unseal(read(self.root / 'cost/cost.json'))
        prior_cost.audit(value)
        self.assertEqual([s['state'] for s in value['sessions']], ['failed', 'complete'])
        bad = copy.deepcopy(value)
        bad['sessions'][0]['seconds'] -= 1
        with self.assertRaisesRegex(ContractError, 'unlinked'):
            prior_cost.audit(bad)

    def test_timeout_removes_descendant_with_new_session(self):
        marker = self.root / 'pid'
        child = ("import os,time;from pathlib import Path;"
                 f"Path({str(marker)!r}).write_text(str(os.getpid()));time.sleep(30)")
        parent = ("import subprocess,sys,time;"
                  f"subprocess.Popen([sys.executable,'-c',{child!r}],start_new_session=True);time.sleep(30)")
        with patch('ferrep.prior_cost.ALLOWANCE', .1):
            r = self.measure([sys.executable, '-c', parent], maximum=1)
        self.assertEqual(r['status'], 'budget_exhausted')
        self.assertTrue(marker.exists())
        self.assertFalse((Path('/proc') / marker.read_text()).exists())

    def test_bad_evidence_is_charged_and_prior_cost_reduces_allowance(self):
        r = self.measure([sys.executable, '-c', 'pass'], evidence=[('check', self.root / 'missing')])
        self.assertEqual(r['status'], 'failed')
        self.assertGreater(r['charged_seconds'], 0)
        r = self.measure([sys.executable, '-c', 'pass'], resume=True)
        before = prior_cost.total(unseal(read(self.root / 'cost/cost.json')))
        r = self.measure([sys.executable, '-c', 'raise RuntimeError("must not run")'], output=self.root / 'method',
                         purpose='method_measurement', group='my-external-method',
                         prior_paths=[self.root / 'cost/cost.json'], maximum=1)
        self.assertEqual(r['status'], 'budget_exhausted')
        self.assertGreaterEqual(r['including_prior_seconds'], before)

    def test_refused_cost_output_does_not_modify_cache(self):
        cache = self.root / 'read-only-cache'
        cache.mkdir()
        with self.assertRaisesRegex(ContractError, 'overlaps'):
            self.measure([sys.executable, '-c', 'pass'], output=cache / 'forbidden', evidence=[('preparation', cache)])
        self.assertEqual(list(cache.iterdir()), [])


class TwoTaskAPI2Tests(unittest.TestCase):
    def test_two_arbitrary_tasks_and_json_state_adapter(self):
        from test_prepared_run import fixture, ADAPTER
        from ferrep.calibration import execute as calibrate
        from ferrep.contracts import make_protocol
        from ferrep.prepared_inputs import load_metadata
        from ferrep.resources import environment
        from ferrep.runner import core_identity
        from ferrep.storage import file_hash
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter = root / 'outside.py'
            adapter.write_text(ADAPTER.replace('self.epochs=epoch',
                               'self.epochs=epoch\n        return ' + fixtures.WORKLOAD))
            entries = []
            receipts = []
            proofs = []
            for name in ('custom_one', 'custom_two'):
                cache = root / name
                fixture(cache, name=name)
                manifest, proof = load_metadata(cache)
                proofs.append(proof)
                protocol = root / (name + '.json')
                write(protocol, make_protocol(manifest, epochs=1, max_seconds=3600, evaluation_policy=fixtures.POLICY))
                entries.append(dict(name=name, cache=str(cache), protocol=str(protocol)))
                r = calibrate(cache_path=cache, protocol_path=protocol, adapter_path=adapter, adapter_class='Constant',
                              name='independent-API2', config={}, output=root / ('cal-' + name),
                              api_version=2, max_seconds=30)
                self.assertEqual(r['status'], 'complete')
                receipts.append(r['receipt'])
            check = root / 'check.json'
            write(check, seal(dict(schema='ferrep.method-check.v1', status='PASS',
                                   method_source_sha256=file_hash(adapter), assets={}, core=core_identity(),
                                   environment=environment(),
                                   charged_seconds=1., details={'synthetic_test_only': True})))
            shared = synthetic_cost('shared', 16., {('preparation', digest(p)) for p in proofs})
            cs = [unseal(read(p)) for p in receipts]
            ck = unseal(read(check))
            own = synthetic_cost('independent-API2', 4 + sum(c['charged_seconds'] for c in cs),
                                 {('check', digest(ck))} | {('calibration', digest(c)) for c in cs}, shared)
            for name, value in [('shared', shared), ('own', own)]:
                write(root / (name + '.json'), seal(value))
            write(root / 'suite.json', dict(schema='ferrep.suite-spec.v2', max_seconds=3600, datasets=entries))
            write(root / 'bounds.json', {e['name']: dict(minimum=1, ceiling=1) for e in entries})
            create(spec_path=root / 'suite.json', bounds_path=root / 'bounds.json', check_paths=[check],
                   calibration_paths=receipts,
                   shared_cost_path=root / 'shared.json', method_cost_path=root / 'own.json', output=root / 'plan.json')
            r = execute(spec_path=root / 'suite.json', plan_path=root / 'plan.json',
                        adapter_path=adapter, adapter_class='Constant', output=root / 'run')
            self.assertEqual(r['status'], 'complete', r)
            self.assertEqual(len(audit(root / 'run/report.json')['results']), 2)


if __name__ == '__main__':
    unittest.main()
