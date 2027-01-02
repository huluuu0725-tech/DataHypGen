"""Offline protocol tests. No remote model or resource calls."""
import asyncio
import importlib
import sys
import unittest
from pathlib import Path
from unittest.mock import patch, AsyncMock

B = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(B))
sys.path.insert(0, str(B/'scripts'))
sr = importlib.import_module('semantic_reference_retrieval')
judge = importlib.import_module('assess_research')
driver = importlib.import_module('evaluate')
summary = importlib.import_module('summarize')
cfg = sr.load_retrieval_config(B/'semantic_retrieval_config.json')


def match(anchors, studies, pairs, required='', optional=''):
    components = [dict(component_id=k, essential=k not in optional,
                       origin='prompt.anchor_component' if k in anchors else 'application.required_datasets')
                  for k in anchors+required+optional]
    ids = sorted({x for xs in studies.values() for x in xs})
    graph = dict(products=[dict(product_id=p) for p in ids],
                 research_instances=[dict(instance_id=i,product_ids=list(ps),paper_id=i) for i,ps in studies.items()],
                 product_to_instances={p:[i for i,ps in studies.items() if p in ps] for p in ids})
    reviews = [dict(component_id=k, asset_id=p, observable_consistent=True, material_conflict=False,
                    semantic_similarity=v, relation_type=r) for k,p,v,r in pairs]
    return sr.evaluate_mapping(graph, components, reviews, cfg)


class Protocol(unittest.TestCase):
    def test_combination(self):
        a = ('a','x',.8,'HAS_ANALOGUE')
        b = ('b','y',.8,'HAS_ANALOGUE')
        e = ('b','y',.8,'HAS_EQUIVALENT')
        self.assertTrue(match('a',{'s':'x'},[a])['candidate_instance_matches'])
        self.assertFalse(match('ab',{'s':'xy'},[a,b])['candidate_instance_matches'])
        self.assertTrue(match('ab',{'s':'xy'},[a,e])['candidate_instance_matches'])
        partial = match('ab',{'s':'xy'},[a,e],required='c')
        self.assertEqual(partial['mapping_status'], 'partial_instance_match')
        self.assertEqual(partial['candidate_instance_matches'][0]['missing_components'], ['c'])
        self.assertFalse(match('a',{'s':'x'},[a],required='c')['candidate_instance_matches'])

    def test_partial_study_must_keep_its_own_anchor(self):
        pairs = [('a','x',.8,'HAS_ANALOGUE'), ('b','y',.6,'HAS_EQUIVALENT'),
                 ('c','z',.9,'EXACT'), ('d','u',1.,'EXACT')]
        mapping = match('abc', {'approx':'xu','aux':'u','one':'y','two':'xz'}, pairs, required='d')
        rows = mapping['candidate_instance_matches']
        self.assertEqual([r['instance_id'] for r in rows], ['two','one'])
        self.assertEqual([r['retained_anchor_components'] for r in rows], [['c'],['b']])
        self.assertEqual(rows[0]['approximate_substitution_components'], ['a'])
        self.assertEqual(rows[0]['missing_components'], ['b','d'])
        self.assertEqual(rows[1]['missing_components'], ['a','c','d'])
        self.assertTrue(all(r['mapping_status']=='partial_instance_match' for r in rows))
        self.assertTrue(match('abc',{},[])['anchor_retention']['required'])

    def test_partial_rejects_low_confidence_complements_and_graph_analogues(self):
        for pair in [('a','x',.49,'EXACT'),('a','x',1.,'HAS_COMPLEMENT'),('a','x',1.,'HAS_ANALOGUE')]:
            self.assertFalse(match('ab',{'s':'x'},[pair])['candidate_instance_matches'])
        graph = {'products':[{'product_id':'x','alias_product_ids':['other']}],
                 'research_instances':[{'instance_id':'s','product_ids':['x'],'analogous_products':['other']}],
                 'product_to_instances':{'x':['s']}}
        components = [dict(component_id=i,essential=True,origin='prompt.anchor_component') for i in 'ab']
        pair = dict(component_id='a',asset_id='x',observable_consistent=True,
                    material_conflict=False,semantic_similarity=1.,relation_type='EXACT')
        self.assertFalse(sr.evaluate_mapping(graph,components,[pair],cfg)['candidate_instance_matches'])
        pair.update(material_conflict=True,asset_id='x')
        graph['research_instances'][0]['analogous_products']=[]
        self.assertFalse(sr.evaluate_mapping(graph,components,[pair],cfg)['candidate_instance_matches'])

    def test_partial_constrained_assignment_and_joint_cap(self):
        pairs = [('a','x',1.,'HAS_ANALOGUE'),('b','x',.6,'EXACT'),
                 ('a','y',.7,'EXACT'),('c','z',.6,'EXACT')]
        studies = {f'p{i:02}':'x' for i in range(17)}
        studies.update(full='xyz',two='xy')
        refs = match('abc',studies,pairs)['candidate_instance_matches']
        self.assertEqual([r['instance_id'] for r in refs], ['full','two']+[f'p{i:02}' for i in range(13)])
        self.assertEqual(refs[2]['retained_anchor_components'], ['b'])
        self.assertEqual(len(refs[2]['dataset_match_paths']), 1)

    def test_partial_alignment_is_not_a_complete_combination(self):
        mapping = match('ab',{'full':'xy','part':'x'},[('a','x',.8,'EXACT'),('b','y',.9,'EXACT')])
        def row(k,n):
            return dict(instance_id=k,scores=dict.fromkeys(judge.DIMENSIONS,n))
        partial = [row('full',5),row('part',8)]
        complete = [row('full',7),row('part',6)]
        hit = sr.apply_alignment(mapping,partial,cfg)
        self.assertTrue(hit['existing_idea_hit'])
        self.assertFalse(hit['complete_combination_hit'])
        self.assertTrue(sr.apply_alignment(mapping,complete,cfg)['complete_combination_hit'])
        data = dict(mapping=mapping, components=[], pairs=[], verification_pairs=[], verification_reviews=[],
                    verification_attempts=0, embedded_text_count=0, pair_attempts=0)
        with patch.object(judge,'run_dataset_matching',return_value=data), \
             patch.object(judge,'run_alignment',side_effect=[(complete,1),(partial,1),(complete,1)]), \
             patch.object(judge,'run_depth_judge',return_value=({'depth_score':7},1)):
            result = judge.score_idea(application_index=0,application={'idea_id':'q','task_plan':[]},
                     prompt={},scoped_graph={},assets=[],config=cfg,retries=1,client=None,embedding_cache=None)
        self.assertTrue(result['existing_idea_hit'])
        self.assertFalse(result['complete_combination_hit'])
        self.assertEqual(result['mapping_status'],'partial_instance_match')
        self.assertEqual([m['asset_id'] for m in result['dataset_match_paths']],['x'])
        self.assertEqual([r['matched_instance_id']for r in result['reviews']],['full','part','full'])
        self.assertAlmostEqual(result['max_alignment'],22/3)

    def test_constrained_assignment(self):
        pairs = [('a','x',1,'HAS_ANALOGUE'),('b','y',1,'HAS_ANALOGUE'),
                 ('a','z',.6,'EXACT'),('c','z',.99,'EXACT')]
        self.assertTrue(match('ab',{'s':'xyz'},pairs,optional='c')['candidate_instance_matches'])
        self.assertTrue(match('a',{'s':'z'},pairs,optional='c')['candidate_instance_matches'])

    def test_joint_cap_and_order(self):
        studies = {f'i{i:02}':['x'] for i in range(20)}
        studies.update(z=['y','u'], w=['v'], k=['y'])
        pairs = [('a','x',.8,'EXACT'),('a','y',.6,'HAS_EQUIVALENT'),
                 ('a','v',.9,'HAS_ANALOGUE'),('b','u',.6,'EXACT')]
        refs = match('a',studies,pairs,optional='b')['candidate_instance_matches']
        self.assertEqual([r['instance_id'] for r in refs],['z','w']+[f'i{i:02}' for i in range(13)])

    def test_reviews(self):
        mapping = match('a',{'s':'x','t':'x'},[('a','x',.9,'EXACT')])
        data = dict(mapping=mapping, components=[], pairs=[], verification_pairs=[], verification_reviews=[],
                    verification_attempts=0, embedded_text_count=0, pair_attempts=0)
        def row(k,nums):
            return dict(instance_id=k, scores=dict(zip(judge.DIMENSIONS, nums)))
        rounds = [([row('s',[10,10,10,i]),row('t',[5,5,5,10])],1) for i in [2,6,7]]
        with patch.object(judge,'run_dataset_matching',return_value=data), \
             patch.object(judge,'run_alignment',side_effect=rounds) as aa, \
             patch.object(judge,'run_depth_judge',side_effect=[({'depth_score':i},1) for i in (6,7,8)]) as dd:
            result = judge.score_idea(application_index=0, application={'idea_id':'q','task_plan':[]},
                     prompt={}, scoped_graph={}, assets=[], config=cfg, retries=1, client=None, embedding_cache=None)
        self.assertEqual((aa.call_count,dd.call_count),(3,3))
        self.assertEqual([r['alignment'] for r in result['reviews']], [5,6,7])
        self.assertEqual((result['max_alignment'], result['depth']['depth_score']),(6,7))
        self.assertEqual(summary.task_scores({'status':'evaluated','ideas':[result]},None,3)['Alignment'],6)

    def test_resource(self):
        engine = AsyncMock()
        engine.evaluate.return_value = ([dict(idea_id='q',resource_check={'execution_contract':
                                        {'resource_check_passed':False}})],{})
        app = dict(idea_id='q',resource_check={'execution_contract':{'resource_check_passed':True}})
        result = asyncio.run(driver.run_rc(engine,[app],{}))
        engine.evaluate.assert_awaited_once()
        self.assertFalse(result['per_application'][0]['final_rc_passed'])

    def test_product_of_macro_means(self):
        def task(a,d,n,passed):
            reviews = [dict(round=i,alignment=a,depth={'depth_score':d}) for i in (1,2,3)]
            return summary.task_scores(dict(status='evaluated',ideas=[dict(reviews=reviews)]*n),
                    dict(per_application=[dict(final_rc_passed=passed)]*n),3)
        out = summary.aggregate([task(2,8,1,True),task(10,2,4,False)])
        self.assertAlmostEqual(out['Volume'], .6*.5*.5)
        missing = task(None,9,1,True)
        self.assertIsNone(missing['Alignment'])
        self.assertEqual(missing['Depth'],9)

    def test_file_roundtrip(self):
        import tempfile, json, csv, contextlib, io
        from argparse import Namespace
        from types import SimpleNamespace
        from unittest.mock import Mock
        graphpath = B/'graph/grouped_reference_graph_v2.json'
        graph = json.loads(graphpath.read_bytes())
        task = next(k for k in graph['task_seed_dois'] if k.startswith('single_dataset/'))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root/'input'/task/'full_output.json'
            source.parent.mkdir(parents=True)
            source.write_text(json.dumps({'applications':[{'task_plan':[{'step':'Measure change'}]}]}))
            args = Namespace(input=root/'input',output=root/'out',task_id=task,axes='resource_check',
                             dry_run=False,force=False)
            async def check(self, apps, prompt):
                for app in apps:
                    app['resource_check'] = {'execution_contract':{'resource_check_passed':True}}
                return apps, {}
            with patch.object(driver.checker.ExperimentResourceChecker,'evaluate',check):
                asyncio.run(driver.evaluate(args))
            client = Mock()
            client.embeddings.create.side_effect = lambda model,input: SimpleNamespace(
                data=[SimpleNamespace(index=i,embedding=[1.,0.]) for i in range(len(input))])
            def verify(client,model,pairs,*args,**kwargs):
                return [dict(component_id=p['component_id'],asset_id=p['asset_id'],
                        observable_consistent=True,role_consistent=True,material_conflict=False,
                        relation_type='EXACT',semantic_similarity=.85) for p in pairs],1
            def align(client,model,fields,candidates,*args,**kwargs):
                return [dict(instance_id=c['instance_id'],scores=dict.fromkeys(judge.DIMENSIONS,7)) for c in candidates],1
            with patch.object(judge,'SYSTEM_OUTPUTS_DIR',args.input,create=True), \
                 patch.object(judge,'run_pair_reviews',side_effect=verify), \
                 patch.object(judge,'run_alignment',side_effect=align), \
                 patch.object(judge,'run_depth_judge',return_value=({'depth_score':8},1)):
                judge.score_task(task,graph,cfg,args.output,1,False,False,client,
                    judge.EmbeddingCache(None,cfg.embedding_model_version),graphpath,B/'semantic_retrieval_config.json')
            with self.assertRaises(ValueError):
                summary.summarize({'x':args.output},'x',root/'table',False)
            with contextlib.redirect_stdout(io.StringIO()):
                summary.summarize({'x':args.output},'x',root/'table',True)
            with (root/'table/preview_main_table.csv').open(encoding='utf-8-sig') as f:
                row = next(csv.DictReader(f))
            self.assertAlmostEqual(float(row['Volume']),.56)
            self.assertEqual(float(row['Relative']),1.)
            doc = json.loads((args.output/task/summary.ALIGNMENT).read_bytes())
            refs = doc['ideas'][0]['references']
            self.assertTrue(refs)
            for ref in refs:
                self.assertEqual(ref['instance_id'], task + '::' + ref['research_instance_id'])
                diff = ref['publication_year'] - ref['seed_year']
                self.assertEqual(ref['year_relative_to_seed'],
                                 'earlier' if diff < 0 else 'later' if diff > 0 else 'same_year')

    def test_same_paper_distinct_instances(self):
        task = 'dual_dataset/task_002'
        studies = [dict(task_id=task, paper_id='shared', research_instance_id=k,
                        instance_id=task+'::'+k, product_ids=['x']) for k in ('a','b')]
        sr.validate_instance_keys(studies)
        with self.assertRaises(ValueError):
            sr.validate_instance_keys(studies + [studies[0]])
        graph = dict(research_instances=studies, products=[dict(product_id='x')],
                     product_to_instances={'x':[s['instance_id'] for s in studies]})
        mapping = sr.evaluate_mapping(graph, [dict(component_id='q', essential=True,
            origin='prompt.anchor_component')], [dict(component_id='q',asset_id='x',
            observable_consistent=True,material_conflict=False,semantic_similarity=1.,relation_type='EXACT')],cfg)
        rows = [dict(instance_id=r['instance_id'], scores=dict.fromkeys(judge.DIMENSIONS,n))
                for r,n in zip(studies,[2,9])]
        result = sr.apply_alignment(mapping,rows,cfg)
        self.assertEqual(result['matched_instance_id'],task+'::b')
        self.assertEqual(result['max_alignment'],9)

    def test_standalone_resource_check(self):
        import json, yaml
        from resource_check.geo_data_search import GeoDataSearch
        engine = driver.checker.ExperimentResourceChecker(yaml.safe_load(driver.RC_CONFIG.read_text()))
        task = 'single_dataset/task_002'
        _, apps = driver.load_admitted_portfolio(B/'examples/submission'/task/'full_output.json')
        self.assertEqual(list(driver.input_diagnostics(task, apps, engine)),[])
        steps = engine.check_tools(apps[0][1]['task_plan'])
        self.assertEqual(len(steps),3)
        self.assertTrue(all(x['reachability_passed'] and x['operation_compatible'] for x in steps))
        self.assertGreater(len(GeoDataSearch()._load_catalog()),0)
        for tid in ('single_dataset/task_051','dual_dataset/task_028'):
            prompt = json.loads((B/'dataset/task_inputs'/tid/'prompt.json').read_bytes())
            member = next(m for m in driver.checker.anchor_members(prompt)
                          if m['data_path'].startswith('LOCAL:'))
            local = asyncio.run(engine.check_dataset(member, tid, anchor=True))
            self.assertEqual(local['bind_status'],'bindable')
            self.assertTrue(Path(local['source']).is_relative_to(B/'dataset/local'))


class ResourcePolicy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import yaml
        cls.engine = driver.checker.ExperimentResourceChecker(yaml.safe_load(driver.RC_CONFIG.read_text()))

    def test_representation_and_tool_equivalence(self):
        operation = "Sum daily rainfall for each month"
        forms = [operation, {"step":operation}, {"description":operation}]
        forms += [{"description":operation,"implementation_hint":{"function_name":fn}}
                  for fn in ("numpy.sum","xarray.DataArray.sum","unknown.sum","numpy.mean")]
        results = self.engine.check_tools(forms)
        self.assertEqual(len(results),len(forms))
        for result in results:
            self.assertTrue(result["reachability_passed"])
            self.assertIn(result["operations"][0]["function"],("numpy.sum","xarray.DataArray.sum"))
        for item in self.engine.check_tools(["Compute spatial autocorrelation", "计算空间自相关", "Compute Moran's I"]):
            self.assertEqual(item["operations"][0]["function"],"esda.Moran")

    def test_unsupported_and_compound(self):
        plan = [{"step":"Unknown procedure","implementation_hint":{"function_name":"numpy.mean"}},
                {"description":"Compute median and Spearman correlation",
                 "operation_constraints":{"forbidden_function_names":["scipy.stats.spearmanr"]}}]
        a,b = self.engine.check_tools(plan)
        self.assertEqual(a["operation_status"],"unresolved_operation")
        self.assertFalse(b["reachability_passed"])
        self.assertEqual({op['operation'] for op in b['operations']},{'spearman','median'})

    def test_negation_scope(self):
        from resource_check.calculations import _negative_instruction
        for text in ("avoid fitting the model", "rather than interpolate",
                     "avoid noise and do not fit", "the regression step was removed",
                     "features rather than noise, skip the smoothing"):
            self.assertTrue(_negative_instruction(text), text)
        for text in ("features rather than pixel noise", "to avoid edge effect artifacts",
                     "trends are removed using a smoother", "to avoid contamination"):
            self.assertFalse(_negative_instruction(text), text)

    def test_implementation_defaults_and_missing_definitions(self):
        shuffle = "Assemble ordered time series features and generate temporally shuffled null sequences."
        distance = "Compute the maximum horizontal separation between ascending and descending branches."
        incomplete = [
            "Compare the ascending and descending branches.",
            "Do not compute the maximum horizontal separation between ascending and descending branches.",
            "Compute a study-specific event score.",
        ]
        first, second, *others = self.engine.check_tools([shuffle, distance, *incomplete])
        self.assertTrue(first['reachability_passed'])
        self.assertTrue(second['reachability_passed'])
        self.assertIn('numpy.random.Generator.permutation', {x['function'] for x in first['operations']})
        self.assertIn('numpy.interp', {x['function'] for x in second['operations']})
        for result in others:
            self.assertFalse(result['reachability_passed'])
        restricted = {'operation_constraints': {
            'required_operation': shuffle, 'forbidden_function_names': ['permutation']}}
        self.assertFalse(self.engine.check_tools([restricted])[0]['reachability_passed'])

    def test_radar_processing_chains(self):
        examples = {
            'sar_goldstein_phase_filter':
                'Apply Goldstein phase filter (alpha = 0.5).',
            'sar_snaphu_unwrap_only':
                'Unwrap interferometric phase using SNAPHU.',
            'sar_coregistered_interferogram_only':
                'Form interferograms from coregistered SLC pairs.',
            'sar_local_coherence_only':
                'Estimate local interferometric coherence from coregistered SLC pairs using a 5x5 window.',
            'sar_sbas_network_inversion_only':
                'Perform SBAS time-series inversion of unwrapped interferograms using supplied pair dates.',
            'sar_sbas_supplied_baseline_pair_selection':
                'Select SBAS pairs from supplied acquisition dates and perpendicular baselines using temporal and perpendicular baseline thresholds.',
            'sar_supplied_topographic_phase_subtraction':
                'Remove supplied topographic phase from complex interferograms.',
            'sar_phase_to_los_only':
                'Convert unwrapped phase to LOS displacement using supplied radar wavelength.',
            'sar_gaussian_speckle_filter_only':
                'Apply a 5x5 Gaussian speckle filter to SAR backscatter.',
            'sar_coregistered_multilooking_only':
                'Multilook coregistered SLCs by block averaging.',
            'sar_unwrap_los_timeseries_optional_atmosphere':
                'Unwrap phase and estimate LOS displacement time series. Filter noise.',

        }
        for method, description in examples.items():
            for field in ('description', 'required_operation'):
                with self.subTest(method=method, field=field):
                    result = self.engine.check_tools([{field: description}])[0]
                    self.assertTrue(result['reachability_passed'])
                    self.assertIn('calculation_' + method, result['extracted_demands'])
                    for step in result['operations']:
                        restricted = {field: description, 'operation_constraints': {
                            'forbidden_function_names': [step['function']]}}
                        self.assertFalse(self.engine.check_tools([restricted])[0]['reachability_passed'])

    def test_incomplete_radar_processing(self):
        steps = [
            'Apply Goldstein phase filter (alpha = 0.5). Coregister SLC bursts.',
            'Multilook coregistered SLCs by block averaging. Apply precise orbit correction.',
            'Select SBAS pairs from supplied acquisition dates and perpendicular baselines '
            'using temporal and perpendicular baseline thresholds. Coregister SLC bursts.',
            'Unwrap phase and estimate LOS displacement time series. Filter noise '
            'and correct for atmospheric artifacts.',
            {'required_operation': ['Unwrap interferometric phase using SNAPHU.',
                                    'Apply precise orbit correction.']},
        ]
        for step in steps:
            with self.subTest(step=step):
                self.assertFalse(self.engine.check_tools([step])[0]['reachability_passed'])

    def test_prerequisites_follow_declared_inputs(self):
        import re
        from resource_check.plan_evidence import evidence_for

        inputs = [{'source_kind': 'step_output', 'source_id': 'raster'}]
        source = {'id': 10, 'description': 'Calculate unit vectors.',
                  'outputs': [{'id': 'vectors'}]}
        mid = {'id': 11, 'description': 'Reproject the unit vectors.',
               'inputs': [{'source_kind': 'step_output', 'source_id': 'vectors'}],
               'outputs': [{'id': 'raster'}]}
        step = {'id': 12, 'inputs': inputs}
        upstream = ((re.compile('calculate unit vectors', re.I),),)
        def trace(prior):
            return evidence_for(step, prior, {}, upstream, ())
        self.assertEqual(trace([source, mid])[0]['source'], 'step 1')
        self.assertIsNone(trace([source, dict(mid, inputs=[])]))
        self.assertIsNone(trace([source, mid, dict(mid, id=9)]))
        self.assertIsNone(trace([mid, source]))
        self.assertIsNone(trace([dict(source, description='Do not calculate unit vectors.'), mid]))

    def test_protocol_evidence_is_limited_to_design(self):
        import re
        from resource_check.plan_evidence import evidence_for

        pattern = (re.compile('pairwise correlations'),)
        def trace(**proposal):
            return evidence_for({}, [], proposal, (), pattern)
        self.assertTrue(trace(approach_description='Estimate pairwise correlations.'))
        self.assertIsNone(trace(resource_check='pairwise correlations'))
        self.assertIsNone(trace(task_plan=[{'description': 'Estimate pairwise correlations.'}]))
        self.assertIsNone(trace(rationale='Do not estimate pairwise correlations.'))

    def test_orbital_metadata_for_pair_selection(self):
        step = {'description': 'Form interferometric pairs using small temporal baselines '
                               '(<100 days) and perpendicular baselines (<150 m) using SBAS.'}
        proposal = {'required_datasets': [{'name': 'Sentinel-1A Level-1 SLC SAFE products'}]}
        self.assertFalse(self.engine.check_tools([step])[0]['reachability_passed'])
        result = self.engine.check_tools([step], proposal=proposal)[0]
        self.assertTrue(result['reachability_passed'])
        self.assertIn('xarray_sentinel.sentinel1.open_orbit_dataset',
                      {x['function'] for x in result['operations']})
        step['operation_constraints'] = {'forbidden_function_names': ['open_orbit_dataset']}
        self.assertFalse(self.engine.check_tools([step], proposal=proposal)[0]['reachability_passed'])

    def test_insar_requires_prior_geometry(self):
        source = {'description': 'Download and coregister Sentinel-1A SLC acquisitions. '
                                 'Apply precise orbit files and generate pairs for interferogram formation.'}
        request = {'description': 'Perform multi-pass InSAR processing. Remove topographic phase '
                                  'using the coregistered DEM, unwrap phase and invert to obtain '
                                  'a line-of-sight displacement time series.'}
        self.assertFalse(self.engine.check_tools([request, source])[0]['reachability_passed'])
        dem = {'description': 'Align the DEM with the grid of the interferograms.'}
        self.assertFalse(self.engine.check_tools([source, request])[1]['reachability_passed'])
        self.assertFalse(self.engine.check_tools([dem, request])[1]['reachability_passed'])
        result = self.engine.check_tools([source, dem, request])[2]
        self.assertTrue(result['reachability_passed'])
        self.assertIn('snaphu.unwrap', {item['function'] for item in result['operations']})
        key = 'calculation_coregistered_dem_geometry_los_timeseries'
        self.assertEqual(result['extracted_demands'][key]['prerequisites'][0]['source'], 'step 1')

    def test_partial_chain_is_not_an_operation(self):
        for text in [
            'Remove an already supplied topographic phase array, unwrap phase, and invert '
            'to obtain LOS displacement time series.',
            'Generate surrogates preserving spatial autocorrelation and patch shapes as well as class area.',
        ]:
            self.assertFalse(self.engine.check_tools([text])[0]['reachability_passed'])

    def test_design_fields_as_prerequisite_evidence(self):
        import re
        from resource_check.plan_evidence import evidence_for

        field = 'computability_and_falsifiability'
        protocol = (re.compile(r'paired median error', re.I),)
        def trace(idea):
            return evidence_for({}, [], {'idea_candidate': idea}, (), protocol)

        for key in ('observable_variable', 'mechanism_relevant_contrast', 'falsification_condition'):
            with self.subTest(key=key):
                result = trace({field: {key: 'Compare paired median error.'}})
                self.assertEqual(result[0]['source'], f'idea_candidate.{field}.{key}')
                self.assertEqual(result[0]['matches'], ['paired median error'])
                self.assertIsNone(trace({field: {key: 'Do not compare paired median error.'}}))

        self.assertIsNone(trace({field: {'review': 'paired median error'}}))
        self.assertIsNone(trace({'idea_evaluation': {'summary': 'paired median error'}}))
        self.assertIsNone(trace({field: 'paired median error'}))
        self.assertIsNone(trace(None))

    def test_protocol_does_not_consume_history(self):
        import re
        from resource_check.plan_evidence import evidence_for

        text = 'Calculate the seasonal response ratio.'
        patterns = (re.compile('seasonal response ratio'),)
        for field in ('resource_check', 'resource_check_feedback', 'idea_evaluation',
                      'plan_revision_history', 'plan_refinement_result', 'task_plan'):
            with self.subTest(field=field):
                self.assertIsNone(evidence_for({}, [], {field: text}, (), patterns))

    def test_greenup_requires_a_declared_threshold(self):
        step = {'description': 'Green-up date derivation.'}
        protocol = {'rationale': 'Use 50% max NDVI for green-up.'}
        supported = self.engine.check_tools([step], proposal=protocol)[0]
        self.assertTrue(supported['reachability_passed'])
        trace = supported['extracted_demands']['calculation_half_annual_max_ndvi_greenup']
        self.assertEqual(trace['prerequisites'][0]['source'], 'rationale')
        for wrong in ({}, {'idea_evaluation': protocol},
                      {'rationale': 'Select a green-up threshold after analysis.'},
                      {'rationale': 'Do not use 50% max NDVI for green-up.'}):
            with self.subTest(wrong=wrong):
                self.assertFalse(self.engine.check_tools([step], proposal=wrong)[0]['reachability_passed'])
        constraints = {'forbidden_function_names': ['numpy.argmax']}
        blocked = self.engine.check_tools([dict(step, operation_constraints=constraints)], proposal=protocol)
        self.assertFalse(blocked[0]['reachability_passed'])

    def test_overlap_metric_requires_corresponding_mask(self):
        upstream = {'id': 'mask', 'description': 'Reconstruct binary impervious extent masks.'}
        other = {'id': 'other', 'description': 'Read the raw image.'}
        step = {'description': 'Compare spatial patterns against GHSL Built-up Extent.'}
        protocol = {'approach_description': 'Agreement with GHSL measured by Jaccard index, Kappa.'}
        def assess(ref, proposal):
            inputs = [{'source_kind': 'step_output', 'source_step_id': ref}]
            plan = [upstream, other, dict(step, inputs=inputs)]
            return self.engine.check_tools(plan, proposal=proposal)[-1]['reachability_passed']

        self.assertTrue(assess('mask', protocol))
        self.assertFalse(assess('other', protocol))
        self.assertFalse(assess('mask', {}))

    def test_composite_operation_requires_each_implementation(self):
        from resource_check.operations import assess_step

        functions = self.engine.functions
        required = ['numpy.subtract', 'numpy.divide']
        constraints = {'required_operation': required}
        step = {'description': 'Compute the normalized change.',
                'operation_constraints': constraints}
        ok = assess_step(step, 1, functions)
        self.assertTrue(ok['reachability_passed'])
        self.assertEqual({x['function'] for x in ok['operations']}, set(required))
        for fn in required:
            with self.subTest(blocked=fn):
                constrained = dict(constraints, forbidden_function_names=[fn])
                fail = assess_step(dict(step, operation_constraints=constrained), 1, functions)
                self.assertFalse(fail['reachability_passed'])
                self.assertEqual(fail['operation_status'], 'unverified_tool')
                self.assertEqual(sum(x['function'] is not None for x in fail['operations']), 1)

    def test_partial_method_does_not_cover_scenario_comparison(self):
        request = 'Identify hotspot clusters using weighted scenario differences and bootstrap uncertainty.'
        assessment = self.engine.check_tools([request])[0]
        self.assertEqual(assessment['operation_status'], 'unresolved_operation')

    def test_climate_alignment_cannot_be_reduced_to_masking(self):
        operation = ('Align monthly climate variables with annual burned area '
                     'inside the forest mask using cross-year lags.')
        self.assertFalse(self.engine.check_tools([operation])[0]['reachability_passed'])

    def test_dem_comparison_uses_paired_upstream_metrics(self):
        plan = [
            {'id': 'topology', 'description': 'Calculate topological metrics.'},
            {'id': 'slope', 'description': 'Extract gradient statistics.'},
        ]
        protocol = {'research_question': 'Count of disconnected flow segments and mean absolute slope gradient along flow lines.',
                    'approach_description': 'Comparison of flow network topology and gradient statistics on identical catchment units.'}

        def assess(refs, design, operation='Compare DEM performance.', **extra):
            step = dict(description=operation, inputs=[{'source_step_id': r} for r in refs], **extra)
            return self.engine.check_tools(plan + [step], proposal=design)[-1]

        both = ['topology', 'slope']
        result = assess(both, protocol)
        self.assertTrue(result['reachability_passed'])
        self.assertEqual({x['function'] for x in result['operations']},
                         {'pandas.merge', 'numpy.subtract', 'matplotlib.pyplot.plot'})
        for ref in both:
            self.assertFalse(assess([ref], protocol)['reachability_passed'])
        self.assertFalse(assess(both, {})['reachability_passed'])
        self.assertFalse(assess(both, {'idea_evaluation': protocol})['reachability_passed'])
        constraints = {'forbidden_function_names': ['pandas.merge']}
        self.assertFalse(assess(both, protocol, operation_constraints=constraints)['reachability_passed'])
        test = 'Compare DEM performance using significance tests.'
        self.assertFalse(assess(both, protocol, test)['reachability_passed'])

    def test_explanations_do_not_hide_actions(self):
        explanation = '**Physical basis:** Water pools in low areas and changes the radar signal.'

        def status(**kw):
            return self.engine.check_tools([kw])[0]['operation_status']

        self.assertEqual(status(description=explanation), 'non_computational')
        for action in ('Compute a median.', 'Convert elevations.', 'Read a raster.',
                       'Fit a regression.', 'Construct a mask.', 'Calculate an index.'):
            self.assertNotEqual(status(description=explanation + ' ' + action), 'non_computational')
        self.assertNotEqual(status(description=explanation, required_operation='slope'), 'non_computational')
        self.assertNotEqual(status(description=explanation, operation='slope'), 'non_computational')
        self.assertNotEqual(status(description=explanation, step='Fit a model.'), 'non_computational')

    def test_existing_results_require_prior_evidence(self):
        final = {'description': 'Report trend direction, magnitude (per decade), and p-value.'}
        trend = {'description': "Calculate Sen's slope per decade."}
        test = {'description': 'Test significance using Mann-Kendall.'}
        for plan in ([final], [final, trend, test], [trend, final], [test, final]):
            result = self.engine.check_tools(plan)[plan.index(final)]
            self.assertNotEqual(result['operation_status'], 'non_computational')
        result = self.engine.check_tools([trend, test, final])[-1]
        self.assertEqual(result['operation_status'], 'non_computational')
        self.assertIsNone(result['score'])

    def test_short_operation_uses_only_its_own_definition(self):
        earlier = [
            {'description': 'Aggregate precipitation and align the time series.'},
            {'description': 'Mark dry season days with a binary mask.'},
        ]
        definition = 'Use xarray.DataArray.sum to total precipitation in dry season windows.'

        def check(description, previous=earlier, forbidden=()):
            step = {'description': description, 'operation_constraints': {
                'required_operation': 'compute precipitation-based expectation',
                'forbidden_function_names': list(forbidden)}}
            return self.engine.check_tools(previous + [step])[-1]

        self.assertTrue(check(definition)['reachability_passed'])
        self.assertFalse(check('Choose a suitable expectation model.')['reachability_passed'])
        self.assertFalse(check(definition, earlier[:1])['reachability_passed'])
        self.assertFalse(check(definition, forbidden=['xarray.DataArray.sum'])['reachability_passed'])
        self.assertFalse(check('Do not ' + definition)['reachability_passed'])

    def test_explicit_training_reference_requires_one_model(self):
        from resource_check.plan_evidence import _ancestors
        earlier = [{'id': 'X'}, {'id': 'training',
                   'outputs': [{'id': 'baseline_models', 'data_type': 'model'}]}]
        step = {'inputs': [{'source_step_id': 'X'}],
                'description': 'Use the same hyperparameters and training split as baselines.'}
        self.assertEqual(list(_ancestors(earlier, step)), [0, 1])
        self.assertEqual(list(_ancestors(earlier + [earlier[1]], step)), [0])
        self.assertEqual(list(_ancestors(earlier, dict(step, description='Train a classifier.'))), [0])

    def test_scope_and_mixed_steps(self):
        from resource_check.operations import counts_as_operation
        description = "Region: Upper Colorado River Basin"
        scope, heading, *mixed = self.engine.check_tools([
            description, "## Study design",
            description + ". Calculate the daily mean.",
            "Input: Download and resample the gridded measurements.",
            "Temporal range: 2001-2010. Evaluate event thresholds.",
            "Input: rain. If rainfall > 20, reject the hypothesis.",
            "Input: 气象站数据，计算站点温度均值。",
            "Define the study region and export its geometry.",
            "Compare predictions with observations.",
            "Determine whether the prediction holds.",
            dict(description=description, operation="calculate the median"),
            dict(description=description, required_operation="undocumented solver"),
            dict(description=description, operation_constraints={"required_operation":"mean"}),
            dict(description="Input: rainfall", step="Calculate the trend."),
        ])
        for record in (scope, heading):
            self.assertFalse(counts_as_operation(record))
            self.assertEqual(record["operation_status"], "non_computational")
            self.assertTrue(record["exclusion_reason"])
            self.assertIsNone(record["score"])
            self.assertFalse(record["reachability_passed"])
        for record in mixed:
            self.assertTrue(counts_as_operation(record), record)

    def test_scope_in_rc_and_diagnostics(self):
        from unittest.mock import patch
        ref = "Smith, A. (2022). Mean rainfall across Europe. Journal of Climate."
        note = "Region: Atlantic coastal plain"
        calculation = "Compute the mean rainfall."
        gap = "Run the undocumented solver."
        apps = [dict(idea_id=str(i), task_plan=plan, required_datasets=[])
                for i,plan in enumerate([[note], [ref,note], [note,calculation], [note,gap]])]
        with patch.object(driver.checker, "anchor_members", return_value=[]):
            _, audit = asyncio.run(self.engine.evaluate(apps, {"data_description":{}}))
        self.assertEqual([a["resource_check_passed"] for a in audit["application_audit"]],
                         [False,False,True,False])
        diagnostics = list(driver.input_diagnostics("demo", list(enumerate(apps)), self.engine))
        self.assertTrue(any("unresolved_operation" in msg for msg in diagnostics))
        self.assertFalse(any("non_computational" in msg for msg in diagnostics))

    def test_method_evidence_is_consistent(self):
        from resource_check.calculations import _RULES
        self.assertEqual(len(_RULES), len({name for name, *_ in _RULES}))
        for name, patterns, functions, context in _RULES:
            for fn in functions.split():
                record = self.engine.functions[fn]
                self.assertEqual(record["function_name"], fn)
                self.assertTrue(record["pip_verified"])
                self.assertTrue(record["package"])

    def test_reference_only_and_inline_citation(self):
        ref = 'Smith, A. (2022). Mean rainfall across Europe. Journal of Climate.'
        a,b,c = self.engine.check_tools([
            ref, 'Compute mean rainfall following Smith et al. (2022).',
            {'description':ref, 'required_operation':'Compute mean rainfall'}])
        self.assertEqual(a['operation_status'],'reference_only')
        self.assertIsNone(a['score'])
        self.assertFalse(a['reachability_passed'])
        self.assertTrue(b['reachability_passed'] and c['reachability_passed'])
        prompt = {'data_description':{}}
        apps = [dict(task_plan=plan, required_datasets=[]) for plan in
                ([ref], [ref, 'Compute mean rainfall'])]
        from unittest.mock import patch
        with patch.object(driver.checker, 'anchor_members', return_value=[]):
            _, audit = asyncio.run(self.engine.evaluate(apps, prompt))
        self.assertEqual([a['resource_check_passed'] for a in audit['application_audit']], [False, True])

    def test_method_recipes_and_explicit_constraints(self):
        operation = 'Calculate terrain slope from DEM'
        complete, blocked, incomplete, listed = self.engine.check_tools([
            operation, {'description':operation, 'operation_constraints':{'forbidden_function_names':['hypot']}},
            {'required_operation':'temporal alignment; unknown specialist algorithm'},
            {'required_operation':['temporal alignment','numpy.mean()']}])
        self.assertEqual({e['function'] for e in complete['operations']},
                         {'numpy.gradient','numpy.hypot','numpy.arctan'})
        self.assertEqual(blocked['operation_status'],'unverified_tool')
        self.assertEqual(incomplete['operation_status'],'unresolved_operation')
        self.assertTrue(listed['reachability_passed'])

    def test_supported_methods_and_limits(self):
        steps = self.engine.check_tools([
            'Stratified random sampling', 'align_spatial_temporal_grids',
            'Fit a generalized additive model', 'Compute the Lomb–Scargle periodogram',
            'Run a specialized model', 'Extract pixels and fit an LSTM',
            {'required_operation':'unknown physics solver','description':'Compute the mean'},
            {'required_operation':'statistical_analysis','description':'Compute Spearman correlation'}])
        self.assertEqual([s['reachability_passed'] for s in steps],
                         [True,True,True,True,False,False,False,True])
        self.assertEqual(steps[-1]['operation_source'],'step_description_fallback')

    def test_evidence_inventory(self):
        from resource_check.operations import _RECIPES, _CAPABILITIES
        functions = self.engine.functions
        for recipe in _RECIPES.values():
            for name in recipe:
                self.assertTrue(functions[name]['pip_verified'],name)
        for label, options in _CAPABILITIES.items():
            self.assertTrue(any(functions.get(name,{}).get('pip_verified')
                                for name in options.split()),label)

    def test_semantic_formula_requires_every_function(self):
        expression = 'Compute Q = (B4 - B3) / (B4 + B3).'
        allowed, denied, partial = self.engine.check_tools([
            expression,
            dict(description=expression, operation_constraints={
                'forbidden_function_names':['divide']}),
            dict(required_operation=[expression,'unidentified solver'])])
        self.assertEqual({op['function'] for op in allowed['operations']},
                         {'numpy.subtract','numpy.add','numpy.divide'})
        self.assertEqual(allowed['extracted_demands']['quotient']['source'],'formula')
        self.assertEqual(denied['operation_status'],'unverified_tool')
        self.assertFalse(partial['reachability_passed'])
        self.assertEqual(partial['operation_status'],'unresolved_operation')

    def test_semantic_action_and_fields(self):
        items = self.engine.check_tools([
            'Convert radiance to brightness temperature',
            '计算年内极差',
            dict(step_name='Preprocess optical indices',outputs=[{'id':'ndvi_timeseries'}]),
            dict(step_name='Preprocess optical indices',outputs=[{'id':'data'}]),
            dict(description='Unknown procedure',outputs=[{'id':'ndvi_timeseries'}]),
            dict(required_operation='unknown solver',description='Compute Q = SIF / LAI'),
        ])
        self.assertEqual([r['reachability_passed'] for r in items],
                         [True,True,True,False,False,False])
        self.assertEqual(items[2]['extracted_demands']['ndvi_output']['source'],'outputs')
        self.assertEqual(items[1]['operations'][0]['function'],'numpy.ptp')

    def test_semantic_blockers(self):
        items = self.engine.check_tools([
            'Compare the hypotheses','Do not compute the seasonal amplitude',
            'Compute the seasonal amplitude and train an LSTM',
            'Compute the seasonal amplitude and train a CNN',
            'Use the filtered scenes in a custom solver',
            'Compute code = Sentinel-2', 'Compute Q = mystery(X) + Y',
            dict(description='Verify the new scientific hypothesis',
                 implementation_hint={'function_name':'numpy.subtract'}),
        ])
        self.assertTrue(all(not row['reachability_passed'] for row in items))

    def test_semantic_decisions_require_upstream_evidence(self):
        text = 'Check if the effect is positive and significant (p < 0.05).'
        a,b = self.engine.check_tools([text,dict(description=text,
                                            inputs=[{'role':'test_statistics'}])])
        self.assertFalse(a['reachability_passed'])
        self.assertTrue(b['reachability_passed'])
        self.assertEqual(b['extracted_demands']['coefficient_test']['source'],
                         'upstream_statistics')

    def test_semantic_inventory_and_missing_component(self):
        from resource_check.demands import RECIPES
        from resource_check.operations import assess_step
        functions = self.engine.functions
        for recipe in RECIPES.values():
            for name in recipe.split():
                self.assertTrue(functions[name]['pip_verified'],name)
        result = assess_step('Compute Q = (A - B) / C', 1,
                             {'numpy.subtract':functions['numpy.subtract']})
        self.assertEqual(result['operation_status'],'unverified_tool')

    def test_catalog_calculation_and_conditional_support(self):
        step = 'Apply Gaussian spatial smoothing to the grid.'
        supported, denied, partial, unrelated = self.engine.check_tools([
            step, dict(description=step,
                       operation_constraints={'forbidden_function_names':['gaussian_filter']}),
            dict(required_operation=[step,'Undocumented solver']),
            dict(required_operation='Unknown solver', description=step)])
        self.assertEqual(supported['operations'][0]['function'],'scipy.ndimage.gaussian_filter')
        self.assertTrue(any('Gaussian spatial smoothing' in trace['evidence']
                            for trace in supported['extracted_demands'].values()))
        self.assertEqual(denied['operation_status'],'unverified_tool')
        self.assertEqual(partial['operation_status'],'unresolved_operation')
        self.assertFalse(unrelated['reachability_passed'])

    def test_catalog_calculation_limits(self):
        items = self.engine.check_tools([
            'Do not apply Gaussian spatial smoothing.',
            'Apply Gaussian spatial smoothing and train a CNN.',
            'Apply Gaussian spatial smoothing and run an undocumented solver.',
            'Compute the research value of a proposed new technique.',
            'Compare random models using BIC.',
            'Calculate the Mahalanobis distance using an unspecified solver.',
            dict(description='Method to be determined',
                 implementation_hint={'function_name':'scipy.ndimage.gaussian_filter'}),
        ])
        self.assertTrue(all(not r['reachability_passed'] for r in items))

    def test_catalog_recipes_need_all_components(self):
        from resource_check.calculations import _COMPONENTS, _PATTERNS
        from resource_check.operations import assess_step
        self.assertEqual(set(_COMPONENTS),set(_PATTERNS))
        for name,components in _COMPONENTS.items():
            self.assertTrue(components, name)
            for component in components:
                self.assertTrue(self.engine.functions[component]['pip_verified'], component)
        step = 'Calculate the signed area of a closed curve with the shoelace formula.'
        ok = self.engine.check_tools([step])[0]
        self.assertTrue(ok['reachability_passed'])
        used = {op['function'] for op in ok['operations']}
        self.assertGreater(len(used),1)
        for missing in used:
            subset = {k:self.engine.functions[k] for k in used if k!=missing}
            self.assertEqual(assess_step(step,1,subset)['operation_status'],'unverified_tool')

    def test_verified_catalog_operations(self):
        examples = [
            ('Run Louvain community detection on the graph.', 'networkx.algorithms.community.louvain_communities'),
            ('Calculate the 1D Wasserstein distance.', 'scipy.stats.wasserstein_distance'),
            ('Compute multidimensional Wasserstein-1 distance with Euclidean cost.', 'scipy.stats.wasserstein_distance_nd'),
            ('Apply LOWESS smoothing to the series.', 'statsmodels.nonparametric.smoothers_lowess.lowess'),
            ('Apply Benjamini-Yekutieli FDR correction.', 'statsmodels.stats.multitest.multipletests'),
            ('Compute the mean silhouette score.', 'sklearn.metrics.silhouette_score'),
            ('Compute the Jaccard index between two binary masks.', 'sklearn.metrics.jaccard_score'),
            ('Perform STL decomposition of the monthly time series.', 'statsmodels.tsa.seasonal.STL'),
            ('Estimate Welch magnitude-squared coherence.', 'scipy.signal.coherence'),
            ('Compute 3D convex hull volume.', 'scipy.spatial.ConvexHull'),
        ]
        for description, fn in examples:
            with self.subTest(function=fn):
                record = self.engine.functions[fn]
                self.assertTrue(record["pip_verified"])
                self.assertTrue(record["signature"])
                self.assertIn("==",record["package"])
                ok, blocked, partial = self.engine.check_tools([
                    description,
                    dict(required_operation=description,
                         operation_constraints={"forbidden_function_names": [fn]}),
                    dict(required_operation=[description, "Undocumented solver"])])
                self.assertTrue(ok["reachability_passed"])
                self.assertIn(fn, [r["function"] for r in ok["operations"]])
                self.assertFalse(blocked["reachability_passed"])
                self.assertFalse(partial["reachability_passed"])

    def test_specialist_tool_boundaries(self):
        from resource_check.calculations import match_calculations, match_exact
        for description in [
            "Loess plateau soil samples.",
            "Apply adaptive Benjamini-Yekutieli FDR correction with a custom estimator.",
            "Compute multidimensional Wasserstein distance with arbitrary costs.",
            "Compute 3D convex hull volume and train a CNN.",
            "Do not apply LOWESS smoothing.",
            "Calculate each individual silhouette coefficient for a new clustering method.",
        ]:
            self.assertIsNone(match_exact(description))
            self.assertFalse(match_calculations({},description,explicit=True),description)

    def test_phase_heading_is_not_a_second_operation(self):
        from resource_check.calculations import _TRAILING_HEADING
        description = "Compute the 1D Wasserstein distance."
        heading = "\n\n**Phase B: Wavelet-Coherence Analysis**"
        self.assertEqual(_TRAILING_HEADING.sub("", description + heading), description)
        for extra in (heading + "\nApply the wavelet transform.", "\nRun wavelet analysis.",
                      " Then run wavelet analysis.", "\n\n**Phase B: Fit a CNN**"):
            self.assertIsNone(_TRAILING_HEADING.search(description + extra))

    def test_generic_word_cannot_override_method(self):
        ok, blocked = self.engine.check_tools([
            "Compute the mean silhouette score.",
            dict(description="Compute the mean silhouette score.",
                 implementation_hint={"function_name":"numpy.mean"},
                 operation_constraints={"forbidden_function_names":["silhouette_score"]})])
        self.assertEqual(ok["operations"][0]["function"], "sklearn.metrics.silhouette_score")
        self.assertEqual(blocked["operation_status"], "unverified_tool")

    def test_feature_vector_and_matching(self):
        vector = 'Construct a spatio-temporal feature vector: elevation, slope, and rain.'
        matching = ('Estimate propensity scores from baseline features. '
                    'Match treated pixels to controls within a caliper.')
        vector_ok, match_ok, unspecified = self.engine.check_tools([
            vector, matching, 'Estimate propensity scores and then apply an unknown algorithm.'])
        self.assertTrue(vector_ok['reachability_passed'])
        self.assertIn('calculation_propensity_score_caliper_matching', match_ok['extracted_demands'])
        self.assertTrue(match_ok['reachability_passed'])
        self.assertFalse(unspecified['reachability_passed'])

    def test_specialist_method_context(self):
        steps = ['Fit Gaussian Mixture Models using BIC and assign each pixel to a regime.',
                 'Fit Gaussian Mixture Models using BIC and assign each pixel to a regime. Then train an LSTM.',
                 'Fit a neural network and compare models using BIC.']
        ok, mixed, other = self.engine.check_tools(steps)
        self.assertEqual(ok['operations'][0]['function'],'sklearn.mixture.GaussianMixture')
        self.assertFalse(mixed['reachability_passed'] or other['reachability_passed'])

    def test_dependencies_and_extension_availability(self):
        import copy
        async def verify(req, rid, *, mandatory=True, anchor=False):
            return dict(requirement_id=rid,mandatory=mandatory,is_anchor=anchor,
                        dataset_title=rid,bind_status='bindable' if anchor else 'unbound')
        prompt = {"data_description":{"dataset_name":"Rainfall"}}
        app = {"idea_id":"demo","required_datasets":[
            {"id":"soil","name":"SMAP","execution_requirement_level":"recommended"}],
            "task_plan":["Compute monthly mean rainfall",
                         {"id":2,"description":"Optional sensitivity analysis with SMAP",
                          "inputs":[{"source_kind":"required_dataset","source_id":"soil","role":"predictor"}]}]}
        def evaluate(a):
            prior = copy.deepcopy(a)
            with patch.object(self.engine,'check_dataset',side_effect=verify):
                result = asyncio.run(driver.run_rc(self.engine,[a],prompt))["per_application"][0]
            role = result["evidence"]["data_access_manifest"][-1]
            self.assertEqual(role["mandatory"],sr.build_query_components(prompt,a)[-1]["essential"])
            self.assertEqual(prior,a)
            return result
        extension = evaluate(app)
        self.assertTrue(extension["final_rc_passed"])
        self.assertEqual(extension["evidence"]["extension_resources"][0]["bind_status"],"unbound")
        app["task_plan"][1]["description"]="Fit a linear regression"
        for level in ("recommended","optional","required"):
            app["required_datasets"][0]["execution_requirement_level"]=level
            self.assertFalse(evaluate(app)["final_rc_passed"])
        app["required_datasets"][0]["execution_requirement_level"]="recommended"
        app["task_plan"]=["Use SMAP as the target variable for linear regression"]
        self.assertFalse(evaluate(app)["final_rc_passed"])
        app["task_plan"]=["Compute monthly mean rainfall"]
        self.assertTrue(evaluate(app)["final_rc_passed"])

    def test_upstream_dependency(self):
        from resource_check.roles import assess_dependencies
        roles, core = assess_dependencies({"required_datasets":[
            {"id":"d","name":"salinity","execution_requirement_level":"recommended"}],
            "task_plan":[{"id":1,"description":"Optional mean", "inputs":[
                {"source_kind":"required_dataset","source_id":"d","role":"target"}]},
                {"id":2,"description":"Run regression","inputs":[
                    {"source_kind":"step_output","source_id":"1"}]}]})
        self.assertEqual(core,{0,1})
        self.assertTrue(roles[0]["mandatory"])

    def test_task_weighting_missing_axis(self):
        rows = [dict(Alignment=8,Depth=9,RC=.8,Alignment_n=5),
                dict(Alignment=4,Depth=5,RC=.2,Alignment_n=1),
                dict(Alignment=None,Depth=1,RC=.5,Alignment_n=0)]
        out=summary.aggregate(rows)
        self.assertEqual(out["Weighting"],"equal_tasks")
        self.assertEqual([out[k+"_tasks"] for k in summary.AXES],[2,3,3])
        self.assertAlmostEqual(out["Volume"],.6*.5*.5)
