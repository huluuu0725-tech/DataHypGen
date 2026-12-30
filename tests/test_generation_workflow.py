"""Offline checks for the inputs to generation and the actual questioning budget."""
from pathlib import Path
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock

import yaml

from datahypgen.mas.agents.idea_generation_agent import IdeaGenerationAgent
from datahypgen.mas.agents.idea_maturation_agent import IdeaMaturationAgent


def config(filename="debug_config.yaml"):
    return yaml.safe_load((Path(__file__).resolve().parents[1] / "config" / filename).read_text())


class GenerationWorkflowTests(IsolatedAsyncioTestCase):
    async def test_generation_inputs(self):
        agent = IdeaGenerationAgent(Mock(), {"_global_config": config()})
        idea = {
            "research_question": "Does temperature affect cloud cover?",
            "core_hypothesis": {"competing_prediction": "Cloud cover stays constant."},
            "computability_and_falsifiability": {"mechanism_relevant_contrast": "warm versus cool"},
            "novelty_constraints_and_value": {"if_supported": "warming", "if_falsified": "stable"},
        }
        agent._call_model = AsyncMock(return_value={"ideas": [idea] * 3})
        result = await agent.execute({
            "dataset_info": {"base_dataset": {"dataset_name": "MOD06_L2",
                                               "physical_domain": "marine", "spatial_resolution": "1km"}},
            "domain_knowledge": {"background_summary": "synthetic overview", "gaps": ["synthetic gap"],
                                 "clusters": ["synthetic cluster"], "suggestions": ["synthetic lead"],
                                 "raw": "unfiltered survey"},
            "candidate_datasets": [{"id": "NOAA/SST_V2", "title": "NOAA Marine SST",
                                    "physical_domain": "marine", "spatial_resolution": "5km",
                                    "observable": "sea_surface_temperature",
                                    "detail": {"cadence": {"unit": "day", "interval": 1}}}],
            "literature_review": [{"title": "Marine temperature evidence", "score": 9,
                                   "abstract": "Cloud cover and marine temperature."}],
        }, {})
        self.assertEqual(len(result["idea_candidates"]), 15)
        self.assertEqual(agent._call_model.await_count, 5)
        for call in agent._call_model.await_args_list:
            prompt = call.kwargs["prompt"]
            for token in ("synthetic overview", "synthetic gap", "synthetic cluster", "synthetic lead",
                          "sea_surface_temperature", "coverage_role"):
                self.assertIn(token, prompt, token)
            self.assertNotIn("unfiltered survey", prompt)
            self.assertNotIn("NOAA/SST_V2", prompt)

    async def test_questioning_limits(self):
        for filename in ("config.yaml", "debug_config.yaml"):
            cfg = config(filename)
            settings = cfg["planning"]["idea_maturation"]
            self.assertEqual(settings["max_iteration_rounds"], 5)
            self.assertEqual(settings["revision_stall_rounds"], 1)
            for rounds, depth, score, converged, expected in (
                (5, 10, .5, False, 5), (9, 20, .5, False, 5), (3, 10, .5, False, 3),
                (5, 6, .5, False, 3), (5, 10, .9, False, 0), (5, 10, .5, True, 1)
            ):
                with self.subTest(filename=filename, rounds=rounds, depth=depth, expected=expected):
                    settings.update(max_iteration_rounds=rounds, max_tree_depth=depth)
                    agent = IdeaMaturationAgent(Mock(), {"_global_config": cfg})
                    agent._score_selection_fv = AsyncMock(return_value={
                        "valid": True, "feasibility": score, "value": score, "fv_product": score**2,
                    })
                    agent.dual_tree.grow_depth_pair = AsyncMock(return_value=([], {"dormant_branches": []}, []))
                    agent.dual_tree.is_converged = Mock(return_value=converged)
                    agent._final_definition_consistency_check = AsyncMock(return_value={"consistent": True})
                    agent._final_directional_check = AsyncMock(return_value=None)
                    await agent._mature_idea(idea={"idea_id": "trial", "idea_type": "impact_assessment",
                                                   "research_question": "Does rainfall affect flow?"},
                                             dataset_info={})
                    self.assertEqual(agent.dual_tree.grow_depth_pair.await_count, expected)
                    agent._final_definition_consistency_check.assert_awaited_once()
