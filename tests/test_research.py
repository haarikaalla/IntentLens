"""Explicitly synthetic unit fixtures; none are GUIDE samples or benchmark results."""
import sys,unittest,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import torch
from intentlens.modeling import IntentLens,masked_loss
from intentlens.uncertainty import fit_temperature,probabilities,mc_dropout
from intentlens.decision import Costs,decide
from intentlens.metrics import evaluate
from intentlens.experiment import require_supported_cohort,check_features

class ResearchTests(unittest.TestCase):
 def setUp(self):torch.manual_seed(7);torch.set_num_threads(1)
 def test_candidate_permutation_changes_only_intent_order(self):
  model=IntentLens(8,6,8,heads=2).eval();x=torch.randn(3,4,8);c=torch.randn(3,4,6);order=[2,0,3,1]
  with torch.no_grad():a=model(x,c);b=model(x,c[:,order])
  self.assertTrue(torch.allclose(a['intent'][:,order],b['intent'],atol=1e-6));self.assertTrue(torch.equal(a['help'],b['help']))
 def test_missing_labels_do_not_train_other_heads(self):
  model=IntentLens(8,6,8,mode='mean',heads=2);out=model(torch.randn(2,4,8),torch.randn(2,4,6));loss=masked_loss(out,{'help':torch.tensor([0,1]),'behaviour':torch.tensor([-100,-100]),'intent':torch.tensor([-100,-100])});loss.backward()
  self.assertIsNone(model.behaviour.weight.grad);self.assertIsNotNone(model.help.weight.grad)
 def test_temporal_order_control(self):
  x=torch.randn(2,4,8);pool=IntentLens(8,6,8,mode='mean',heads=2).eval();temporal=IntentLens(8,6,8,heads=2).eval()
  with torch.no_grad():
   self.assertTrue(torch.allclose(pool(x)['help'],pool(x.flip(1))['help'],atol=1e-6));self.assertFalse(torch.allclose(temporal(x)['help'],temporal(x.flip(1))['help'],atol=1e-7))
 def test_temperature_preserves_argmax_and_improves_nll(self):
  z=np.array([[9,0],[0,9],[0,9],[9,0]],float);y=np.array([0,1,0,1]);t=fit_temperature(z,y)
  self.assertTrue(np.array_equal(z.argmax(1),probabilities(z,t).argmax(1)));self.assertLess(evaluate(y,probabilities(z,t))['nll'],evaluate(y,probabilities(z))['nll'])
 def test_dropout_variance_and_state_restoration(self):
  m=IntentLens(8,6,8,heads=2,dropout=.5).eval();r=mc_dropout(m,torch.randn(2,4,8),passes=5)
  self.assertGreater(float(r['help']['variance'].sum()),0);self.assertFalse(m.training)
 def test_cost_threshold_equivalence(self):
  for fp in [.25,1,4]:
   for p in np.linspace(0,1,101):
    r=decide(p,Costs(fp,1),False);expected='OFFER_HELP'if fp*(1-p)<p else'STAY_SILENT';self.assertEqual(r['action'],expected)
 def test_uninformative_question_never_optimal(self):
  for p in np.linspace(0,1,51):self.assertNotEqual(decide(p,Costs(1,1,.1,0))['action'],'ASK_CLARIFICATION')
 def test_perfect_predictions_zero_risk(self):
  r=evaluate([0,1],[[1.,0.],[0.,1.]]);self.assertEqual(r['brier'],0);self.assertEqual(r['aurc_discrete_mean_prefix_risk'],0)
 def test_training_gate(self):
  with self.assertRaisesRegex(ValueError,'TRAINING BLOCKED'):require_supported_cohort({'support_gates_passed':False})
 def test_invalid_probability_rejected(self):
  with self.assertRaises(ValueError):decide(float('nan'))
class IntegrationTests(unittest.TestCase):
 def test_feature_training_checkpoint_calibration_prediction_roundtrip_fixture(self):
  # Synthetic software fixture, deliberately NOT an approved benchmark cohort.
  from intentlens.experiment import run
  rng=np.random.default_rng(22);splits=np.repeat(['train','validation','calibration','test'],27);tasks=np.tile(np.repeat(['behaviour','intent','help'],9),4);labels=np.tile(np.concatenate([np.arange(9),np.arange(9)%4,np.arange(9)%2]),4);n=len(labels)
  data={'frames':rng.normal(size=(n,3,8)).astype('float32'),'candidates':rng.normal(size=(n,4,6)).astype('float32'),'task':tasks,'label':labels,'sample_id':np.array([f'fixture{i}'for i in range(n)]),'video_id':np.array([f'{s}_fixture{i%4}'for i,s in enumerate(splits)]),'split':splits,'application':np.repeat('fixture',n)}
  with tempfile.TemporaryDirectory()as folder:
   result=run(data,{'seed':22,'epochs':1,'batch_size':12,'model':{'mode':'mean','hidden':8,'heads':2}},folder)
   self.assertEqual(set(result),{'behaviour','intent','help'});self.assertTrue((Path(folder)/'model.pt').exists());self.assertEqual(len((Path(folder)/'predictions.jsonl').read_text().splitlines()),27)
 def test_classical_feature_baseline_fixture(self):
  from intentlens.baselines import fit_classical,engineered_visual_features
  rng=np.random.default_rng(1);x=rng.normal(size=(20,3,4));y=np.arange(20)%2;model=fit_classical(x,y)
  self.assertEqual(model.predict_proba(engineered_visual_features(x)).shape,(20,2))
 def test_demo_has_no_exceptions(self):
  from streamlit.testing.v1 import AppTest
  app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'app/demo.py')).run(timeout=30)
  self.assertEqual(len(app.exception),0);self.assertGreater(len(app.warning),0)
if __name__=='__main__':unittest.main()
