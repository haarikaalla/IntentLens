"""Explicit expected costs; clarification is an assumed response scenario, not observed benefit."""
from dataclasses import dataclass
import math

@dataclass(frozen=True)
class Costs:
    false_intervention:float=1.
    missed_help:float=1.
    question:float=.1
    response_probability:float=.5
    def __post_init__(self):
        if not all(math.isfinite(x)and x>=0 for x in [self.false_intervention,self.missed_help,self.question]):raise ValueError('Costs must be finite and nonnegative')
        if not math.isfinite(self.response_probability)or not 0<=self.response_probability<=1:raise ValueError('Response probability must be in [0,1]')

def decide(probability,costs=Costs(),allow_clarification=True):
    p=float(probability)
    if not math.isfinite(p)or not 0<=p<=1:raise ValueError('Help probability must be in [0,1]')
    losses={'STAY_SILENT':costs.missed_help*p,'OFFER_HELP':costs.false_intervention*(1-p)}
    if allow_clarification:losses['ASK_CLARIFICATION']=costs.question+(1-costs.response_probability)*min(losses.values())
    action=min(losses,key=losses.get) # Insertion order gives silence priority on ties.
    return {'action':action,'expected_costs':losses,'probability':p,'assumption':'A response perfectly reveals binary help need; nonresponse retains the original decision.'}

def explain(result):
    action=result['action'];return f"{action.replace('_',' ').title()} has the lowest expected cost ({result['expected_costs'][action]:.3f}) under the selected assumptions."
