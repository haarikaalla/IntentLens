"""Static research figures derived exclusively from executed audit counts."""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('--summary',default=str(Path(__file__).resolve().parents[1]/'results/cohort60_validation/cohort_summary.json'));a=p.parse_args();s=json.loads(Path(a.summary).read_text());out=Path(__file__).resolve().parents[1]/'results/plots';out.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
apps=list(s['applications']);valid=[s['applications'][k]['accepted']for k in apps];bad=[s['applications'][k]['excluded']for k in apps]
fig,ax=plt.subplots(figsize=(8,5),layout='constrained');ax.barh(apps,valid,color='#166f75',label='Eligible');ax.barh(apps,bad,left=valid,color='#e6b378',label='Excluded');ax.set_xlabel('Annotated task rows in the approved cohort');ax.set_title('Temporal eligibility varies across applications');ax.legend(frameon=False);fig.savefig(out/'cohort_eligibility.svg');fig.savefig(out/'cohort_eligibility.png',dpi=200);plt.close(fig)
fig,ax=plt.subplots(figsize=(7,4),layout='constrained');splits=list(s['splits']);x=list(range(4));neg=[s['splits'][k]['help']['0']for k in splits];pos=[s['splits'][k]['help']['1']for k in splits];minimum=[60,20,30,50]
ax.bar([i-.2 for i in x],neg,width=.4,label='No help',color='#166f75');ax.bar([i+.2 for i in x],pos,width=.4,label='Help needed',color='#c67135');ax.scatter(x,minimum,color='#202a38',marker='_',s=600,label='Minimum per label');ax.set_xticks(x,splits);ax.set_ylabel('Eligible help rows');ax.set_title('Help-label support falls below the planned protocol');ax.legend(frameon=False);fig.savefig(out/'help_support.svg');fig.savefig(out/'help_support.png',dpi=200);plt.close(fig)
print('Saved four audit figures; no model-performance plots generated.')
