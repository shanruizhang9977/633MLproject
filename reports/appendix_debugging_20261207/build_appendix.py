"""Build a reproducible appendix from recorded results and checkpoint diagnostics."""
from pathlib import Path
import csv
from datetime import datetime, timezone
import hashlib
import html
import json
import math
import os
import re
import shutil
import sys
import zipfile

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
sys.path.insert(0, str(ROOT/'iSogCLR/bimodal_exps'))
from log_paths import log_directory
os.environ['MPLCONFIGDIR']=str(OUT/'.mplconfig')
sys.path.insert(0,str(OUT/'.deps'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER,TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,KeepTogether,PageBreak
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from pypdf import PdfReader

FIG=OUT/'figures';FIG.mkdir(exist_ok=True)
DATA=OUT/'data';DATA.mkdir(exist_ok=True)
results=json.loads((ROOT/'validation/results_20261207/comparison_summary.json').read_text())['results']
D=json.loads((OUT/'checkpoint_diagnostics.json').read_text())
diag=D['checkpoint_diagnostics']
lookup={r['run_name']:r for r in results}
audit=json.loads((ROOT/'validation/audit_20261207/audit_conclusion.json').read_text())
state=json.loads((ROOT/'validation/audit_20261207/criterion_state_inspection.json').read_text())
source=json.loads((ROOT/'validation/fix_validation_20261207/source_logv2_manifest.json').read_text())
primary_names=[
 'sogclr__adam__logv2','sogclr__adamw__logv2','sogclr__sgd__logv2',
 'isogclr_new__adam__logv2','isogclr_new__adamw__logv2','isogclr_new__sgd__logv2',
 'clip__adam__learning_rate_0.0002__weight_decay_0.000001__control',
 'clip__sgd__learning_rate_0.003__weight_decay_0.0001__control']
support_names=['clip__adam__learning_rate_0.0002__weight_decay_0.0001__control',
 'clip__sgd__learning_rate_0.0003__weight_decay_0.0001__control']
ids=['S1','S2','S3','I1','I2','I3','C1','C2','C3','C4']
selected=[dict(lookup[n],appendix_id=key) for key,n in zip(ids,primary_names+support_names)]
byid={r['appendix_id']:r for r in selected}
labels={'S1':'SogCLR / Adam','S2':'SogCLR / AdamW','S3':'SogCLR / SGD',
        'I1':'iSogCLR / Adam','I2':'iSogCLR / AdamW','I3':'iSogCLR / SGD',
        'C1':'CLIP / Adam (selected control)','C2':'CLIP / SGD (selected control)',
        'C3':'CLIP / Adam (supporting control)','C4':'CLIP / SGD (supporting control)'}
for r in results:
    score=sum(r[k] for k in ['coco_image_to_text_recall_at_1_pct','coco_text_to_image_recall_at_1_pct','imagenet_top_1_pct'])/3
    assert math.isclose(score,r['course_score'],abs_tol=1e-12)

def baseline(r):return lookup[r['loss']+'__'+r['optimizer']]
def fmt(v,n=3):return f'{float(v):.{n}f}'
def cfgnum(v):return format(float(v),'.6f').rstrip('0').rstrip('.')
def wordnorm(name):return diag[name]['selected_weight_statistics']['text_encoder.embeddings.word_embeddings.weight']['norm']
def tau(name,mod):return diag[name]['temperature_statistics'][mod]

# Standalone scientific figures: fixed scales, labeled values, no inferred error bars.
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9,'axes.titlesize':10,
 'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,
 'figure.dpi':120,'savefig.dpi':300})
BLUE='#22577A';ORANGE='#C26B2B';GRAY='#8C9298';GREEN='#26765D'
def savefig(fig,name):
    fig.savefig(FIG/(name+'.png'),dpi=300,bbox_inches='tight',facecolor='white')
    fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight',facecolor='white')
    plt.close(fig)

fig,ax=plt.subplots(figsize=(7.1,3.05))
y=np.arange(6)
old=[baseline(r)['course_score'] for r in selected[:6]];new=[r['course_score'] for r in selected[:6]]
ax.barh(y-.18,old,height=.34,color=GRAY,label='Original implementation')
ax.barh(y+.18,new,height=.34,color=BLUE,label='Corrected v2')
ax.set_yticks(y,[labels[k] for k in ids[:6]]);ax.invert_yaxis();ax.set_xlim(0,20.8)
ax.set_xlabel('Course score (percentage points)');ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True)
for i,(a,b) in enumerate(zip(old,new)):
    ax.text(a+.13,i-.18,f'{a:.2f}',va='center',fontsize=8)
    ax.text(b+.13,i+.18,f'{b:.2f}',va='center',fontsize=8)
ax.legend(loc='lower right',fontsize=8,frameon=False)
fig.tight_layout();savefig(fig,'v2_before_after')

fig,axes=plt.subplots(1,2,figsize=(7.1,3.2),sharey=True)
for ax,opt,xkey,names,title in [
 (axes[0],'Adam','weight_decay',['clip__adam',support_names[0],primary_names[6]],'Adam: weight-decay control'),
 (axes[1],'SGD','learning_rate',['clip__sgd',primary_names[7],support_names[1]],'SGD: learning-rate control')]:
    pts=sorted([lookup[n] for n in names],key=lambda r:r[xkey])
    ax.plot([r[xkey] for r in pts],[r['course_score'] for r in pts],color=BLUE,linewidth=1.3)
    for r in pts:
        original=r['group']=='original'
        ax.scatter(r[xkey],r['course_score'],s=38,marker='D' if original else 'o',color=GRAY if original else BLUE,zorder=3)
        ax.annotate(f"{r['course_score']:.2f}",(r[xkey],r['course_score']),xytext=(0,8),textcoords='offset points',ha='center',fontsize=8)
    ax.set_xscale('log');ax.set_title(title);ax.set_xlabel('Weight-decay coefficient' if xkey=='weight_decay' else 'Peak learning rate')
    ax.set_ylim(-.5,17.5);ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
axes[0].set_ylabel('Course score (percentage points)')
fig.tight_layout();savefig(fig,'clip_control_scores')

fig,axes=plt.subplots(1,2,figsize=(7.1,3.2),sharex=True,sharey=True)
for ax,names,leg,title in [
 (axes[0],['clip__adam',support_names[0],primary_names[6]],['WD = 0.02 (original)','WD = 0.0001','WD = 0.000001'],'CLIP + Adam'),
 (axes[1],['clip__sgd',primary_names[7],support_names[1]],['LR = 0.03 (original)','LR = 0.003','LR = 0.0003'],'CLIP + SGD')]:
    for name,label,color,style in zip(names,leg,[GRAY,ORANGE,BLUE],['--','-','-']):
        r=lookup[name];rows=[json.loads(s) for s in (log_directory(r['run_directory'])/'train_log.jsonl').read_text().splitlines() if s.strip()]
        ax.plot(range(1,31),[float(v['train_loss_ita']) for v in rows],label=label,color=color,linestyle=style,linewidth=1.4)
    ax.axhline(math.log(128),color='#444444',linestyle=':',linewidth=.9)
    ax.set_title(title);ax.set_xlabel('Epoch');ax.grid(alpha=.15);ax.set_xlim(1,30);ax.set_ylim(-.12,5.7)
    ax.legend(fontsize=6.8,frameon=False,loc='upper right')
axes[0].set_ylabel('Mean training cross-entropy')
fig.tight_layout();savefig(fig,'clip_training_curves')

# Content is shared by PDF, Word, and the LaTeX fragment.
blocks=[]
def heading(text):blocks.append({'type':'heading','text':text})
def paragraph(text):blocks.append({'type':'paragraph','text':text})
def table(caption,headers,rows,widths=None):blocks.append({'type':'table','caption':caption,'headers':headers,'rows':rows,'widths':widths})
def figure(name,caption):blocks.append({'type':'figure','name':name,'caption':caption})
def equation(name,lines,caption=''):
    height=.42*len(lines)+.18
    fig=plt.figure(figsize=(7.1,height))
    for i,line in enumerate(lines):fig.text(.03,1-(i+.75)/(len(lines)+.2),'$'+line+'$',fontsize=11,va='center')
    fig.savefig(FIG/(name+'.png'),dpi=300,bbox_inches='tight',facecolor='white')
    fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight',facecolor='white');plt.close(fig)
    blocks.append({'type':'equation','name':name,'tex':lines,'caption':caption})

paragraph('<b>Scope.</b> This appendix reports results measured from this project’s own completed checkpoints. The primary updated comparison contains six corrected SogCLR/iSogCLR runs and two selected CLIP controls: the best tested Adam weight decay and the best tested SGD learning rate under the course score. The other two tested CLIP controls are also reported, so the selection is transparent. Original runs are retained as historical references; no numerical result below is copied from a specification or an external paper.')
heading('A.1 Experimental protocol and interpretation')
paragraph('All models used a ResNet-50 image encoder, DistilBERT-base-uncased text encoder, and 256-dimensional linear projection heads. The encoders were initialized from pretrained caches and then fine-tuned on 100,000 CC3M image–text pairs. Each run used 30 epochs, batch size 128, seed 42, mixed-precision encoder training, and one NVIDIA A100 PCIe GPU with 40 GB memory. The data loader dropped the last partial batch, giving 781 attempted updates per epoch. Warmup lasted 500 batches at the inherited 100-batch scheduler cadence, followed by cosine decay. Full validation ran once after training; model weights were saved to checkpoint_30.pth and full interruption-recovery state was saved every epoch.')
paragraph('The original Adam/AdamW settings were peak learning rate 0.0002 and weight-decay coefficient 0.02. SGD used peak learning rate 0.03, weight decay 0.0001, and Nesterov momentum 0.9. CLIP and SogCLR used fixed temperature 0.01. SogCLR-family normalization used fixed γ = 0.8; no gamma novelty experiment is included. The CLIP controls changed only the named learning-rate or weight-decay parameter. The cosine-schedule form, warmup count, architecture, augmentation, seed, temperature, epochs, and data remained fixed. Gradient-norm clipping was not applied in either the original or updated experiments, although the inherited argument parser contained a max_norm option.')
paragraph('Evaluation used the supplied MS-COCO subset of 5,000 images and 25,009 captions, and ImageNet validation with 50,000 images in 1,000 classes. The course score is the arithmetic mean of image-to-text Recall@1, text-to-image Recall@1, and ImageNet text-classifier Top-1, all expressed as percentages:')
equation('course_score_equation',[r'S = \frac{R_{I\to T}@1 + R_{T\to I}@1 + A_{\mathrm{IN}}@1}{3}.'])
paragraph('Random ranking has expected COCO Recall@1 of approximately 0.02% in each direction, while uniform ImageNet guessing has expected Top-1 of 0.10%; the corresponding expected course score is approximately 0.0467. This supplies a meaningful reference for the very small scores. Numerical values in the tables are rounded; the companion CSV retains full precision.')
paragraph('The term CLIP refers here to the project’s symmetric image–text contrastive-loss implementation, not an OpenAI-released jointly pretrained checkpoint [1]. The installed timm configuration resolves the visual initializer to resnet50.a1_in1k, whose weights were trained on ImageNet-1k [6]. Thus ImageNet “zero-shot” describes the final prompt-based classifier without an ImageNet-trained classification head during the CC3M experiment; it does not mean that the visual backbone had never received ImageNet supervision. Absolute accuracies should be interpreted within this course protocol.')
heading('A.2 Updated quantitative results')
rows=[]
for r in selected[:8]:
    rows.append([r['appendix_id'],labels[r['appendix_id']],fmt(r['coco_image_to_text_recall_at_1_pct']),
        fmt(r['coco_text_to_image_recall_at_1_pct']),fmt(r['imagenet_top_1_pct']),fmt(r['course_score'],4)])
table('Table A1. Primary updated comparison: six corrected runs and two selected CLIP controls. All metric values are percentages; course scores are their prescribed mean.',
      ['ID','Model / optimizer','COCO I→T R@1','COCO T→I R@1','ImageNet Top-1','Course score'],rows,[.055,.265,.17,.17,.17,.17])
paragraph('The highest observed course score was 17.8315 for corrected iSogCLR + SGD (I3), followed by 17.5894 for corrected SogCLR + SGD (S3). Their gap is 0.2420 percentage points. This is a ranking of the measured seed-42 runs, not a statistical claim of superiority. Corrected iSogCLR + AdamW (I2) obtained the strongest ImageNet Top-1, 27.670%, whereas iSogCLR + SGD obtained the strongest image-to-text Recall@1, 17.300%. Corrected SogCLR + AdamW obtained the strongest text-to-image Recall@1 among the eight primary updated models, 10.408%.')
co_rows=[];in_rows=[]
for r in selected:
    co_rows.append([r['appendix_id']]+[fmt(r[f'coco_{direction}_recall_at_{k}_pct']) for direction in ['image_to_text','text_to_image'] for k in [1,5,10]])
    in_rows.append([r['appendix_id']]+[fmt(r[f'imagenet_top_{k}_pct']) for k in [1,3,5,10]]+[fmt(r['course_score'],4)])
table('Table A2. Complete COCO retrieval metrics. C3 and C4 are the additional, non-selected controls reported for completeness.',
      ['ID','I→T R@1','I→T R@5','I→T R@10','T→I R@1','T→I R@5','T→I R@10'],co_rows,[.065]+[.155]*6)
table('Table A3. Complete ImageNet zero-shot classifier metrics and course scores for the eight primary models and two supporting controls.',
      ['ID','Top-1','Top-3','Top-5','Top-10','Course score'],in_rows,[.08,.18,.18,.18,.18,.20])
changes=[]
for r in selected[:6]:
    old=baseline(r)
    changes.append([r['appendix_id'],fmt(old['course_score'],4),fmt(r['course_score'],4),f"{r['course_score']-old['course_score']:+.4f}",
       f"{r['coco_image_to_text_recall_at_1_pct']-old['coco_image_to_text_recall_at_1_pct']:+.3f}",
       f"{r['coco_text_to_image_recall_at_1_pct']-old['coco_text_to_image_recall_at_1_pct']:+.3f}",
       f"{r['imagenet_top_1_pct']-old['imagenet_top_1_pct']:+.3f}"])
table('Table A4. Original-to-v2 differences. Changes are percentage points, not relative percent changes.',
 ['ID','Original score','V2 score','Δ score','Δ I→T R@1','Δ T→I R@1','Δ IN Top-1'],changes,[.06,.15,.15,.15,.16,.16,.17])
figure('v2_before_after','Figure A1. Course scores before and after the implementation correction. The same seed and stated training design were used. SogCLR v2 changes the numerical implementation; iSogCLR v2 additionally changes the effective temperature-update parameters. No error bars are drawn because each setting has one training seed.')
paragraph('The numerical correction improved SogCLR + AdamW by 0.6880 points and SogCLR + SGD by 0.8700 points, but SogCLR + Adam fell from 0.1580 to the chance-level 0.0467. The correction therefore did not generally rescue Adam. For iSogCLR, Adam improved by 0.4406 points but remained poor, AdamW fell by 0.2172, and SGD improved by 0.3320. The AdamW trade-off is informative: ImageNet Top-1 rose by 0.820 points while image-to-text and text-to-image R@1 fell by 0.440 and 1.032 points, respectively. The combined score can conceal such task-specific changes.')
heading('A.3 Numerical defect: a fixed epsilon on a rescaled state')
paragraph('SogCLR estimates normalization over negative examples through a per-sample exponential moving average [2]. In the historical project implementation, negative exponentials were shifted by a stored maximum b to avoid overflow. Let ℓ denote a temperature-scaled negative similarity difference and let s be the corresponding shifted moving average. The implemented weight was exp(ℓ − b)/(s + ε), whereas the normalization without the artificial floor is exp(ℓ − b)/s. Their ratio is:')
equation('epsilon_equation',[r'\frac{w_{\epsilon}}{w_0}=\frac{s}{s+\epsilon}.'])
paragraph('A shift in b and the compensating rescaling of s should not change the represented estimator. Adding a fixed epsilon in the shifted coordinates breaks that property: s can become far smaller than epsilon even when the underlying unshifted normalizer is legitimate. The iSogCLR variant used a hard floor max(s, ε), with attenuation factor s/max(s, ε), leading to the same scale dependence. This is a defect in this project’s numerical realization, not a claimed flaw in the SogCLR or iSogCLR objectives.')
si=state['sogclr__adamw']['s_I']['fraction_below_epsilon'];st=state['sogclr__adamw']['s_T']['fraction_below_epsilon']
paragraph(f'Checkpoint inspection of the original SogCLR + AdamW run found {100*si:.2f}% of image-side and {100*st:.2f}% of text-side normalization states below the historical epsilon of 10⁻⁸. A controlled feature-level FP64 probe on one fixed real batch compared the implemented floor with a negligible diagnostic floor while keeping the other inputs fixed. The gradient-norm ratios were 0.415 for SogCLR + AdamW, 0.834 for SogCLR + SGD, and 0.949 for iSogCLR + AdamW. The 0.415 ratio is a 58.5% reduction in the norm of that batch’s gradient; it is not a claim that every gradient coordinate or every training batch was reduced by the same amount. A separate equivalent-rescaling stress test also reproduced the failure.')
paragraph('The corrected implementation stores the moving average directly in log space, masks positive-pair diagonal entries before reduction, and uses logsumexp/logaddexp instead of shifted exponentials plus an absolute denominator epsilon [5]. For mean normalization, one direction can be written as:')
equation('log_ema_equation',[
 r'\log g_t=\operatorname{logsumexp}_{j\ne i}(\ell_{ij})-\log(B-1),',
 r'\log s_t=\operatorname{logaddexp}\!\left(\log(1-\gamma)+\log s_{t-1},\;\log\gamma+\log g_t\right),',
 r'w_{ij}=\exp\!\left(\ell_{ij}-\log s_t\right).'])
paragraph('The iSogCLR sum-normalization form omits the −log(B−1) term in log g. The inherited first-epoch initialization rule is preserved. Similarities, normalization, and moving-average arithmetic use at least FP32 outside encoder autocast. Eleven regression tests passed on CPU and GPU, including independent FP64 value/gradient references, extreme negative logits, equivalent log-scale shifts, parameter wiring, and loss-state restoration. A separate real-GPU test saved and restored model, optimizer, scheduler, AMP scaler, normalization states, per-sample temperatures, momentum, and RNG state exactly. Legacy full training states are rejected for the new loss-state version; model-only checkpoints remain loadable.')
paragraph('The SogCLR before/after comparison estimates the effect of this numerical-fix bundle, including FP32 loss arithmetic. It is not an isolated epsilon-only experiment. Its gains for AdamW and SGD are consistent with recovering useful gradient contributions, but one run per setting cannot prove a universal gain. The continued failure of SogCLR + Adam shows that fixing normalization is insufficient when the optimization trajectory reaches a poor solution.')
heading('A.4 iSogCLR temperature dynamics and the configuration correction')
paragraph('Individualized temperatures were already updated in the original active iSogCLR path [3]. The configuration error was that the launcher recorded eta_init = 0.03 and beta_u = 0.9 while the criterion silently used eta_init = 10⁻⁵ and beta_u = 0.5. The corrected implementation forwards and records the requested values. Thus v2 applies a temperature step size 3,000 times larger than the historical effective value, together with a different gradient-averaging coefficient. These changes are confounded with the normalization correction in the current iSogCLR before/after comparison.')
equation('tau_update_equation',[
 r'u_i\leftarrow(1-\beta_u)u_i+\beta_u\operatorname{clip}(G_{\tau_i},-5,5),',
 r'\tau_i\leftarrow\operatorname{clip}(\tau_i-\eta_{\tau}u_i,\;0.005,\;0.05).'])
paragraph('Here β_u weights the new temperature-gradient observation; it is distinct from SGD’s Nesterov momentum coefficient. The active implementation maintains separate image-side and text-side temperatures and momentum for each training identity. Final checkpoint statistics below cover the 100,000 used identities per modality, rather than the unused capacity of the preallocated arrays.')
trows=[]
for ident in ['I1','I2','I3']:
    r=byid[ident]
    for mod,label in [('tau_I','Image'),('tau_T','Text')]:
        s=tau(r['run_name'],mod)
        trows.append([ident,label,fmt(s['mean'],6),fmt(s['std'],6),fmt(100*s['fraction_at_lower_bound'],2),fmt(100*s['fraction_at_upper_bound'],2)])
table('Table A5. Final v2 per-sample temperature distributions. Bound columns give the percentage of training identities at τ = 0.005 or τ = 0.05.',
 ['ID','Modality','Mean τ','Std. dev.','At lower bound (%)','At upper bound (%)'],trows,[.06,.11,.17,.17,.245,.245])
paragraph('The stronger v2 runs have nonzero temperature variance, establishing that the implemented mechanism is individualized rather than a hidden fixed scalar. For example, image-side τ has standard deviation 0.021253 for AdamW and 0.017250 for SGD. These distributions are nevertheless strongly concentrated at the boundaries: AdamW has 58.83% of image temperatures at the lower bound and 33.95% at the upper bound; SGD has 74.90% and 15.61%, respectively. By contrast, the v2 Adam run places all image and text temperatures at the lower bound. The original effective small-step runs had much narrower temperature distributions and no samples at either bound in the inspected final states.')
paragraph('The first-step boundary behavior follows analytically from the configured values. On a freshly initialized current-batch normalizer, the temperature gradient is ρ − KL(q || U), where q is the negative-sample distribution and U is uniform over B−1 negatives. Since KL(q || U) ≤ log(B−1), setting ρ = 8 and B = 128 gives a strictly positive lower bound:')
equation('tau_bound_equation',[
 r'G_{\tau_i}\geq 8-\log(127)\approx 3.156,',
 r'\eta_{\tau}\beta_u\operatorname{clip}(G_{\tau_i},-5,5)\geq 0.03\times0.9\times3.156\approx0.0852.'])
paragraph('Even after clipping the gradient to [−5, 5], this minimum proposed decrement is larger than the 0.005 distance from the initial temperature 0.01 to its lower bound. Thus every sample processed under the first-epoch current-batch initialization rule reaches the lower bound on its first update. Later moving-average history can change the sign and magnitude of the gradient and permit upward updates. This explains why a large step can create boundary-heavy temperatures without implying that the update code is disabled. It also motivates the hypothesis that more aggressive temperature motion contributes to the mixed retrieval/transfer results. Boundary occupancy alone does not prove harmful instability or establish causality: it can also be a consequence of collapsed representations. An isolated temperature-step/averaging ablation is still needed.')
heading('A.5 Controlled CLIP experiments: separating optimizer settings from implementation defects')
paragraph('Each CLIP control was trained afresh from the common pretrained initialization, with one parameter changed relative to its original baseline. Original baseline checkpoints were retained as evaluation references; they were not used to initialize the controls. The CLIP loss and training-loop ASTs matched the historical baseline implementation; the global-contrastive loss changes are inactive for CLIP. Adam’s learning rate remained 0.0002 while weight decay was reduced from 0.02 to 0.0001 or 0.000001. SGD’s weight-decay coefficient remained 0.0001 while peak learning rate was reduced from 0.03 to 0.003 or 0.0003. Four controls were trained and evaluated; C1 and C2 are the best observed course-score settings within those small grids.')
control_order=['clip__adam',primary_names[6],support_names[0],'clip__sgd',primary_names[7],support_names[1],'clip__adamw']
control_rows=[]
for name in control_order:
    r=lookup[name]
    tag=next((x['appendix_id'] for x in selected if x['run_name']==name),'Original '+r['optimizer'].upper())
    control_rows.append([tag,cfgnum(r['learning_rate']),cfgnum(r['weight_decay']),fmt(r['final_training_loss']),fmt(r['course_score'],4)])
table('Table A6. CLIP controls and original references. “Final loss” is the last epoch’s mean CLIP cross-entropy. AdamW is a contextual reference, not an additional control run.',
 ['Run','Learning rate','Weight decay','Final loss','Course score'],control_rows,[.25,.19,.20,.17,.19])
figure('clip_control_scores','Figure A2. One-factor CLIP controls. Gray diamonds denote the original baselines and blue circles the new controls. The connected points visualize the tested settings, not a fitted response curve or an estimate of the optimum. All runs use seed 42.')
paragraph('For Adam, reducing the weight-decay coefficient from 0.02 to 0.0001 raised the course score from 3.8916 to 12.1357; reducing it to 0.000001 raised the score to 14.4769, an absolute gain of 10.5852 points. The latter slightly exceeds the original AdamW score of 14.3435 by 0.1333 points, which is too small to treat as a reliable optimizer ranking without repetitions. The intervention supplies strong evidence that the original Adam setting was over-regularized for this CLIP experiment; it does not imply that every Adam failure in another loss family has the same cause.')
paragraph('The implementation uses coupled L2 regularization in Adam, so the decay term is added to the gradient before adaptive-moment accumulation. AdamW instead applies decay separately from those moments [4]. Equal numerical coefficients therefore do not impose equivalent regularization. Where the task gradient is small, the L2 term can strongly influence the adaptive update. Selected final parameter norms provide a consistent measured signature of shrinkage:')
norm_names=['clip__adam',support_names[0],primary_names[6],'clip__adamw','sogclr__adam','sogclr__adam__logv2','isogclr_new__adam__logv2']
norm_rows=[]
for name in norm_names:
    title={'clip__adam':'CLIP Adam, original WD 0.02',support_names[0]:'CLIP Adam, WD 0.0001',primary_names[6]:'CLIP Adam, WD 0.000001',
     'clip__adamw':'CLIP AdamW, original','sogclr__adam':'SogCLR Adam, original','sogclr__adam__logv2':'SogCLR Adam, v2','isogclr_new__adam__logv2':'iSogCLR Adam, v2'}[name]
    sd=diag[name]['selected_weight_statistics']
    norm_rows.append([title,fmt(sd['text_encoder.embeddings.word_embeddings.weight']['norm'],4),fmt(sd['text_proj.weight']['norm'],4),fmt(sd['vision_proj.weight']['norm'],4)])
table('Table A7. Frobenius norms of selected final parameter matrices. Shapes are identical across these runs. These are parameter norms, not normalized feature norms or direct measurements of gradient dominance.',
 ['Run','Text embedding matrix','Text projection','Vision projection'],norm_rows,[.43,.23,.17,.17])
paragraph(f'The CLIP text-embedding matrix norm increases from {wordnorm("clip__adam"):.3f} at weight decay 0.02 to {wordnorm(support_names[0]):.3f} at 0.0001 and {wordnorm(primary_names[6]):.3f} at 0.000001, alongside the score recovery. The AdamW reference is {wordnorm("clip__adamw"):.3f}. This ordered association supports the over-regularization mechanism. A norm alone is insufficient evidence of feature collapse: uniformly rescaling a projection matrix can leave its normalized features unchanged, and final norms do not measure gradient dominance throughout training. Here the interpretation rests on the controlled score recovery together with the shrinkage signature. SogCLR + Adam v2 remains severely contracted, with text-embedding norm {wordnorm("sogclr__adam__logv2"):.6f}; lowering its weight decay has not yet been tested, so transferring the CLIP explanation to that run remains a hypothesis.')
paragraph('For SGD, reducing peak learning rate from 0.03 to 0.003 raised the course score from 0.0540 to 13.0489, a gain of 12.9949 points. Reducing it further to 0.0003 gave 11.9712. The original final cross-entropy, 4.852, is approximately log(128), as expected for uniform batch predictions. The earlier full-COCO feature audit measured essentially constant original text embeddings, with mean pairwise cosine approximately 1 and mean feature variance approximately 1.9 × 10⁻¹⁶. The lower-rate controls finish with cross-entropies 0.208 and 0.982, respectively, providing direct evidence of successful fitting in settings that avoided the original uninformative trajectory.')
figure('clip_training_curves','Figure A3. Recorded CLIP training cross-entropies under the controlled interventions. The dotted reference is log(128). Losses are comparable within CLIP; SogCLR-family surrogate losses are not on the same scale and are intentionally omitted. Epoch losses are recorded to three decimal places.')
paragraph('At fixed CLIP temperature 0.01, similarity gradients include an inverse-temperature factor of 100; a peak learning rate 0.03 with Nesterov momentum can therefore produce large parameter updates. The controls strongly support an unsuitable learning-rate setting as the practical cause of the original CLIP + SGD failure. They do not isolate every component of the mechanism: with SGD, lowering learning rate also lowers the cumulative effect of its coupled weight-decay update even when the coefficient is held fixed. Furthermore, the 0.0003 control has slightly higher ImageNet Top-1 than the 0.003 control but lower retrieval and course score. Its higher final training loss is consistent with slower optimization over the fixed 30-epoch budget, rather than evidence that smaller rates are universally better.')
paragraph('Near-zero SogCLR-family surrogate loss should not be interpreted as successful learning. When embeddings become identical, positive and negative similarities coincide, their differences can vanish, and the reported weighted-difference surrogate can approach zero despite chance-level retrieval. Similarly, the uniform-prediction CLIP solution has cross-entropy log(B) and can have cancelling feature gradients when the compared features are identical. This explains why finite loss, a completed job, or a small surrogate objective is insufficient evidence of a useful representation.')
heading('A.6 Evidence strength, remaining uncertainty, and reporting limits')
paragraph('<b>Established in this experiment.</b> The stored scores are measurements from actual completed runs, and all ten updated training/evaluation pairs completed with exit code 0:0. Configuration checks confirmed 30 epochs, batch size 128, seed 42, matching final checkpoints, and the intended single-factor CLIP interventions. The original audit checked dataset identities, COCO caption ownership, ImageNet class order, strict model loading, full-state checkpoint consistency, independent metric oracles, and 4,590 historical learning-rate log observations. The numerical floor defect and the historical iSogCLR parameter-wiring mismatch were reproduced directly. The CLIP controls show large setting-dependent recoveries.')
paragraph('<b>Supported but not fully isolated.</b> The epsilon mechanism is mathematically and numerically demonstrated, while its exact contribution to each final-score change is not isolated from the FP32 numerical refactor. The current iSogCLR comparison combines this refactor with eta/beta changes. Large boundary occupancy is measured; the claim that it caused the AdamW retrieval reduction is a hypothesis. The remaining Adam failures in SogCLR/iSogCLR may involve excessive coupled regularization and collapsed trajectories, but no weight-decay control was run for those loss families. The present evidence does not exclude additional failure mechanisms.')
paragraph('<b>Statistical and selection limits.</b> Each setting has one training seed, so no training-seed variance, confidence interval, or significance test is available. C1 and C2 were selected using the same validation course score that is reported, after testing two settings for each optimizer. Their scores can therefore be optimistic as final generalization estimates; an independent held-out evaluation or nested selection protocol would be needed for an unbiased post-selection estimate. Comparing a selected control with an untuned default AdamW reference does not establish intrinsic optimizer superiority. The 0.2420-point gap between the two best corrected models is descriptive only.')
paragraph('<b>Protocol limits.</b> The ImageNet-supervised visual initializer limits comparison with strictly label-unseen zero-shot learning. The project’s COCO and ImageNet pipelines use different normalization constants, an inherited choice; an earlier balanced 5,000-image sensitivity probe changed the stronger models’ ImageNet Top-1 by at most approximately 0.1 percentage point when normalization was matched. A minor class-name typo was also retained for comparability. These details should be disclosed when comparing with external benchmarks. This appendix documents the active project paths and observed runs; it is not a proof that every inactive option or distributed code path is error-free.')
paragraph('The most informative next experiments would repeat selected configurations across seeds, lower weight decay for the failing SogCLR-family Adam runs, and separate iSogCLR’s normalization, temperature step size, and averaging coefficient through one-factor bridge runs or a factorial design. No such additional experiments are claimed here. The defensible conclusion is that implementation fidelity and optimizer-specific parameter choices both materially affect this study: numerical corrections improve several configurations, and the CLIP controls demonstrate that poor default settings can create misleading optimizer rankings.')
heading('A.7 Reproducibility and result provenance')
paragraph('Original results remain under runs/&lt;loss&gt;__&lt;optimizer&gt;/. The six corrected debug runs retain the __logv2 suffix. CLIP control folders instead include explicit learning_rate and weight_decay fields and have no v2 label. The companion CSV maps every appendix ID to its full relative run directory, actual hyperparameters, Slurm training/evaluation IDs, and final metric files. It also contains all nine original reference runs. Early control submissions canceled solely to correct their folder names are excluded from the result tables; the completed replacement jobs below supply the reported controls.')
prows=[]
for r in selected:
    prows.append([r['appendix_id'],'v2' if r['group']=='v2' else 'Control',str(r['training_job_id']),str(r['evaluation_job_id']),cfgnum(r['learning_rate']),cfgnum(r['weight_decay'])])
table('Table A8. Completed job provenance for every updated run. All training and evaluation jobs listed completed successfully.',
 ['ID','Group','Training job','Evaluation job','Learning rate','Weight decay'],prows,[.06,.12,.20,.20,.20,.22])
paragraph(f'The baseline source commit was e160adc. The corrected source archive SHA-256 begins {source["archive_sha256"][:20]}; the full hash and per-file checksums are supplied in provenance.json. Full original loss states are intentionally incompatible with the corrected log-space loss-state version 2, while original model-only checkpoints remain evaluable. The final validation job was 20844296; eleven CPU and eleven GPU regression tests passed, and both active global-contrastive losses completed real training/save/resume/rejection checks. Raw numerical tables, checkpoint diagnostics, source hashes, vector figures, editable document formats, and bibliography entries accompany this appendix.')
heading('References')
refs=[
 ('1','Radford, A., et al. (2021). Learning Transferable Visual Models From Natural Language Supervision. ICML, PMLR 139, 8748–8763.','https://proceedings.mlr.press/v139/radford21a.html'),
 ('2','Yuan, Z., Wu, Y., Qiu, Z.-H., Du, X., Zhang, L., Zhou, D., and Yang, T. (2022). Provable Stochastic Optimization for Global Contrastive Learning: Small Batch Does Not Harm Performance. ICML, PMLR 162, 25760–25782.','https://proceedings.mlr.press/v162/yuan22b.html'),
 ('3','Qiu, Z.-H., Hu, Q., Yuan, Z., Zhou, D., Zhang, L., and Yang, T. (2023). Not All Semantics are Created Equal: Contrastive Self-supervised Learning with Automatic Temperature Individualization. ICML, PMLR 202, 28389–28421.','https://proceedings.mlr.press/v202/qiu23a.html'),
 ('4','Loshchilov, I., and Hutter, F. (2019). Decoupled Weight Decay Regularization. ICLR. arXiv:1711.05101.','https://arxiv.org/abs/1711.05101'),
 ('5','PyTorch documentation. torch.logsumexp: numerically stabilized log of summed exponentials. The project used PyTorch 2.4.1+cu121.','https://docs.pytorch.org/docs/stable/generated/torch.logsumexp.html'),
 ('6','timm model card. resnet50.a1_in1k: ResNet-50 weights trained on ImageNet-1k. The project used timm 0.9.7.','https://huggingface.co/timm/resnet50.a1_in1k')]
for key,text,url in refs:paragraph(f'[{key}] {html.escape(text)} <a href="{url}">{url}</a>')

# Data exports use relative paths, suitable for sharing with a paper.
export=[]
for r in results:
    item=dict(r);item['run_directory']=str(Path(r['run_directory']).relative_to(ROOT))
    item['appendix_id']=next((v['appendix_id'] for v in selected if v['run_name']==r['run_name']),'')
    item['summary_file']=item['run_directory']+'/evaluation/evaluation_summary.json'
    export.append(item)
for name,values in [('all_19_runs.csv',export),('primary_8_updated_runs.csv',[r for r in export if r['appendix_id'] in ids[:8]]),
                    ('all_10_updated_runs.csv',[r for r in export if r['appendix_id']])]:
    with (DATA/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(export[0]));writer.writeheader();writer.writerows(values)
shutil.copy2(OUT/'checkpoint_diagnostics.json',DATA/'checkpoint_diagnostics.json')
provenance={'generated_utc':datetime.now(timezone.utc).isoformat(),'scope_primary_ids':ids[:8],'supporting_ids':ids[8:],
    'source_baseline_commit':'e160adc','corrected_source_archive_sha256':source['archive_sha256'],
    'corrected_source_file_sha256':source['files'],'validation_job':'20844296',
    'software':{'python':'3.11.5','torch':'2.4.1+cu121','torchvision':'0.19.1+cu121','timm':'0.9.7','transformers':'4.46.3','numpy_training':'1.26.4'},
    'hardware':'One NVIDIA A100 PCIe 40GB per training/evaluation job',
    'source_records':['validation/results_20261207/comparison_summary.json','validation/fix_validation_20261207/submissions.json',
                      'validation/clip_controls_20261207/submissions.json','validation/audit_20261207/audit_conclusion.json'],
    'raw_summary_sha256':{r['run_name']:hashlib.sha256((Path(r['run_directory'])/'evaluation/evaluation_summary.json').read_bytes()).hexdigest() for r in results},
    'interpretation':'Controlled CLIP comparisons are single-seed, one-factor interventions; iSogCLR v2 changes normalization and effective eta/beta simultaneously.'}
(OUT/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
(OUT/'appendix_content.json').write_text(json.dumps({'title':'Appendix A. Implementation corrections and controlled optimizer experiments','blocks':blocks},indent=2,ensure_ascii=False)+'\n')

# ReportLab PDF.
fontdir=Path(matplotlib.get_data_path())/'fonts/ttf'
for name,file in [('Body','DejaVuSerif.ttf'),('Body-Bold','DejaVuSerif-Bold.ttf'),('Body-Italic','DejaVuSerif-Italic.ttf'),('Body-BoldItalic','DejaVuSerif-BoldItalic.ttf')]:
    pdfmetrics.registerFont(TTFont(name,str(fontdir/file)))
pdfmetrics.registerFontFamily('Body',normal='Body',bold='Body-Bold',italic='Body-Italic',boldItalic='Body-BoldItalic')
pdfmetrics.registerFont(TTFont('BodySymbols',str(fontdir/'DejaVuSans.ttf')))
def pdf_body(text):
    return text.replace('ℓ','<font name="BodySymbols">ℓ</font>')
styles={'body':ParagraphStyle('body',fontName='Body',fontSize=9.7,leading=13.2,spaceAfter=7,splitLongWords=True),
 'heading':ParagraphStyle('heading',fontName='Body-Bold',fontSize=12,leading=15,spaceBefore=12,spaceAfter=7,keepWithNext=True),
 'title':ParagraphStyle('title',fontName='Body-Bold',fontSize=17,leading=22,spaceAfter=10),
 'caption':ParagraphStyle('caption',fontName='Body-Italic',fontSize=8.1,leading=11,spaceAfter=8),
 'cell':ParagraphStyle('cell',fontName='Body',fontSize=7.5,leading=9.8),
 'headcell':ParagraphStyle('headcell',fontName='Body-Bold',fontSize=7.3,leading=9.5)}
page_width,page_height=letter
margin=49;content_width=page_width-2*margin
pdf_path=OUT/'appendix_results_and_analysis.pdf'
doc=SimpleDocTemplate(str(pdf_path),pagesize=letter,rightMargin=margin,leftMargin=margin,topMargin=49,bottomMargin=44,
 title='Appendix: Implementation corrections and controlled optimizer experiments',author='Project experiment record')
story=[Paragraph('Appendix A. Implementation corrections and controlled optimizer experiments',styles['title']),
       Paragraph('CC3M training · MS-COCO retrieval · ImageNet text-classifier evaluation<br/>Experiment record: 6–7 December 2026',styles['caption'])]
for b in blocks:
    if b['type']=='heading':story.append(Paragraph(b['text'],styles['heading']))
    elif b['type']=='paragraph':story.append(Paragraph(pdf_body(b['text']),styles['body']))
    elif b['type']=='table':
        data=[[Paragraph(html.escape(str(x)),styles['headcell']) for x in b['headers']]]
        data += [[Paragraph(html.escape(str(x)),styles['cell']) for x in row] for row in b['rows']]
        ratios=b['widths'] or [1/len(b['headers'])]*len(b['headers']);total=sum(ratios)
        t=Table(data,colWidths=[content_width*w/total for w in ratios],repeatRows=1,hAlign='LEFT')
        t.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'TOP'),('BACKGROUND',(0,0),(-1,0),colors.HexColor('#E9EDF0')),
            ('LINEABOVE',(0,0),(-1,0),.7,colors.black),('LINEBELOW',(0,0),(-1,0),.5,colors.black),
            ('LINEBELOW',(0,-1),(-1,-1),.7,colors.black),('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4),
            ('LEFTPADDING',(0,0),(-1,-1),4),('RIGHTPADDING',(0,0),(-1,-1),4)]))
        story.append(KeepTogether([Paragraph(b['caption'],styles['caption']),t,Spacer(1,9)]))
    elif b['type'] in ['figure','equation']:
        from PIL import Image as PILImage
        image=PILImage.open(FIG/(b['name']+'.png'));w,h=image.size
        width=min(content_width,w*72/300) if b['type']=='equation' else content_width
        height=width*h/w
        if b['type']=='figure' and height>240:
            width*=240/height;height=240
        elements=[Image(str(FIG/(b['name']+'.png')),width=width,height=height)]
        if b.get('caption'):elements.append(Paragraph(b['caption'],styles['caption']))
        elements.append(Spacer(1,7));story.append(KeepTogether(elements))
def footer(canvas,document):
    canvas.saveState();canvas.setFont('Body',7)
    canvas.setFillColor(colors.HexColor('#555555'))
    canvas.drawString(margin,page_height-27,'APPENDIX A  |  NUMERICAL DEBUGGING AND CONTROLLED EXPERIMENTS')
    canvas.drawRightString(page_width-margin,25,str(document.page));canvas.restoreState()
doc.build(story,onFirstPage=footer,onLaterPages=footer)

# Editable Word document.
word=Document();section=word.sections[0]
section.top_margin=Inches(.7);section.bottom_margin=Inches(.65);section.left_margin=Inches(.68);section.right_margin=Inches(.68)
section.page_width=Inches(8.5);section.page_height=Inches(11)
normal=word.styles['Normal'];normal.font.name='Times New Roman';normal.font.size=Pt(10.5)
normal.paragraph_format.space_after=Pt(6);normal.paragraph_format.line_spacing=1.12
for style in ['Heading 1','Heading 2']:
    word.styles[style].font.name='Times New Roman';word.styles[style].font.color.rgb=RGBColor(0,0,0)
    word.styles[style].font.size=Pt(12);word.styles[style].font.bold=True
word.add_heading('Appendix A. Implementation corrections and controlled optimizer experiments',0)
word.add_paragraph('CC3M training · MS-COCO retrieval · ImageNet text-classifier evaluation\nExperiment record: 6–7 December 2026')
def plain(text):return html.unescape(re.sub('<[^>]+>','',text))
for b in blocks:
    if b['type']=='heading':word.add_heading(b['text'],level=1)
    elif b['type']=='paragraph':word.add_paragraph(plain(b['text']))
    elif b['type']=='table':
        cp=word.add_paragraph(b['caption']);cp.paragraph_format.keep_with_next=True
        for run in cp.runs:run.italic=True;run.font.size=Pt(9)
        t=word.add_table(rows=1, cols=len(b['headers']));t.style='Light Shading Accent 1'
        for cell,text in zip(t.rows[0].cells,b['headers']):cell.text=str(text)
        header=OxmlElement('w:tblHeader');header.set(qn('w:val'),'true');t.rows[0]._tr.get_or_add_trPr().append(header)
        for row in b['rows']:
            cells=t.add_row().cells
            for cell,text in zip(cells,row):cell.text=str(text)
        for row in t.rows:
            cant=OxmlElement('w:cantSplit');row._tr.get_or_add_trPr().append(cant)
            for cell in row.cells:
                for paragraph_ in cell.paragraphs:
                    paragraph_.paragraph_format.space_after=Pt(3)
                    for run in paragraph_.runs:run.font.size=Pt(8)
        word.add_paragraph()
    elif b['type'] in ['figure','equation']:
        image=PILImage.open(FIG/(b['name']+'.png'))
        picture_width=min(6.9,image.size[0]/300) if b['type']=='equation' else 6.9
        word.add_picture(str(FIG/(b['name']+'.png')),width=Inches(picture_width))
        if b.get('caption'):
            cp=word.add_paragraph(b['caption'])
            for run in cp.runs:run.italic=True;run.font.size=Pt(9)
footer_p=section.footer.paragraphs[0];footer_p.alignment=2
run=footer_p.add_run('Appendix A · ')
fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');footer_p._p.append(fld)
word.save(OUT/'appendix_results_and_analysis.docx')

# LaTeX fragment for direct integration into an academic paper.
def tex_escape(text):
    text=plain(text)
    mapping={'\\':r'\textbackslash{}','&':r'\&','%':r'\%','$':r'\$','#':r'\#','_':r'\_','{':r'\{','}':r'\}','~':r'\textasciitilde{}','^':r'\textasciicircum{}'}
    text=''.join(mapping.get(c,c) for c in text)
    for a,z in {'τ':r'\ensuremath{\tau}','γ':r'\ensuremath{\gamma}','β':r'\ensuremath{\beta}','η':r'\ensuremath{\eta}',
                'ρ':r'\ensuremath{\rho}','ε':r'\ensuremath{\epsilon}','ℓ':r'\ensuremath{\ell}','Δ':r'\ensuremath{\Delta}',
                '→':r'\ensuremath{\to}','≤':r'\ensuremath{\leq}','≥':r'\ensuremath{\geq}','≈':r'\ensuremath{\approx}',
                '×':r'\ensuremath{\times}','−':'-','–':'--','—':'---','⁻⁸':r'\ensuremath{^{-8}}','⁻⁵':r'\ensuremath{^{-5}}','⁻¹⁶':r'\ensuremath{^{-16}}',
                '“':'``','”':"''",'’':"'",'·':r'\ensuremath{\cdot}'}.items():text=text.replace(a,z)
    return text
tex=[r'% Requires booktabs, graphicx, amsmath, amssymb, hyperref, float.',r'\section{Implementation corrections and controlled optimizer experiments}',r'\label{app:debugging-controls}']
for b in blocks:
    if b['type']=='heading':tex.append(r'\subsection{'+tex_escape(re.sub(r'^A\.\d+\s*','',b['text']))+'}')
    elif b['type']=='paragraph':tex.extend([tex_escape(b['text']),''])
    elif b['type']=='equation':tex.extend([r'\begin{align*}',r' \\ '.join(b['tex']),r'\end{align*}'])
    elif b['type']=='figure':tex.extend([r'\begin{figure}[htbp]',r'\centering',r'\includegraphics[width=\linewidth]{figures/'+b['name']+'.pdf}',r'\caption{'+tex_escape(re.sub(r'^(?:Table|Figure) A\d+\.\s*','',b['caption']))+'}',r'\end{figure}'])
    elif b['type']=='table':
        cols='l'+'r'*(len(b['headers'])-1)
        tex.extend([r'\begin{table}[htbp]',r'\centering\small',r'\caption{'+tex_escape(re.sub(r'^(?:Table|Figure) A\d+\.\s*','',b['caption']))+'}',r'\resizebox{\linewidth}{!}{%',r'\begin{tabular}{'+cols+'}',r'\toprule',
                    ' & '.join(tex_escape(s) for s in b['headers'])+r' \\',r'\midrule'])
        tex.extend(' & '.join(tex_escape(str(s)) for s in row)+r' \\' for row in b['rows'])
        tex.extend([r'\bottomrule',r'\end{tabular}}',r'\end{table}'])
(OUT/'appendix_fragment.tex').write_text('\n'.join(tex)+'\n')
(OUT/'appendix_standalone.tex').write_text(r'''\documentclass[10pt]{article}
\usepackage[margin=0.75in]{geometry}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{booktabs,graphicx,amsmath,amssymb,hyperref,float}
\begin{document}
\renewcommand{\thetable}{A\arabic{table}}
\renewcommand{\thefigure}{A\arabic{figure}}
\appendix
\input{appendix_fragment.tex}
\end{document}
''')
(OUT/'references.bib').write_text('''@inproceedings{radford2021clip,
 title={Learning Transferable Visual Models From Natural Language Supervision},
 author={Radford, Alec and others}, booktitle={ICML}, volume={139}, pages={8748--8763}, year={2021},
 url={https://proceedings.mlr.press/v139/radford21a.html}}
@inproceedings{yuan2022sogclr,
 title={Provable Stochastic Optimization for Global Contrastive Learning: Small Batch Does Not Harm Performance},
 author={Yuan, Zhuoning and Wu, Yuexin and Qiu, Zi-Hao and Du, Xianzhi and Zhang, Lijun and Zhou, Denny and Yang, Tianbao},
 booktitle={ICML}, volume={162}, pages={25760--25782}, year={2022}, url={https://proceedings.mlr.press/v162/yuan22b.html}}
@inproceedings{qiu2023isogclr,
 title={Not All Semantics are Created Equal: Contrastive Self-supervised Learning with Automatic Temperature Individualization},
 author={Qiu, Zi-Hao and Hu, Quanqi and Yuan, Zhuoning and Zhou, Denny and Zhang, Lijun and Yang, Tianbao},
 booktitle={ICML}, volume={202}, pages={28389--28421}, year={2023}, url={https://proceedings.mlr.press/v202/qiu23a.html}}
@inproceedings{loshchilov2019adamw,
 title={Decoupled Weight Decay Regularization}, author={Loshchilov, Ilya and Hutter, Frank},
 booktitle={ICLR}, year={2019}, url={https://arxiv.org/abs/1711.05101}}
''')

reader=PdfReader(str(pdf_path))
full_text='\n'.join(page.extract_text() or '' for page in reader.pages)
assert len(reader.pages)>=6
assert '17.8315' in full_text and '14.4769' in full_text and '13.0489' in full_text
assert len(Document(OUT/'appendix_results_and_analysis.docx').tables)==8
assert all(r['appendix_id'] in full_text for r in selected)
(OUT/'pdf_extracted_text.txt').write_text(full_text)
checks={'pdf_pages':len(reader.pages),'pdf_text_characters':len(full_text),'word_tables':len(Document(OUT/'appendix_results_and_analysis.docx').tables),
 'main_updated_models':8,'additional_controls':2,'full_data_records':len(results),'metric_formulas_checked':True,
 'latex_compilation_checked':False,'generated_files':['appendix_results_and_analysis.pdf','appendix_results_and_analysis.docx','appendix_fragment.tex','appendix_standalone.tex']}
(OUT/'document_checks.json').write_text(json.dumps(checks,indent=2)+'\n')
print(json.dumps(checks,indent=2),flush=True)
print('DOCUMENTS GENERATED',flush=True)
