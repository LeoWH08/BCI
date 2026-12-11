"""Editable 10-minute deck: problem → algorithms → failures → controlled result."""
from pathlib import Path
import json
import math
import re
from pptx import Presentation
from pptx.util import Inches,Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE as Shape
from pptx.enum.text import PP_ALIGN,MSO_ANCHOR
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE,XL_LABEL_POSITION,XL_LEGEND_POSITION

ROOT=Path(__file__).resolve().parents[1];HERE=ROOT/'presentation'
DATA=json.loads((ROOT/'outputs/openbmi_full/confirmation_summary.json').read_text())
P=Presentation();P.slide_width=Inches(13.333);P.slide_height=Inches(7.5)
BG='F8F9FB';WHITE='FFFFFF';INK='17212D';MUTED='5E6979';BLUE='3036C9';PALE='ECEEFE';LINE='DDE2EA';GREEN='18846A';RED='B84747'
FONT='Liberation Sans'
TIMES=[20,45,45,55,55,65,75,65,50,60,45]
SPEAKERS=[1,1,1,1,2,2,3,3,4,4,4]
SPEECH=[
"""Our project uses motor-imagery EEG to select a target for a robotic arm. The robot can perform the grasp, but only if we decode the right intention. We investigate how to improve that decision when the same user returns on another day.""",
"""This is the complete engineering pathway. Recorded EEG is replayed, a classifier predicts an intention, and a decision policy either issues a target command or waits. The robot locates the selected cube using RGB and depth, then grasps, transfers, and releases it.

The distinction at the bottom is essential. A successful grasp does not prove successful brain control: the arm can move the wrong object perfectly. Our earlier physical experiments showed that execution was reliable in these simple scenes, while target selection was much weaker. That made intent decoding the main problem to study.""",
"""Three established ideas guided us. First, spatial-feature methods such as CSP emphasize EEG patterns whose variance differs between imagined movements. Our later decoder represents how EEG channels vary together using covariance features.

Second, temperature scaling adjusts the confidence of a trained classifier. Temperature alone cannot change which class ranks first. A class-specific bias can change that ranking.

Third, BCI adaptation updates the classifier using a user's newer signals. This is different from correcting its output scores. Prior research motivates all three approaches; our contribution is comparing them within a working EEG-to-robot system under controlled data budgets.""",
"""Here is the actual decoder, rather than just its name. We first retain the sensorimotor frequency band and extract four overlapping two-second windows. These observations all belong to one trial.

For each window, a covariance matrix describes channel variation and co-variation. We regularize that estimate, normalize it, and take a matrix logarithm to obtain numerical features. Logistic regression then maps those features to class scores. The four window predictions are averaged at four seconds.

In an early matched four-user PhysioNet experiment, this representation achieved thirty-seven point five percent, compared with twenty-five percent for CSP. That preliminary result motivated using the covariance decoder in later comparisons. It is four-class evidence, not directly comparable with the final binary scores.""",
"""Once the pipeline worked, we tried to avoid wrong commands by waiting for more consistent evidence. The hypothesis was that an uncertain intention might become clearer over time.

On a new four-user cohort, however, the fixed confidence gate produced twenty-eight correct and forty-nine wrong decisions. Temporal accumulation produced twenty-nine correct and fifty-five wrong. It decided earlier, but did not improve reliability.

The diagnostic on the right explains why. Sixty-six trials predicted the same class across all four windows, yet forty-four were wrong. The model was stable, but stably wrong. So adding more confirmation rules was not enough. We needed to correct user-specific score bias or change the underlying decoder.""",
"""That failure leads to the distinction illustrated here. Output calibration leaves the trained decoder fixed. It transforms the scores using a temperature and optional class bias. Temperature can soften overconfidence; bias can change the relative preference for left versus right.

Retraining takes a different route. It uses the newly labeled EEG to refit the feature standardization and classifier weights, changing the mapping from EEG features to intention.

Our question is therefore how to allocate the same one hundred new labels. We can use all one hundred for calibration, split them fifty-fifty between model updating and calibration, or use all one hundred for retraining. In every case, the original two hundred training trials remain available. This separates three uses of the same labeling effort, rather than rewarding one method simply for receiving more target-day labels.""",
"""We tested this on the complete fifty-four-person OpenBMI cohort, recorded on two days. There are two separate levels of data splitting.

At the user level, thirty-six participants are used to select settings, and eighteen are held out for final confirmation. At the sample level, every participant, including those eighteen, has their own training data. We use all two hundred Day One trials for the initial model, one hundred Day Two trials for adaptation, and a separate one hundred Day Two trials for testing.

No target test trial is used for fitting or threshold selection. Overlapping windows stay with their parent trial. Calibration uses trial-level cross-fitting, and its personal threshold uses calibration labels only.

The confirmation result is therefore eighteen hundred test trials from eighteen people. It is user-specific cross-day decoding, not zero-shot decoding of an untrained person. All adaptation arms have three hundred non-test labels in total.""",
"""For this result, every model answers every trial. The score is ordinary left-versus-right classification accuracy; no method can improve its score by rejecting difficult examples.

The Day One model reaches sixty-three point five percent. Personal output calibration reaches sixty-five point nine four. Updating plus calibration reaches sixty-eight point three nine. Full retraining reaches seventy point three nine percent.

The gain over the Day One model is six point eight nine percentage points. The equal-budget comparison is between the last three bars: full retraining is about four point four points above calibration alone.

This supports updating the decoder as the strongest tested use of the new labels. It does not prove that calibration is useless, or that seventy percent is sufficient for dependable robotic use. It tells us which strategy worked best under this protocol.""",
"""We also checked individuals rather than reporting only the average. Each dot is one person's accuracy change after full retraining. Fourteen improved, two tied, and two declined.

The largest gains were twenty-nine percentage points. One declining participant moved from sixty-one to fifty-six percent. Those outcomes are retained in the analysis.

Paired participant bootstrap intervals put the average retraining gain at roughly three to eleven percentage points. Calibration alone has an interval that includes zero, so its smaller gain is less clear.

There is also an unresolved mechanism: retraining adds more data and more recent data simultaneously. A fixed-count comparison is needed before attributing the benefit entirely to adapting across days.""",
"""For a robot interface, we must also ask whether to execute uncertain predictions. The first row uses full retraining and always answers. It makes twelve hundred sixty-seven correct and five hundred thirty-three wrong decisions.

The second row combines updating, calibration, and a gate. It makes one thousand eighty correct decisions, four hundred forty-nine wrong decisions, and skips two hundred seventy-one trials.

That is eighty-four fewer wrong commands, but also one hundred eighty-seven fewer correct commands. These are two complete policies with different models and thresholds, not a clean gate-only ablation.

If an incorrect movement is costly and the user can retry, that tradeoff may be worthwhile. If skipped trials prevent task completion, it may not. We therefore keep correct, wrong, and abstained decisions visible together. These large-cohort counts measure EEG decisions; they are not eighteen hundred physical robot trials.""",
"""We built an EEG-to-robot pathway and identified intention decoding as its bottleneck. Temporal consistency did not repair stable errors. Personal calibration had limited gains, while full retraining gave the strongest accuracy at the same target-day label budget.

Gating reduced wrong commands but also lost correct commands. A useful next experiment would hold training count fixed and vary data recency, followed by closed-loop manipulation with retries. Our practical takeaway is to update the intention decoder with current-day user data before adding motion-control complexity. Thank you."""
]


def rgb(c):return RGBColor.from_string(c)
def rect(s,x,y,w,h,fill=WHITE,line=None,radius=False):
    sh=s.shapes.add_shape(Shape.ROUNDED_RECTANGLE if radius else Shape.RECTANGLE,Inches(x),Inches(y),Inches(w),Inches(h))
    sh.fill.solid();sh.fill.fore_color.rgb=rgb(fill)
    if line:sh.line.color.rgb=rgb(line)
    else:sh.line.fill.background()
    if radius:
        try:sh.adjustments[0]=.12
        except Exception:pass
    return sh
def text(s,t,x,y,w,h,size=20,color=INK,bold=False,align=PP_ALIGN.LEFT):
    sh=s.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h));tf=sh.text_frame;tf.word_wrap=True
    tf.margin_left=tf.margin_right=Inches(.02);tf.margin_top=tf.margin_bottom=0
    for i,line in enumerate(t.split('\n')):
        p=tf.paragraphs[0] if i==0 else tf.add_paragraph();p.text=line;p.alignment=align
        p.font.name=FONT;p.font.size=Pt(size);p.font.bold=bold;p.font.color.rgb=rgb(color)
        p.space_after=Pt(3 if size<=18 else 7)
    return sh
def arrow(s,x,y,w=.5):text(s,'→',x,y,w,.5,28,BLUE,True,PP_ALIGN.CENTER)
def box(s,title,detail,x,y,w,h=1.45):
    rect(s,x,y,w,h,PALE,radius=True);text(s,title,x+.18,y+.15,w-.36,.45,20 if w<3 else 22,BLUE,True)
    text(s,detail,x+.18,y+.67,w-.36,h-.75,15.5 if h<1.6 else 17,MUTED)
def footer(s,source,number):
    rect(s,.55,7.05,12.2,.012,LINE)
    text(s,source,.6,7.12,11.65,.25,9,MUTED)
    text(s,str(number),12.3,7.1,.4,.28,10,MUTED,align=PP_ALIGN.RIGHT)
def slide(kicker,title,subtitle='',source='Project report and checked-in experimental records',backup=False):
    s=P.slides.add_slide(P.slide_layouts[6]);s.background.fill.solid();s.background.fill.fore_color.rgb=rgb(BG)
    text(s,kicker.upper(),.6,.36,12,.28,11,BLUE,True)
    text(s,title,.6,.86,12.1,.72,30,INK,True)
    if subtitle:text(s,subtitle,.62,1.65,12,.5,16,MUTED)
    footer(s,source,len(P.slides));return s
def tag(s,t,x=.65,y=6.32,w=12.0,color=BLUE):
    rect(s,x,y,w,.48,color,radius=True);text(s,t,x+.14,y+.09,w-.28,.34,16,WHITE,True)
def table(s,headers,rows,x,y,widths,row_h=.60):
    for i,row in enumerate([headers]+rows):
        xx=x
        for j,(cell,w) in enumerate(zip(row,widths)):
            rect(s,xx,y+i*row_h,w,row_h,BLUE if i==0 else (WHITE if i%2 else 'EFF1F7'),LINE)
            text(s,str(cell),xx+.13,y+i*row_h+.13,w-.22,row_h-.12,16,WHITE if i==0 else INK,i==0 or j==0)
            xx+=w
def picture(s,p,x,y,w):s.shapes.add_picture(str(ROOT/p),Inches(x),Inches(y),width=Inches(w))
def notes(s,t):s.notes_slide.notes_text_frame.text=t

# 1: application + central question.
s=slide('BCI semester project','EEG-guided robotic manipulation',source='Wenhan Liu · Bingshuo Qian · Yixiang Shen · Jay Wang')
text(s,'Decode the right goal.\nThen let the robot execute it.',.7,2.35,7.7,1.5,34,BLUE,True)
text(s,'How should we use a returning user’s\n100 new labeled EEG trials?',.73,4.45,7.1,1.1,24)
picture(s,Path('outputs/research/demo/camera_detection.png'),9.0,2.25,3.55)

# 2: implemented embodiment, not just a classifier benchmark.
s=slide('System and motivation','The arm can grasp correctly—and still act on the wrong goal',source='PhysioNet RGB-D implementation; report §§1, 3.3, 7.4')
for x,title,detail in [( .7,'EEG replay','Recorded motor imagery'),(3.75,'Intent decoder','Predict the intended class'),(6.8,'Decision policy','Execute or abstain'),(9.85,'Robot controller','Locate → grasp → place')]:
    box(s,title,detail,x,2.25,2.7,1.3)
    if x<9.8:arrow(s,x+2.73,2.64,.3)
picture(s,Path('outputs/research/demo/first_accepted_pick.png'),.8,3.95,4.4)
text(s,'Two different outcomes',6.45,4.0,5.7,.5,24,BLUE,True)
text(s,'Physical success: the cube reaches the destination.\nIntent success: it is the cube the user meant.',6.45,4.75,5.7,1.35,22)
tag(s,'Main bottleneck in our scenes: target selection, not the motion routine.')

# 3: actual related algorithms, their scope and limits.
s=slide('What has already been done?','Three established ideas motivated our choices',source='Vidaurre et al., 2011; Guo et al., 2017; Suurmeijer et al., 2025; report §2')
for x,title,detail in [(.7,'EEG features','CSP: emphasize spatial patterns whose variance differs by class.\nCovariance: summarize how channels vary together.'),
 (4.95,'Output calibration','Temperature rescales confidence.\nClass bias can alter the preferred label.\nThe decoder is kept fixed.'),
 (9.2,'Decoder adaptation','Use new user data to refit the classifier.\nThe EEG-to-intent mapping changes.')]:
    box(s,title,detail,x,2.35,3.43,3.15)
tag(s,'Our question: compare these uses of user data inside the same control pipeline.')

# 4: feature → classifier, clearly schematic.
s=slide('Our decoding algorithm','From EEG windows to an intention score',source='Implementation: decoders.py / eeg.py; early result: S002–S005, four classes, 120 trials')
box(s,'1  Filter + window','8–30 Hz band\nFour overlapping 2 s windows',.7,2.25,3.5,1.5)
arrow(s,4.28,2.7,.45)
box(s,'2  Log-covariance','Regularize channel covariance\nNormalize → matrix log → features',4.8,2.25,3.5,1.5)
arrow(s,8.38,2.7,.45)
box(s,'3  Classifier','Logistic regression\nAverage scores at 4 seconds',8.9,2.25,3.55,1.5)
text(s,'2-channel schematic',.8,4.07,2.5,.4,14,MUTED)
for r in range(2):
    for c in range(2):
        rect(s,.9+c*.65,4.6+r*.55,.65,.55,BLUE if r==c else 'B5B8ED',WHITE)
        text(s,'0.5' if r==c else '0.3',.98+c*.65,4.7+r*.55,.5,.4,17,WHITE if r==c else INK,True,PP_ALIGN.CENTER)
text(s,'Diagonal: channel variance\nOff-diagonal: co-variation\nThen: matrix log → classifier',2.65,4.49,5.15,1.5,19)
text(s,'Early matched comparison',8.35,4.26,4.0,.4,17,BLUE,True)
text(s,'25.0% → 37.5%',8.35,4.96,4.0,.7,29,BLUE,True)
text(s,'CSP + LDA → LogCov + logistic',8.35,5.75,4.0,.5,14,MUTED)
text(s,'Early result: four classes, four users; not comparable to the final binary benchmark.',.75,6.45,11.9,.4,14,MUTED)

# 5: failed hypothesis: useful diagnostic, not a polished-only success story.
s=slide('Problem → hypothesis → evidence','Waiting for consistent predictions did not fix stable errors',source='Frozen temporal confirmation: S006–S009; outputs/temporal/diagnostics.json')
text(s,'Hypothesis: more consistent evidence → a more reliable command',.75,2.15,11.9,.5,22,BLUE,True)
table(s,['Policy / 120 trials','Correct','Wrong','Abstain'],[['Fixed confidence gate',28,49,43],['Temporal accumulation',29,55,36]],.75,3.0,[5.3,2.0,2.0,2.0])
rect(s,.75,5.12,3.0,.88,PALE,radius=True);text(s,'44 of 66',.92,5.22,2.65,.6,30,RED,True)
text(s,'temporally stable trials were still wrong.\nConsistency was not evidence of correctness.',4.0,5.12,8.0,1.05,22)
tag(s,'Next hypothesis: correct user-specific score bias—or update the decoder itself.')

# 6: compare what each algorithm actually changes.
s=slide('Targeted solution','Calibrate the scores, or relearn the EEG-to-intent mapping?',source='Calibration: q = softmax(log(p)/T + b); report §§4.2, 5.2')
box(s,'Output calibration','EEG → fixed decoder θ → scores p → corrected scores q',.7,2.22,11.9,1.28)
text(s,'T: confidence scale    b: class preference',.92,3.63,7.25,.48,19,MUTED)
text(s,'q = softmax[log(p)/T + b]',8.3,3.63,4.15,.48,17,BLUE,True)
box(s,'Retraining','Old + new labeled EEG → refit scaler and classifier → new decoder θ′',.7,4.22,11.9,1.3)
text(s,'Same 100 new labels:',.86,5.77,3.0,.42,19,BLUE,True)
text(s,'0 / 100   calibrate      50 / 50   combine      100 / 0   retrain',3.8,5.77,8.55,.7,19)
tag(s,'The comparison is how to allocate labels—not which method gets more labels.')

# 7: full cohort + strict within-user splits.
s=slide('Fair experiment and leakage prevention','54 participants, with two levels of separation',
    subtitle='Small-cohort calibration gains were inconsistent; final comparisons use all 54 users.',
    source='OpenBMI (Lee et al., 2019); frozen full-data protocol; 108 verified caches')
box(s,'36 development users','Choose global settings and regularization.',.75,2.17,5.65,1.2)
box(s,'18 confirmation users','Final evaluation; no test-based tuning.',6.8,2.17,5.65,1.2)
table(s,['Each user’s records','Count','Role'],[['Day 1: both recording blocks',200,'Initial model training'],['Day 2: adaptation block',100,'Retraining and/or calibration'],['Day 2: separate test block',100,'Held out for scoring only']],.75,3.75,[6.0,1.5,4.2],.58)
text(s,'18 × 100 = 1,800 final test trials',.85,6.3,7.1,.55,23,BLUE,True)
text(s,'Windows stay in their trial.\nEach user gets their own model.',8.05,6.2,4.2,.75,16,MUTED)

# 8: editable chart built from actual saved aggregate metrics.
s=slide('Main result','Full retraining gave the highest unconditional accuracy',source='Same 18 users / 1,800 target-day trials; outputs/openbmi_full/confirmation_summary.json')
chart_data=CategoryChartData();chart_data.categories=['Day 1 baseline','Output calibration','Update + calibrate','Full retraining']
vals=[100*DATA['overall'][k]['correct_rate'] for k in ['raw_argmax','bias_argmax','joint_argmax','full_argmax']]
chart_data.add_series('Accuracy',vals)
chart=s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED,Inches(.75),Inches(2.3),Inches(8.6),Inches(3.8),chart_data).chart
chart.has_legend=False;chart.has_title=False;chart.value_axis.minimum_scale=0;chart.value_axis.maximum_scale=80;chart.value_axis.major_unit=20
chart.value_axis.tick_labels.font.size=Pt(12);chart.category_axis.tick_labels.font.size=Pt(12)
chart.chart_style=10
plot=chart.plots[0];plot.has_data_labels=True;plot.data_labels.position=XL_LABEL_POSITION.OUTSIDE_END
plot.data_labels.number_format='0.00"%"';plot.data_labels.font.size=Pt(15)
for i,point in enumerate(chart.series[0].points):
    point.format.fill.solid();point.format.fill.fore_color.rgb=rgb(['B7B9E8','999DE0','777BD7',BLUE][i]);point.format.line.fill.background()
rect(s,9.7,2.45,2.7,2.95,BLUE,radius=True)
text(s,'+6.89 pp',9.88,2.85,2.35,.7,31,WHITE,True)
text(s,'vs. Day 1 model',9.89,3.62,2.25,.6,17,WHITE)
text(s,'+4.39 pp\nvs. calibration alone',9.89,4.36,2.25,.8,18,WHITE,True)
tag(s,'No rejected trials in this figure: improvement is not obtained by skipping cases.')

# 9: individual effect and interpretation, native editable dots.
s=slide('Result analysis','Most users improved, but the gain was not universal',source='All confirmation users; paired-user bootstrap; report §7.2 / per-user appendix')
x0=1.4;span=7.1;y0=3.8
rect(s,x0,y0,span,.018,LINE)
for v in [-10,0,10,20,30]:
    xx=x0+(v+10)/40*span;rect(s,xx,y0-.08,.015,.16,MUTED);text(s,f'{v:+d}' if v else '0',xx-.3,y0+.2,.6,.4,15,MUTED,align=PP_ALIGN.CENTER)
occupancy={}
for user,m in DATA['per_subject'].items():
    gain=round(100*(m['full_argmax']['correct_rate']-m['raw_argmax']['correct_rate']))
    n=occupancy.get(gain,0);occupancy[gain]=n+1;xx=x0+(gain+10)/40*span
    sh=rect(s,xx-.055,y0-.23-.23*n,.11,.11,RED if gain<0 else (MUTED if gain==0 else BLUE),radius=True)
text(s,'Accuracy change from Day 1 model (percentage points)',1.2,4.65,7.5,.65,17,MUTED)
for yy,n,label,c in [(2.4,14,'improved',BLUE),(3.3,2,'unchanged',MUTED),(4.2,2,'declined',RED)]:
    text(s,str(n),9.3,yy,.85,.7,36,c,True);text(s,label,10.25,yy+.17,2.05,.5,20)
text(s,'Descriptive retraining-gain interval: +3.00 to +11.33 pp',.82,5.67,11.8,.45,20,BLUE,True)
tag(s,'More data and newer data change together—their separate effects remain unresolved.')

# 10: decision cost, not a misleading ablation claim.
s=slide('Decision policy and task consequences','Fewer erroneous commands can also mean fewer completed tasks',source='Frozen policies on 1,800 EEG trials; different models AND thresholds; not a gate-only ablation')
table(s,['Complete policy','Correct','Wrong','Abstain'],[['Retrain all, always answer',1267,533,0],['Update + calibrate, gated',1080,449,271]],.75,2.45,[6.2,1.8,1.8,1.5],.72)
for x,n,t,c in [(.85,'84 fewer','wrong commands',GREEN),(5.0,'187 fewer','correct commands',RED),(9.12,'271','abstentions',BLUE)]:
    text(s,n,x,5.0,3.55,.65,30,c,True);text(s,t,x,5.72,3.55,.5,19,MUTED)
tag(s,'Choose the operating point from application costs—not accepted accuracy alone.')

# 11: answers rather than a generic summary.
s=slide('Takeaways','Improve the intention decoder before adding control complexity',source='Scope: recorded, cued EEG; physical simulation demonstrated separately')
for yy,n,title,body in [(2.15,'1','The full pathway works','EEG selects a target; the autonomous arm handles execution.'),
 (3.45,'2','Stable confidence is not enough','Temporal consistency did not repair stable classification errors.'),
 (4.75,'3','Retraining was the strongest tested option','70.39% vs. 63.50%; calibration alone had a smaller, less clear gain.')]:
    rect(s,.8,yy,.55,.55,BLUE,radius=True);text(s,n,.95,yy+.05,.28,.4,22,WHITE,True)
    text(s,title,1.62,yy,10.6,.45,23,BLUE,True);text(s,body,1.64,yy+.56,10.6,.65,19)
tag(s,'Next: fix the trial count, vary data recency, then test closed-loop retry policies.')

# 12–14: backup material only.
s=slide('Backup: validation','What prevents information leakage?',source='Report §6; tests and frozen-code audits; not included in the 10-minute delivery')
for yy,t in [(2.25,'Training, adaptation, and target-test recordings have explicit roles.'),(3.02,'All overlapping windows remain within their parent trial.'),(3.79,'Scalers and classifier weights fit training trials only.'),(4.56,'Personal thresholds use cross-fitted calibration scores; global settings use development users.'),(5.33,'Confirmation labels score results only; no test-driven user selection.')]:
    text(s,'•  '+t,.85,yy,11.6,.68,22)

s=slide('Backup: all confirmation users','Individual scores are retained, including declines',source='Unconditional accuracy, each user has 100 held-out trials; not included in the timed talk')
users=list(DATA['per_subject'].items())
for start,x in [(0,.75),(9,6.95)]:
    rows=[]
    for user,m in users[start:start+9]:rows.append(['S'+user,f"{m['raw_argmax']['correct']}",f"{m['bias_argmax']['correct']}",f"{m['full_argmax']['correct']}"])
    table(s,['User','Day 1','Calibrate','Retrain'],rows,x,2.25,[1.2,1.2,1.5,1.4],.42)

s=slide('Backup: references','Prior algorithms and dataset sources',source='Full references and protocols are in the report and repository')
refs=[
 'Vidaurre et al. (2011). Machine-learning-based coadaptive calibration.\nNeural Computation. doi:10.1162/NECO_a_00089',
 'Guo et al. (2017). On Calibration of Modern Neural Networks. ICML.\nproceedings.mlr.press/v70/guo17a.html',
 'Suurmeijer et al. (2025). Uncertainty Quantification for Motor Imagery BCI.\narxiv.org/abs/2507.07511',
 'Lee et al. (2019). EEG dataset and OpenBMI toolbox. GigaScience.\ndoi:10.1093/gigascience/giz002',
 'Ganeshkumar et al. (2017). Reject option for EEG motor-imagery BCI.\ndoi:10.1109/EMBC.2017.8037479']
for i,r in enumerate(refs):text(s,r,.8,2.12+i*.87,11.8,.75,17)

elapsed=0;timeline=[];markdown=['# Revised ten-minute presentation','',
    '11 main slides + 3 backup slides. The target finish is 9:40, leaving 20 seconds before a strict 10-minute cutoff.',
    'Timings require rehearsal; Sources and delivery instructions are not spoken.','']
def stamp(t):return f'{t//60}:{t%60:02d}'
for i,s in enumerate(P.slides):
    if i<11:
        count=len(re.findall(r"\b\w+(?:[’'-]\w+)*\b",SPEECH[i]));timing=f'{stamp(elapsed)}–{stamp(elapsed+TIMES[i])}'
        timeline.append(dict(slide=i+1,start=stamp(elapsed),end=stamp(elapsed+TIMES[i]),seconds=TIMES[i],speaker=SPEAKERS[i],words=count))
        note=f'Slide {i+1} | Speaker {SPEAKERS[i]} | {timing}\n\n{SPEECH[i]}\n\nDELIVERY: Explain the diagram instead of reading every line. Timing includes visual pauses and handoffs.\nSOURCES: See the slide footer and project report.'
        markdown+=[f'## Slide {i+1} — {timing} — Speaker {SPEAKERS[i]}','',SPEECH[i],'']
        elapsed+=TIMES[i]
    else:
        note='BACKUP ONLY — outside the ten-minute talk.\nUse for questions about validation, individual results, or algorithm references.\nSources: project report and checked-in experiment records.'
    notes(s,note)
out=HERE/'BCI_presentation_revised_10min.pptx';P.save(out)
words=sum(r['words'] for r in timeline)
markdown.insert(4,f'Main spoken text: {words} words. Planned finish: {stamp(elapsed)}. Data budget and complete-policy comparisons are explained explicitly.')
(HERE/'Speaker_Script_revised_10min.md').write_text('\n'.join(markdown)+'\n')
(HERE/'timing_revised_10min.json').write_text(json.dumps(dict(main_slides=11,backup_slides=3,spoken_words=words,planned_finish=stamp(elapsed),timeline=timeline),indent=2)+'\n')
print(json.dumps(dict(output=str(out),main_words=words,finish=stamp(elapsed)),indent=2))
