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
TIMES=[20,40,45,55,50,60,40,60,60,45,55,50]
SPEAKERS=[1,1,1,1,2,2,2,3,3,4,4,4]
SPEECH=[
"""Hi everyone. We built a system where a person uses EEG to select an object, and a robotic arm picks it up. We then asked how to recognize their intention more accurately when they come back on another day.""",
"""Let me show you the system running. Here we use the first held-out EEG trial from our first confirmation user. Our decoder selects blue, and the arm locates the cube, closes its fingers, lifts it, and places it in the yellow region.

We have a separate controller for those movements. The EEG model only chooses the target.

So we check two things: did the arm move the cube successfully, and did it choose the object the person wanted? This example gets both right. Across users, recognizing the intended target was our main difficulty.""",
"""To work on that, we looked at three ideas from earlier research.

First, we have methods like CSP. We combine signals from different electrodes and look for patterns whose variation helps distinguish imagined movements. We also considered covariance features, which describe how signals from different electrodes change together.

Then we have calibration. We keep a trained model and adjust the scores it gives us. We will explain that with an example shortly.

And we also have adaptation, where we use newer EEG data to update the model itself.

We wanted to compare these ideas in our system.""",
"""Here is how we made a prediction. We filter the recording and take four overlapping windows, each two seconds long.

For each window, we calculate a covariance matrix. If you look at the small example here, the diagonal tells us how much each channel varies. The other entries tell us how the two channels vary together.

We normalize and transform that matrix, then feed the resulting numbers into logistic regression. At four seconds, we average the four predictions.

We first compared this with CSP on four users. We got thirty-seven point five percent, compared with twenty-five percent for CSP. That encouraged us to keep this decoder. We compare those early four-class scores only with each other.""",
"""Once we had that working, we asked: what if we wait a little and look for the same prediction several times? Maybe that would help us avoid acting on an uncertain result.

We tried it on four new users. With our fixed gate, we got twenty-eight correct decisions and forty-nine wrong ones. When we accumulated predictions over time, we got twenty-nine correct and fifty-five wrong.

So we looked more closely. In sixty-six trials, the model chose the same class in all four windows. Forty-four of those were wrong.

That meant we could keep getting the same answer without getting closer to the right answer. This led us to try correcting the scores and updating the decoder.""",
"""Let me explain what we mean by those two options.

For calibration, we keep the decoder we already trained. Suppose it gives left a higher score than right. If we only change the temperature, we can make the scores closer together or further apart. We cannot make right overtake left. If we also learn a bias for each class, then we can change which one comes first.

For retraining, we go back to the EEG examples and their labels. We use them to fit the model again, so it can learn a different way to recognize left and right.

We compared three choices for the same one hundred new labels: use them all for calibration, split them fifty-fifty, or use them all for retraining. We also kept the original two hundred training trials available.""",
"""So, this is how these attempts connect. Waiting did not fix the wrong predictions, so we tried correcting each user's scores. That took accuracy from sixty-three point five to sixty-five point nine four percent in our final comparison, but the gain was small and uncertain.

We then compared that with updating the model, either with calibration or by retraining it fully. Those options gave larger improvements. We used the same test trials to compare them, and the models were already trained separately for each user.""",
"""We used all fifty-four people in OpenBMI, recorded on two days. We used thirty-six people to choose settings, then evaluated on the other eighteen.

Each person had their own model. We trained it on two hundred Day One trials and had one hundred Day Two trials for updating or calibration. Then we tested on a separate one hundred Day Two trials.

We kept that final test set out of training and threshold selection. We also kept each trial's windows together, so overlapping EEG could not appear in both training and testing.

That gave us eighteen hundred held-out trials for each method.""",
"""Now we can compare the four bars. Each model answers every trial, so none can improve its accuracy by skipping difficult cases.

The Day One model gets sixty-three point five percent. Calibration gets sixty-five point nine four. Updating plus calibration gets sixty-eight point three nine, and full retraining gets seventy point three nine.

So we gain six point eight nine percentage points over the original model, and about four point four points over calibration alone.

We got the best accuracy by using the new labels to retrain. We also checked whether this improvement was shared across users.""",
"""Here, each dot is one person. Fourteen improved after retraining, two stayed the same, and two got worse. One went from fifty to seventy-nine percent; another went from sixty-one down to fifty-six.

We repeatedly sampled from these participants and recalculated the average gain. For retraining, the interval was about three to eleven percentage points. For calibration, it included zero.

So the gain from calibration was less clear. Also, when we retrained, we added more data and more recent data together. We still need to work out how much each of those helped.""",
"""We also asked whether to send a command when the model is unsure.

In the first row, we always answer. We get twelve hundred sixty-seven correct decisions and five hundred thirty-three wrong ones.

In the second row, we use the combined model with a confidence threshold. We get one thousand eighty correct, four hundred forty-nine wrong, and two hundred seventy-one skipped trials.

That means eighty-four fewer wrong commands, and one hundred eighty-seven fewer correct ones. Whether that helps depends on the cost of a wrong movement and whether the person can retry.

We changed both the model and the threshold between these rows, so the gate alone cannot explain the difference. These are EEG decisions; we tested the robot separately.""",
"""So, to wrap up, we built a system where a person can use recorded EEG to select a target for a robotic arm.

We then compared several ways to improve that selection. By retraining each person's decoder with their labeled data from the second day, we increased accuracy from sixty-three point five to seventy point three nine percent. That is a gain of six point eight nine percentage points, and fourteen of the eighteen test users improved.

We also learned that calibration gave a smaller improvement, and that avoiding wrong commands could leave more tasks unfinished. Overall, our experiments give us a practical direction for improving EEG-guided manipulation. Thank you."""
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
s=slide('System and motivation','From recorded EEG to an executed pick-and-place',source='Demo: OpenBMI S037, Day 2, first held-out trial; actual model inference + Panda physics rollout')
for x,title,detail in [( .7,'EEG replay','Recorded motor imagery'),(3.75,'Intent decoder','Predict the intended class'),(6.8,'Decision policy','Execute or abstain'),(9.85,'Robot controller','Locate → grasp → place')]:
    box(s,title,detail,x,2.25,2.7,1.3)
    if x<9.8:arrow(s,x+2.73,2.64,.3)
movie=HERE/'media/eeg_to_robot_demo.mp4'
if movie.exists():
    s.shapes.add_movie(str(movie),Inches(.8),Inches(3.70),Inches(4.4),Inches(2.475),
        poster_frame_image=str(HERE/'media/eeg_poster.png'),mime_type='video/mp4')
    text(s,'Click video to play · recorded EEG replay',.85,6.21,5.35,.25,12,MUTED)
else:
    picture(s,Path('outputs/research/demo/first_accepted_pick.png'),.8,3.95,4.4)
text(s,'Two different outcomes',6.45,4.0,5.7,.5,24,BLUE,True)
text(s,'Physical success: the cube reaches the destination.\nIntent success: it is the cube the user meant.',6.45,4.75,5.7,1.35,22)
tag(s,'The EEG decoder chooses the target; the autonomous controller executes the movement.',y=6.50)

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

# 7: connect the hypotheses and outcomes within the same final test set.
s=slide('Our improvement path','How we moved from low accuracy to model updating',
    subtitle='Final OpenBMI comparison: same 1,800 test trials; Day 1 baseline = 63.50%.',
    source='All methods were already user-specific; output calibration is not signal registration.')
table(s,['Attempt','What we change','Accuracy','What we learned'],
    [['Personal calibration','Confidence and class preference','65.94%','Small gain; interval includes 0'],
     ['Update + calibration','Model weights, then output scores','68.39%','Larger observed improvement'],
     ['Full retraining','Refit using all 300 labeled trials','70.39%','Best accuracy in this comparison']],
    .75,2.72,[3.15,4.25,1.65,2.65],.83)
tag(s,'After temporal consistency failed, we tested score correction and decoder updating.')

# 8: full cohort + strict within-user splits.
s=slide('Fair experiment and leakage prevention','54 participants, with two levels of separation',
    subtitle='Small-cohort calibration gains were inconsistent; final comparisons use all 54 users.',
    source='OpenBMI (Lee et al., 2019); frozen full-data protocol; 108 verified caches')
box(s,'36 development users','Choose global settings and regularization.',.75,2.17,5.65,1.2)
box(s,'18 confirmation users','Final evaluation; no test-based tuning.',6.8,2.17,5.65,1.2)
table(s,['Each user’s records','Count','Role'],[['Day 1: both recording blocks',200,'Initial model training'],['Day 2: adaptation block',100,'Retraining and/or calibration'],['Day 2: separate test block',100,'Held out for scoring only']],.75,3.75,[6.0,1.5,4.2],.58)
text(s,'18 × 100 = 1,800 final test trials',.85,6.3,7.1,.55,23,BLUE,True)
text(s,'Windows stay in their trial.\nEach user gets their own model.',8.05,6.2,4.2,.75,16,MUTED)

# 9: editable chart built from actual saved aggregate metrics.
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

# 10: individual effect and interpretation, native editable dots.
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

# 11: decision cost, not a misleading ablation claim.
s=slide('Decision policy and task consequences','Fewer erroneous commands can also mean fewer completed tasks',source='Frozen policies on 1,800 EEG trials; different models AND thresholds; not a gate-only ablation')
table(s,['Complete policy','Correct','Wrong','Abstain'],[['Retrain all, always answer',1267,533,0],['Update + calibrate, gated',1080,449,271]],.75,2.45,[6.2,1.8,1.8,1.5],.72)
for x,n,t,c in [(.85,'84 fewer','wrong commands',GREEN),(5.0,'187 fewer','correct commands',RED),(9.12,'271','abstentions',BLUE)]:
    text(s,n,x,5.0,3.55,.65,30,c,True);text(s,t,x,5.72,3.55,.5,19,MUTED)
tag(s,'Choose the operating point from application costs—not accepted accuracy alone.')

# 12: answers rather than a generic summary.
s=slide('Conclusion','We improved EEG decoding through target-day model updates',source='Scope: recorded, cued EEG; physical simulation demonstrated separately')
for yy,n,title,body in [(2.15,'1','The full pathway works','EEG selects a target; the autonomous arm handles execution.'),
 (3.45,'2','We compared uses of the same new labels','Calibration had limited gains; retraining gave the highest accuracy.'),
 (4.75,'3','Accuracy increased by 6.89 percentage points','63.50% to 70.39%; 14 of 18 confirmation users improved.')]:
    rect(s,.8,yy,.55,.55,BLUE,radius=True);text(s,n,.95,yy+.05,.28,.4,22,WHITE,True)
    text(s,title,1.62,yy,10.6,.45,23,BLUE,True);text(s,body,1.64,yy+.56,10.6,.65,19)
tag(s,'Next: fix the trial count, vary data recency, then test closed-loop retry policies.')

elapsed=0;timeline=[];markdown=['# Revised ten-minute presentation','',
    '12 presentation slides, with no backup pages. The target finish is 9:40, leaving 20 seconds before a strict 10-minute cutoff.',
    'Each main-slide section below contains the spoken script.','']
def stamp(t):return f'{t//60}:{t%60:02d}'
for i,s in enumerate(P.slides):
    if i<len(SPEECH):
        count=len(re.findall(r"\b\w+(?:[’'-]\w+)*\b",SPEECH[i]));timing=f'{stamp(elapsed)}–{stamp(elapsed+TIMES[i])}'
        timeline.append(dict(slide=i+1,start=stamp(elapsed),end=stamp(elapsed+TIMES[i]),seconds=TIMES[i],speaker=SPEAKERS[i],words=count))
        note=f'Slide {i+1} | Speaker {SPEAKERS[i]} | {timing}\n\n{SPEECH[i]}'
        markdown+=[f'## Slide {i+1} — {timing} — Speaker {SPEAKERS[i]}','',SPEECH[i],'']
        elapsed+=TIMES[i]
    else:
        raise ValueError('Unexpected slide without a spoken script')
    notes(s,note)
out=HERE/'BCI_presentation_revised_10min.pptx';P.save(out)
words=sum(r['words'] for r in timeline)
markdown.insert(4,f'Main spoken text: {words} words. Planned finish: {stamp(elapsed)}. Data budget and complete-policy comparisons are explained explicitly.')
(HERE/'Speaker_Script_revised_10min.md').write_text('\n'.join(markdown)+'\n')
(HERE/'timing_revised_10min.json').write_text(json.dumps(dict(main_slides=len(SPEECH),backup_slides=0,spoken_words=words,planned_finish=stamp(elapsed),timeline=timeline),indent=2)+'\n')
print(json.dumps(dict(output=str(out),main_words=words,finish=stamp(elapsed)),indent=2))
