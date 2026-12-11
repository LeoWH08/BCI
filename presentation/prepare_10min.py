"""Preserve the uploaded deck; update spoken notes and two short context lines."""
from pathlib import Path
from zipfile import ZipFile
import xml.etree.ElementTree as ET
import re
import json

HERE=Path(__file__).resolve().parent
NS={'a':'http://schemas.openxmlformats.org/drawingml/2006/main','p':'http://schemas.openxmlformats.org/presentationml/2006/main'}
ET.register_namespace('a',NS['a']);ET.register_namespace('p',NS['p'])

SCRIPTS=[
"""Our project connects motor-imagery EEG to robotic manipulation. The user selects a target through EEG, while the robot handles the grasp and placement. Today, we focus on the main bottleneck: recognizing the right intention across different days. Specifically, how should we use one hundred new labeled trials: calibrate the old decoder, retrain it, or combine both?""",
"""In our task, a visual cue asks a participant to imagine moving the left or right hand. The decoder reads EEG and predicts the intended class. In the robotic application, those classes can select different objects to manipulate.

The practical difficulty is that yesterday's decoder may not work equally well today. EEG can differ across sessions even for the same person doing the same task. If the decoder chooses the wrong target, the robot may execute a perfectly successful grasp of the wrong object.

That is why our question concerns intent recognition before motion execution. We assume the returning user provides one hundred labeled trials on the second day. The question is how to spend that labeling effort most effectively, rather than simply adding a more complicated model.""",
"""Prior work suggests two ways to respond. Vidaurre and colleagues studied adapting BCI classifiers as users interact with a system. The idea is to update the model when the user's signal changes.

The second approach is output calibration. Guo and colleagues introduced temperature scaling as a simple way to adjust confidence scores. Related motor-imagery research also studies whether confidence is useful for rejecting uncertain commands.

These approaches operate at different levels. Calibration corrects output scores; retraining changes the decoder itself. We compare them using the same new labels, rather than assume either approach must be better.""",
"""We used all fifty-four participants in OpenBMI, with recordings from two different days. The three numbers at the top are per person, not totals across the dataset.

First, all two hundred Day One trials train the initial decoder. It uses log-covariance EEG features and logistic regression, with predictions averaged over four windows at a four-second deadline. Every method uses this same decoder family and signal processing.

Next, the table shows three uses of the one hundred labeled Day Two adaptation trials. Output calibration uses all one hundred to correct scores. The combined method uses fifty to update training and fifty to calibrate. Full retraining uses all one hundred together with the original two hundred, so it trains on three hundred trials. These three approaches have the same total label budget.

Finally, the separate one hundred Day Two test trials are never used for training, calibration, or threshold selection. We chose settings on thirty-six participants and confirmed them on the other eighteen. Each confirmation participant still has their own training and adaptation data. So this is user-specific decoding, not zero-shot prediction for a completely untrained person. The eighteen test sets give eighteen hundred held-out trials per method.""",
"""This first result removes rejection from the comparison. Every model must answer left or right on every trial, so the accuracy differences cannot be explained by skipping difficult examples.

The Day One baseline achieved sixty-three point five percent. Correcting its output scores raised accuracy to sixty-five point nine four percent. Updating with fifty new trials and calibrating with the remaining fifty reached sixty-eight point three nine percent. Full retraining reached seventy point three nine percent.

The large number on the right is the improvement over the Day One model: six point eight nine percentage points. That is an absolute difference, not a relative percentage increase. More importantly, the last three bars compare ways of spending the same one hundred new labels. Full retraining was about four point four percentage points above output calibration alone.

Our interpretation is that correcting confidence has limited ability to repair a decoder that predicts the wrong class. Updating the decoder itself was more useful in this setting. However, retraining adds both more data and more recent data. This experiment does not tell us how much of the improvement came from each factor. We therefore describe the observed comparison, not a proven explanation for the gain.""",
"""The average is useful, but we also need to know whether it hides very different experiences across users. Here, each dot is one confirmation participant, and the horizontal axis is their change from the Day One model to full retraining.

Fourteen improved, two stayed the same, and two declined. One participant increased from fifty to seventy-nine percent, while another decreased from sixty-one to fifty-six. We included both outcomes rather than selecting favorable users.

We also resampled participants, keeping each participant's two model scores paired. The descriptive interval for the retraining gain was about three to eleven percentage points. The interval for calibration alone included zero, so that smaller gain is less clear.

These intervals compare methods against the Day One baseline. They do not prove that every returning user benefits, and they are not a guarantee for future sessions. The practical finding is improvement for most, but not all, users.""",
"""Recognition accuracy is only one part of a control interface. When a prediction becomes a robot command, a wrong answer can be more costly than waiting. We therefore also studied policies that can abstain when their confidence is too low.

The first row is full retraining with an answer on every trial: twelve hundred sixty-seven correct commands and five hundred thirty-three wrong commands. The second row is the update-and-calibration model with its confidence gate: one thousand eighty correct, four hundred forty-nine wrong, and two hundred seventy-one abstentions.

The callouts summarize the tradeoff. We avoid eighty-four wrong commands, but also lose one hundred eighty-seven correct commands. Together, those differences account for the two hundred seventy-one skipped trials.

There is an important qualification: these rows compare two complete policies. Both the trained model and the decision rule differ. The table does not isolate the causal effect of adding a gate to an otherwise identical model.

Whether the tradeoff is worthwhile depends on the application. If a user can retry and an incorrect movement is costly, abstention may be preferable. If each missed decision prevents task completion, always answering may be more useful. We should count correct, wrong, and skipped trials together instead of reporting only accuracy on the accepted trials.""",
"""The answer to our main question is that, at this label budget, full retraining gave the highest observed accuracy. Most confirmation users improved, although some did not.

Our second takeaway is that a confidence gate changes the balance between wrong actions and unfinished tasks. Fewer mistakes alone do not establish a better controller.

For the original EEG-to-robot project, this points us toward updating the intent decoder before adding more motion-control complexity. The large OpenBMI result measures recorded-EEG decisions, while the robot execution was demonstrated separately in simulation.

A useful follow-up would hold the number of training trials fixed and vary how recent they are. That would separate the benefits of more data from the benefits of current-day data. Thank you.""",
"""This is our backup implementation slide. Recorded EEG is processed using a causal eight-to-thirty-hertz filter, four overlapping windows, log-covariance features, and logistic regression. The PhysioNet engineering prototype maps decoded commands to colored targets or a home action. RGB-D localization and the Panda controller then complete the selected manipulation in simulation.

The two-class OpenBMI benchmark and the four-class PhysioNet prototype have different label sets, so their accuracy values should not be compared directly. The EEG panel in the robot video summarizes replay that occurred before movement; it is not live concurrent acquisition."""
]

DURATIONS=[30,65,45,100,100,80,105,55]
SPEAKERS=[1,1,1,2,3,3,4,4]


def body_shapes(root):
    for shape in root.findall('.//p:sp',NS):
        ph=shape.find('.//p:ph',NS)
        if ph is not None and ph.get('type')=='body':yield shape


def paragraphs(shape):
    return [''.join(e.text or '' for e in pa.findall('.//a:t',NS)) for pa in shape.findall('.//a:p',NS)]


def stamp(sec):return f'{sec//60}:{sec%60:02d}'


def main():
    original=HERE/'BCI_presentation.pptx'
    target=HERE/'BCI_presentation_10min.pptx'
    timeline=[];elapsed=0;spoken_total=0;old_total=0
    with ZipFile(original) as zin,ZipFile(target,'w') as zout:
        for item in zin.infolist():
            content=zin.read(item.filename)
            match=re.fullmatch(r'ppt/notesSlides/notesSlide(\d+)\.xml',item.filename)
            if match:
                number=int(match.group(1));root=ET.fromstring(content)
                shapes=list(body_shapes(root))
                if len(shapes)!=1:raise ValueError(f'Expected one notes body for slide {number}')
                shape=shapes[0];old='\n'.join(paragraphs(shape))
                source=old.partition('Sources')[2].strip()
                if number<=8:
                    original_speech=old.partition('Sources')[0].splitlines()[2:]
                    old_total+=len(re.findall(r"\b[\w]+(?:[’'-][\w]+)*\b",' '.join(original_speech)))
                    timing=f'{stamp(elapsed)}–{stamp(elapsed+DURATIONS[number-1])} / Speaker {SPEAKERS[number-1]}'
                    words=len(re.findall(r"\b[\w]+(?:[’'-][\w]+)*\b",SCRIPTS[number-1]))
                    timeline.append(dict(slide=number,speaker=SPEAKERS[number-1],start=stamp(elapsed),
                        end=stamp(elapsed+DURATIONS[number-1]),seconds=DURATIONS[number-1],spoken_words=words))
                    elapsed+=DURATIONS[number-1];spoken_total+=words
                else:timing='Backup / Q&A only — not included in the ten-minute talk'
                text=['Notes',timing,'',*SCRIPTS[number-1].split('\n'),'',
                    'Delivery','Use natural pauses to explain the visual; timing is a rehearsal target, not a guarantee.']
                if number==4:text+=['Point to the 200 / 100 / 100 counts, then the three budget rows.']
                if number==5:text+=['Point to the four bars in order; pause after the 6.89-point gain.']
                if number==6:text+=['Pause on the two declines; keep the uncertainty explanation brief.']
                if number==7:text+=['Point to both rows and all three callouts. These are different policies, not a gate-only ablation.']
                text+=['','Sources',source]
                body=shape.find('p:txBody',NS)
                for child in list(body):
                    if child.tag==f'{{{NS["a"]}}}p':body.remove(child)
                for line in text:
                    pa=ET.SubElement(body,f'{{{NS["a"]}}}p')
                    if line:
                        run=ET.SubElement(pa,f'{{{NS["a"]}}}r');ET.SubElement(run,f'{{{NS["a"]}}}t').text=line
                content=ET.tostring(root,encoding='utf-8',xml_declaration=True)
            if item.filename=='ppt/slides/slide1.xml':
                root=ET.fromstring(content)
                for node in root.findall('.//a:t',NS):
                    if node.text=='How should we use 100 labeled trials from the next day?':
                        node.text='EEG-guided manipulation: how should we use new-day labels?'
                content=ET.tostring(root,encoding='utf-8',xml_declaration=True)
            if item.filename=='ppt/slides/slide2.xml':
                root=ET.fromstring(content)
                for node in root.findall('.//a:t',NS):
                    if node.text=='Predict imagined left-hand or right-hand movement from EEG':
                        node.text='Decode left/right motor imagery to select a robot target'
                content=ET.tostring(root,encoding='utf-8',xml_declaration=True)
            zout.writestr(item,content)
    script=['# Ten-minute presentation speaker script','',
        f'Original main-slide speech: approximately {old_total} words (excluding sources and timing labels).',
        f'Revised main-slide speech: {spoken_total} words; planned finish {stamp(elapsed)}, with 20 seconds of buffer before 10:00.',
        'Timing depends on delivery; rehearse aloud. Do not read Delivery or Sources sections.',
        '', '| Slide | Speaker | Time | Spoken words |','|---|---:|---|---:|']
    for row in timeline:script.append(f"| {row['slide']} | {row['speaker']} | {row['start']}–{row['end']} | {row['spoken_words']} |")
    for i,text in enumerate(SCRIPTS):
        script+=['',f'## Slide {i+1}'+(' — backup only' if i==8 else ''),'',text]
    (HERE/'Speaker_Script_10min.md').write_text('\n'.join(script)+'\n')
    (HERE/'timing_10min.json').write_text(json.dumps(dict(original_spoken_words=old_total,
        revised_spoken_words=spoken_total,planned_finish=stamp(elapsed),timeline=timeline),indent=2)+'\n')
    print(json.dumps(dict(original_main_words=old_total,revised_main_words=spoken_total,planned_finish=stamp(elapsed)),indent=2))


if __name__=='__main__':main()
