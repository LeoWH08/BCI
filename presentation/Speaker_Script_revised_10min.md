# Revised ten-minute presentation

12 presentation slides, with no backup pages. The target finish is 9:40, leaving 20 seconds before a strict 10-minute cutoff.
Each main-slide section below contains the spoken script.
Main spoken text: 1200 words. Planned finish: 9:40. Data budget and complete-policy comparisons are explained explicitly.

## Slide 1 — 0:00–0:20 — Speaker 1

Hi everyone. We built a system where a person uses EEG to select an object, and a robotic arm picks it up. We then asked how to recognize their intention more accurately when they come back on another day.

## Slide 2 — 0:20–1:00 — Speaker 1

Let me show you the system running. Here we use the first held-out EEG trial from our first confirmation user. Our decoder selects blue, and the arm locates the cube, closes its fingers, lifts it, and places it in the yellow region.

We have a separate controller for those movements. The EEG model only chooses the target.

So we check two things: did the arm move the cube successfully, and did it choose the object the person wanted? This example gets both right. Across users, recognizing the intended target was our main difficulty.

## Slide 3 — 1:00–1:45 — Speaker 1

To work on that, we looked at three ideas from earlier research.

First, we have methods like CSP. We combine signals from different electrodes and look for patterns whose variation helps distinguish imagined movements. We also considered covariance features, which describe how signals from different electrodes change together.

Then we have calibration. We keep a trained model and adjust the scores it gives us. We will explain that with an example shortly.

And we also have adaptation, where we use newer EEG data to update the model itself.

We wanted to compare these ideas in our system.

## Slide 4 — 1:45–2:40 — Speaker 1

Here is how we made a prediction. We filter the recording and take four overlapping windows, each two seconds long.

For each window, we calculate a covariance matrix. If you look at the small example here, the diagonal tells us how much each channel varies. The other entries tell us how the two channels vary together.

We normalize and transform that matrix, then feed the resulting numbers into logistic regression. At four seconds, we average the four predictions.

We first compared this with CSP on four users. We got thirty-seven point five percent, compared with twenty-five percent for CSP. That encouraged us to keep this decoder. We compare those early four-class scores only with each other.

## Slide 5 — 2:40–3:30 — Speaker 2

Once we had that working, we asked: what if we wait a little and look for the same prediction several times? Maybe that would help us avoid acting on an uncertain result.

We tried it on four new users. With our fixed gate, we got twenty-eight correct decisions and forty-nine wrong ones. When we accumulated predictions over time, we got twenty-nine correct and fifty-five wrong.

So we looked more closely. In sixty-six trials, the model chose the same class in all four windows. Forty-four of those were wrong.

That meant we could keep getting the same answer without getting closer to the right answer. This led us to try correcting the scores and updating the decoder.

## Slide 6 — 3:30–4:30 — Speaker 2

Let me explain what we mean by those two options.

For calibration, we keep the decoder we already trained. Suppose it gives left a higher score than right. If we only change the temperature, we can make the scores closer together or further apart. We cannot make right overtake left. If we also learn a bias for each class, then we can change which one comes first.

For retraining, we go back to the EEG examples and their labels. We use them to fit the model again, so it can learn a different way to recognize left and right.

We compared three choices for the same one hundred new labels: use them all for calibration, split them fifty-fifty, or use them all for retraining. We also kept the original two hundred training trials available.

## Slide 7 — 4:30–5:10 — Speaker 2

So, this is how these attempts connect. Waiting did not fix the wrong predictions, so we tried correcting each user's scores. That took accuracy from sixty-three point five to sixty-five point nine four percent in our final comparison, but the gain was small and uncertain.

We then compared that with updating the model, either with calibration or by retraining it fully. Those options gave larger improvements. We used the same test trials to compare them, and the models were already trained separately for each user.

## Slide 8 — 5:10–6:10 — Speaker 3

We used all fifty-four people in OpenBMI, recorded on two days. We used thirty-six people to choose settings, then evaluated on the other eighteen.

Each person had their own model. We trained it on two hundred Day One trials and had one hundred Day Two trials for updating or calibration. Then we tested on a separate one hundred Day Two trials.

We kept that final test set out of training and threshold selection. We also kept each trial's windows together, so overlapping EEG could not appear in both training and testing.

That gave us eighteen hundred held-out trials for each method.

## Slide 9 — 6:10–7:10 — Speaker 3

Now we can compare the four bars. Each model answers every trial, so none can improve its accuracy by skipping difficult cases.

The Day One model gets sixty-three point five percent. Calibration gets sixty-five point nine four. Updating plus calibration gets sixty-eight point three nine, and full retraining gets seventy point three nine.

So we gain six point eight nine percentage points over the original model, and about four point four points over calibration alone.

We got the best accuracy by using the new labels to retrain. We also checked whether this improvement was shared across users.

## Slide 10 — 7:10–7:55 — Speaker 4

Here, each dot is one person. Fourteen improved after retraining, two stayed the same, and two got worse. One went from fifty to seventy-nine percent; another went from sixty-one down to fifty-six.

We repeatedly sampled from these participants and recalculated the average gain. For retraining, the interval was about three to eleven percentage points. For calibration, it included zero.

So the gain from calibration was less clear. Also, when we retrained, we added more data and more recent data together. We still need to work out how much each of those helped.

## Slide 11 — 7:55–8:50 — Speaker 4

We also asked whether to send a command when the model is unsure.

In the first row, we always answer. We get twelve hundred sixty-seven correct decisions and five hundred thirty-three wrong ones.

In the second row, we use the combined model with a confidence threshold. We get one thousand eighty correct, four hundred forty-nine wrong, and two hundred seventy-one skipped trials.

That means eighty-four fewer wrong commands, and one hundred eighty-seven fewer correct ones. Whether that helps depends on the cost of a wrong movement and whether the person can retry.

We changed both the model and the threshold between these rows, so the gate alone cannot explain the difference. These are EEG decisions; we tested the robot separately.

## Slide 12 — 8:50–9:40 — Speaker 4

So, to wrap up, we built a system where a person can use recorded EEG to select a target for a robotic arm.

We then compared several ways to improve that selection. By retraining each person's decoder with their labeled data from the second day, we increased accuracy from sixty-three point five to seventy point three nine percent. That is a gain of six point eight nine percentage points, and fourteen of the eighteen test users improved.

We also learned that calibration gave a smaller improvement, and that avoiding wrong commands could leave more tasks unfinished. Overall, our experiments give us a practical direction for improving EEG-guided manipulation. Thank you.

