# Revised ten-minute presentation

11 main slides + 3 backup slides. The target finish is 9:40, leaving 20 seconds before a strict 10-minute cutoff.
Timings require rehearsal; Sources and delivery instructions are not spoken.
Main spoken text: 1201 words. Planned finish: 9:40. Data budget and complete-policy comparisons are explained explicitly.

## Slide 1 — 0:00–0:20 — Speaker 1

Hi everyone. We built a system where a person uses EEG to select an object, and a robotic arm picks it up. We then asked how to recognize their intention more accurately when they come back on another day.

## Slide 2 — 0:20–1:05 — Speaker 1

Let me start with how the system works. We take a recorded EEG trial and play it through our decoder. We get a predicted intention, choose whether to send that command, and then let the arm find and move the selected cube.

Now, imagine the person meant the red cube, and our decoder chose blue. The arm might pick up the blue cube and place it correctly. We would still count that as a failure, because we moved the wrong object.

We saw this problem in our experiments. So we focused on improving the decision about which target the person wanted.

## Slide 3 — 1:05–1:50 — Speaker 1

To work on that, we looked at three ideas from earlier research.

First, we have methods like CSP. We combine signals from different electrodes and look for patterns whose variation helps distinguish imagined movements. We also considered covariance features, which describe how signals from different electrodes change together.

Then we have calibration. We keep a trained model and adjust the scores it gives us. We will explain that with an example shortly.

And we also have adaptation, where we use newer EEG data to update the model itself.

We wanted to compare these ideas in our system.

## Slide 4 — 1:50–2:45 — Speaker 1

Here is how we made a prediction. We filter the recording and take four overlapping windows, each two seconds long.

For each window, we calculate a covariance matrix. If you look at the small example here, the diagonal tells us how much each channel varies. The other entries tell us how the two channels vary together.

We normalize and transform that matrix, then feed the resulting numbers into logistic regression. At four seconds, we average the four predictions.

We first compared this with CSP on four users. We got thirty-seven point five percent, compared with twenty-five percent for CSP. That encouraged us to keep this decoder. We compare those early four-class scores only with each other.

## Slide 5 — 2:45–3:40 — Speaker 2

Once we had that working, we asked: what if we wait a little and look for the same prediction several times? Maybe that would help us avoid acting on an uncertain result.

We tried it on four new users. With our fixed gate, we got twenty-eight correct decisions and forty-nine wrong ones. When we accumulated predictions over time, we got twenty-nine correct and fifty-five wrong.

So we looked more closely. In sixty-six trials, the model chose the same class in all four windows. Forty-four of those were wrong.

That meant we could keep getting the same answer without getting closer to the right answer. This led us to try correcting the scores and updating the decoder.

## Slide 6 — 3:40–4:45 — Speaker 2

Let me explain what we mean by those two options.

For calibration, we keep the decoder we already trained. Suppose it gives left a higher score than right. If we only change the temperature, we can make the scores closer together or further apart. We cannot make right overtake left. If we also learn a bias for each class, then we can change which one comes first.

For retraining, we go back to the EEG examples and their labels. We use them to fit the model again, so it can learn a different way to recognize left and right.

We compared three choices for the same one hundred new labels: use them all for calibration, split them fifty-fifty, or use them all for retraining. We also kept the original two hundred training trials available.

## Slide 7 — 4:45–6:00 — Speaker 3

We used OpenBMI, with fifty-four people recorded on two days.

We used thirty-six people to choose our settings. Then we evaluated those settings on the other eighteen people.

Within each person, we also kept the data separate. We trained on two hundred trials from Day One. We had one hundred trials from Day Two for updating or calibration. Then we tested on a separate one hundred Day Two trials.

So, even for those eighteen test users, we trained a model using their own training data. We did not use their final test trials to train it or choose thresholds.

We also kept each trial's windows together, to avoid training and testing on overlapping EEG.

This gave us eighteen hundred held-out trials for each method.

## Slide 8 — 6:00–7:05 — Speaker 3

Now we can look at the main result. On this slide, every model has to choose left or right for every trial. We are not skipping any trials.

With the Day One model, we got sixty-three point five percent. With calibration, we got sixty-five point nine four. With updating and calibration together, we got sixty-eight point three nine. And with full retraining, we got seventy point three nine.

That is six point eight nine percentage points above the original model. If we compare retraining with calibration alone, the difference is about four point four points.

So, with these data, we got the best accuracy by using the new labels to retrain the model. We then checked whether that improvement was shared across users.

## Slide 9 — 7:05–7:55 — Speaker 4

Here, each dot is one person. It shows how their accuracy changed after retraining.

We had fourteen people improve, two stay the same, and two get worse. For example, one person went from fifty to seventy-nine percent. Another went from sixty-one down to fifty-six.

We also repeatedly resampled the participants to estimate how much the average gain could vary. For retraining, the interval was about three to eleven percentage points. For calibration alone, it included zero, so that smaller gain was less clear.

There is still something we cannot separate here. We gave the model more data, and those data were also more recent. We need another comparison to work out how much each of those helped.

## Slide 10 — 7:55–8:55 — Speaker 4

We also asked what to do when the model is unsure. Should we send the command, or wait?

In the first row, we always give an answer. We have twelve hundred sixty-seven correct decisions and five hundred thirty-three wrong ones.

In the second row, we use the combined model and only send a command when it passes a confidence threshold. We have one thousand eighty correct, four hundred forty-nine wrong, and two hundred seventy-one skipped trials.

So we avoid eighty-four wrong commands, and we also lose one hundred eighty-seven correct ones. Whether that is useful depends on how costly a wrong action is and whether the person can retry.

Also, we changed both the model and the threshold between these rows. We cannot say the gate alone caused the difference. These are EEG decision counts; we tested the robot separately.

## Slide 11 — 8:55–9:40 — Speaker 4

So, to wrap up, we built a system where EEG selects a target and the arm moves it. The main difficulty was recognizing the target the person wanted.

We tried waiting for consistent predictions, correcting the scores, and updating the model. With the same new-label budget, we got the highest accuracy from full retraining. We also saw why we need to count skipped trials when we judge a gate.

Next, we would keep the training count fixed and change how recent the data are. We would also test robot tasks with retries. Thank you.

