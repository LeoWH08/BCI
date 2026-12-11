# Revised ten-minute presentation

11 main slides + 3 backup slides. The target finish is 9:40, leaving 20 seconds before a strict 10-minute cutoff.
Timings require rehearsal; Sources and delivery instructions are not spoken.
Main spoken text: 1206 words. Planned finish: 9:40. Data budget and complete-policy comparisons are explained explicitly.

## Slide 1 — 0:00–0:20 — Speaker 1

Our project uses motor-imagery EEG to select a target for a robotic arm. The robot can perform the grasp, but only if we decode the right intention. We investigate how to improve that decision when the same user returns on another day.

## Slide 2 — 0:20–1:05 — Speaker 1

This is the complete engineering pathway. Recorded EEG is replayed, a classifier predicts an intention, and a decision policy either issues a target command or waits. The robot locates the selected cube using RGB and depth, then grasps, transfers, and releases it.

The distinction at the bottom is essential. A successful grasp does not prove successful brain control: the arm can move the wrong object perfectly. Our earlier physical experiments showed that execution was reliable in these simple scenes, while target selection was much weaker. That made intent decoding the main problem to study.

## Slide 3 — 1:05–1:50 — Speaker 1

Three established ideas guided us. First, spatial-feature methods such as CSP emphasize EEG patterns whose variance differs between imagined movements. Our later decoder represents how EEG channels vary together using covariance features.

Second, temperature scaling adjusts the confidence of a trained classifier. Temperature alone cannot change which class ranks first. A class-specific bias can change that ranking.

Third, BCI adaptation updates the classifier using a user's newer signals. This is different from correcting its output scores. Prior research motivates all three approaches; our contribution is comparing them within a working EEG-to-robot system under controlled data budgets.

## Slide 4 — 1:50–2:45 — Speaker 1

Here is the actual decoder, rather than just its name. We first retain the sensorimotor frequency band and extract four overlapping two-second windows. These observations all belong to one trial.

For each window, a covariance matrix describes channel variation and co-variation. We regularize that estimate, normalize it, and take a matrix logarithm to obtain numerical features. Logistic regression then maps those features to class scores. The four window predictions are averaged at four seconds.

In an early matched four-user PhysioNet experiment, this representation achieved thirty-seven point five percent, compared with twenty-five percent for CSP. That preliminary result motivated using the covariance decoder in later comparisons. It is four-class evidence, not directly comparable with the final binary scores.

## Slide 5 — 2:45–3:40 — Speaker 2

Once the pipeline worked, we tried to avoid wrong commands by waiting for more consistent evidence. The hypothesis was that an uncertain intention might become clearer over time.

On a new four-user cohort, however, the fixed confidence gate produced twenty-eight correct and forty-nine wrong decisions. Temporal accumulation produced twenty-nine correct and fifty-five wrong. It decided earlier, but did not improve reliability.

The diagnostic on the right explains why. Sixty-six trials predicted the same class across all four windows, yet forty-four were wrong. The model was stable, but stably wrong. So adding more confirmation rules was not enough. We needed to correct user-specific score bias or change the underlying decoder.

## Slide 6 — 3:40–4:45 — Speaker 2

That failure leads to the distinction illustrated here. Output calibration leaves the trained decoder fixed. It transforms the scores using a temperature and optional class bias. Temperature can soften overconfidence; bias can change the relative preference for left versus right.

Retraining takes a different route. It uses the newly labeled EEG to refit the feature standardization and classifier weights, changing the mapping from EEG features to intention.

Our question is therefore how to allocate the same one hundred new labels. We can use all one hundred for calibration, split them fifty-fifty between model updating and calibration, or use all one hundred for retraining. In every case, the original two hundred training trials remain available. This separates three uses of the same labeling effort, rather than rewarding one method simply for receiving more target-day labels.

## Slide 7 — 4:45–6:00 — Speaker 3

We tested this on the complete fifty-four-person OpenBMI cohort, recorded on two days. There are two separate levels of data splitting.

At the user level, thirty-six participants are used to select settings, and eighteen are held out for final confirmation. At the sample level, every participant, including those eighteen, has their own training data. We use all two hundred Day One trials for the initial model, one hundred Day Two trials for adaptation, and a separate one hundred Day Two trials for testing.

No target test trial is used for fitting or threshold selection. Overlapping windows stay with their parent trial. Calibration uses trial-level cross-fitting, and its personal threshold uses calibration labels only.

The confirmation result is therefore eighteen hundred test trials from eighteen people. It is user-specific cross-day decoding, not zero-shot decoding of an untrained person. All adaptation arms have three hundred non-test labels in total.

## Slide 8 — 6:00–7:05 — Speaker 3

For this result, every model answers every trial. The score is ordinary left-versus-right classification accuracy; no method can improve its score by rejecting difficult examples.

The Day One model reaches sixty-three point five percent. Personal output calibration reaches sixty-five point nine four. Updating plus calibration reaches sixty-eight point three nine. Full retraining reaches seventy point three nine percent.

The gain over the Day One model is six point eight nine percentage points. The equal-budget comparison is between the last three bars: full retraining is about four point four points above calibration alone.

This supports updating the decoder as the strongest tested use of the new labels. It does not prove that calibration is useless, or that seventy percent is sufficient for dependable robotic use. It tells us which strategy worked best under this protocol.

## Slide 9 — 7:05–7:55 — Speaker 4

We also checked individuals rather than reporting only the average. Each dot is one person's accuracy change after full retraining. Fourteen improved, two tied, and two declined.

The largest gains were twenty-nine percentage points. One declining participant moved from sixty-one to fifty-six percent. Those outcomes are retained in the analysis.

Paired participant bootstrap intervals put the average retraining gain at roughly three to eleven percentage points. Calibration alone has an interval that includes zero, so its smaller gain is less clear.

There is also an unresolved mechanism: retraining adds more data and more recent data simultaneously. A fixed-count comparison is needed before attributing the benefit entirely to adapting across days.

## Slide 10 — 7:55–8:55 — Speaker 4

For a robot interface, we must also ask whether to execute uncertain predictions. The first row uses full retraining and always answers. It makes twelve hundred sixty-seven correct and five hundred thirty-three wrong decisions.

The second row combines updating, calibration, and a gate. It makes one thousand eighty correct decisions, four hundred forty-nine wrong decisions, and skips two hundred seventy-one trials.

That is eighty-four fewer wrong commands, but also one hundred eighty-seven fewer correct commands. These are two complete policies with different models and thresholds, not a clean gate-only ablation.

If an incorrect movement is costly and the user can retry, that tradeoff may be worthwhile. If skipped trials prevent task completion, it may not. We therefore keep correct, wrong, and abstained decisions visible together. These large-cohort counts measure EEG decisions; they are not eighteen hundred physical robot trials.

## Slide 11 — 8:55–9:40 — Speaker 4

We built an EEG-to-robot pathway and identified intention decoding as its bottleneck. Temporal consistency did not repair stable errors. Personal calibration had limited gains, while full retraining gave the strongest accuracy at the same target-day label budget.

Gating reduced wrong commands but also lost correct commands. A useful next experiment would hold training count fixed and vary data recency, followed by closed-loop manipulation with retries. Our practical takeaway is to update the intention decoder with current-day user data before adding motion-control complexity. Thank you.

