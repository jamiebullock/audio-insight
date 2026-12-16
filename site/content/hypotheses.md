# Hypotheses

These expectations were committed before any count of repositories spanning more than one month had been computed. The commit that first added this file is the registration, and its date is shown with this section. Later changes are dated and listed under Amendments, with the registered wording. They are broad expectations, not formal tests. For each one the site shows the chart it refers to and says whether the data broadly agree, broadly disagree, or cannot tell.

## The hypothesis

The number of new open-source audio software projects on GitHub has grown roughly exponentially, following advances in large language models (LLMs). Simpler projects, such as effect plugins and instruments, make up a growing share of them, and complex applications such as DAWs and audio editors a shrinking one. As the number of new projects has grown, the stars, forks and active life of a typical project have fallen.

The data can show when changes happened and how the mix of projects changed. They cannot show what caused a change, and the site does not claim that LLMs caused any trend it shows.

## Expectations

1. **Growth.** Over the last 18 complete months that are no longer provisional, the monthly count of new plugin projects rises faster than a straight line. On the log axis the series is roughly straight or curves upward.
2. **Growth relative to other software.** Over the same months, the monthly count of new plugin projects grows faster than the monthly count of all new public repositories on GitHub, with both indexed to their 2018 to 2019 mean. *Amended 2026-12-09, see Amendments.*
3. **Simpler projects.** New projects are grouped into three tiers by their labels:
   - *basic*: the plugin classes `compressor`, `eq`, `distortion`, `reverb`, `delay`, `modulation` and `utility`
   - *medium*: the plugin classes `synth`, `sampler`, `sequencer`, `looper`, `pitch-time` and `granular`
   - *complex*: the types `daw`, `audio-editor` and `plugin-host`

   A project with labels in more than one tier counts in the most complex of them. Libraries and other applications are in no tier. The share of new projects in the complex tier falls over the last 18 months and is lower than in the 2019 to 2021 cohorts. The share of each tier is shown. *Amended 2026-12-16, see Amendments.*
4. **Traction and active life.** Compared at the same age, later creation cohorts have fewer stars, fewer forks and a shorter active life than earlier ones. The measures are:
   - stars at 90 and at 365 days: the median, and the share with none
   - forks at 90 and at 365 days: the median, and the share with none
   - the share of repositories active at 6 and at 12 months

   Each quarterly cohort is compared with the 2019 to 2021 cohorts at the same age, and the trend across cohorts since 2018 is shown.

## How the expectations are judged

The judgement uses all repositories in the dataset. The substantive-only view is shown on the site but is not part of the judgement.

An expectation *broadly agrees* when the predicted direction holds and the difference is larger than the uncertainty shown on its chart. It *broadly disagrees* when the opposite direction holds by the same standard. Otherwise the site says it *cannot tell*. The judgement is first made on the first full data snapshot published after the classification rules are frozen. Later snapshots update it, and the site shows the date of the snapshot used.

## Definitions

**Provisional months.** Repositories often gain topics and README text after creation, so the most recent months are undercounted at first. The month of the snapshot and the three before it are provisional and take no part in the judgement.

**Comparison at the same age.** Young projects have had less time to collect stars and forks and to show whether they stay active, so cohorts are compared only at a fixed age, using only repositories old enough to have reached it.

- *Stars at N days* counts current stargazers who had starred the repository within N days of its creation.
- *Forks at N days* counts existing forks created within N days of the repository's creation.
- A repository is *active at h months* if it has a commit by an author who is not a bot on its default branch between `h` and `h + 6` months after its creation.

## Known biases

- Recall is not measured. A repository without audio topics or keywords is not found.
- Deleted repositories are missing, and older cohorts have had longer to lose them. Deleted projects are likely to have had little traction, so older cohorts can look stronger than they were, which favours expectation 4. The methodology page gives an estimate of the deleted fraction for cohorts up to 2026-10. *Amended 2026-12-16.*
- Stars from accounts since deleted, withdrawn stars and deleted forks are not counted. Older cohorts have had longer to lose them, which works against expectation 4.
- The number of new repositories across GitHub is inflated by bot- and AI-generated repositories. If that inflation grew over the period, the count of all new repositories grows faster, which works against expectation 2. *Amended 2026-12-09.*
- LLMs are likely to affect software of every kind, so expectation 2 can fail even if LLMs changed audio software. *Amended 2026-12-09.*

## Amendments

**2026-12-16.** A plugin class `granular` was added to the medium tier: granular synths and granular effects, which fit none of the registered classes. A granular synth is labelled `granular`, not `synth`. The class was added while the classifier was being checked against a hand-labelled sample, before any tier share by month or cohort had been computed. The estimate of the deleted fraction now uses a source of repository metadata that covers cohorts up to 2026-10. The registered wording was:

- Expectation 3: "*medium*: the plugin classes `synth`, `sampler`, `sequencer`, `looper` and `pitch-time`"
- Known biases: "The methodology page gives an estimate of the deleted fraction for cohorts up to 2025-09."

**2026-12-09.** Expectation 2 compared plugin projects with a control niche: a group of non-audio software projects found and classified in the same way. The control niche is deferred, and expectation 2 now compares with all new public repositories on GitHub. The change was made before either series had been collected. The registered wording was:

- Expectation 2: "Over the same months, new plugin projects grow faster than new projects in the control niche, with both indexed to their 2018 to 2019 mean."
- Known biases: "The number of new repositories across GitHub is inflated by bot- and AI-generated repositories, which is why expectation 2 compares against a control niche."
- Known biases: "LLMs are likely to affect software in the control niche as well, so expectation 2 can fail even if LLMs changed audio software."
