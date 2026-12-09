# The True Cost of Late-Night Doomscrolling

*"Just a couple of TikToks and then I'm snoozing."* Hours later it's 1 AM, and the next day you have no energy at all.

This project measures how nighttime habits (screen time, which app you use, screen brightness, caffeine, exercise) affect sleep, and builds a **two-stage machine learning pipeline** that predicts next-day fatigue using only information available *before* you go to sleep.

**Dataset:** [Sleep Debt and Screen Time (Kaggle)](https://www.kaggle.com/datasets/samartalwar/sleep-debt-and-screen-time-late-night-phone-habits): 8,500 people, 18 features.

## Results

| Pipeline stage | Target | Holdout R² | Holdout RMSE |
| :--- | :--- | :---: | :---: |
| Stage 1 | Sleep latency (min) | 0.865 | 6.31 |
| Stage 1 | Total sleep (min) | 0.809 | 38.33 |
| **Stage 2** | **Next-day fatigue (1–10)** | **0.829** | **1.118** |

The two-stage pipeline does better on fatigue than the best direct, single-stage model (Random Forest, R² 0.810).

![Stage 2 predictions vs. actual, and feature importances](figures/stage2_predictions_and_importances.png)

## Key findings

- **What you scroll matters more than how long you scroll.** Average bedtime phone time is about 60 minutes for every app, but algorithmic short-form feeds (TikTok/Reels, Instagram/Reddit) go with longer sleep latency and higher next-day fatigue than reading or podcasts.
- **Habits compound.** Interaction features, phone minutes × screen brightness and phone minutes × evening caffeine, were the only engineered features that improved the models.
- **Night owls are the most fatigued.** This is consistent with "social jetlag": a late body clock clashing with early schedules.
- **Snoozes were excluded as a leak.** `morning_alarm_snoozes` correlates about 0.88 with fatigue, but it is only observed the next morning, so it was dropped from the features.

<p align="center">
  <img src="figures/metrics_by_app.png" width="85%" alt="Fatigue, sleep hours and latency by primary bedtime app">
</p>

## Approach

1. **EDA**: distributions, correlations, and breakdowns by gender, chronotype and app.
2. **Preprocessing**: one-hot encoding of categorical columns, durations converted to minutes, leaky and ID columns dropped, 80/20 split stratified on `sleep_debt_category`.
3. **Feature engineering experiments** (Linear, Ridge, Random Forest, XGBoost):
   - Interaction features: **kept**
   - Non-linear transforms (phone minutes², a >60 min flag): no gain, dropped
   - Both combined: no gain over interactions alone
4. **Hyperparameter tuning** with `GridSearchCV` (3-fold). XGBoost won with `learning_rate=0.1, max_depth=3, n_estimators=100`.
5. **Two-stage pipeline**:
   - **Stage 1** predicts sleep latency, total sleep, deep sleep % and REM sleep % from pre-sleep features.
   - **Stage 2** predicts next-day fatigue from the pre-sleep features plus the Stage 1 predictions.

## Repository structure

```
├── notebooks/
│   └── sleep_debt_analysis.ipynb   # Full analysis: EDA, experiments, tuning, pipeline
├── src/
│   └── two_stage_pipeline.py       # Standalone script that reproduces the final pipeline
├── figures/                        # Plots exported from the notebook
├── data/
│   └── README.md                   # How to download the dataset
├── requirements.txt
└── README.md
```

## Getting started

```bash
git clone <this-repo-url>
cd <repo>
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Download the dataset into `data/` (see [data/README.md](data/README.md)), then do one of the following:

```bash
# Run the final pipeline end to end
python src/two_stage_pipeline.py --data data/bedtime_screentime_sleep_debt.csv

# Or explore the full analysis
jupyter notebook notebooks/sleep_debt_analysis.ipynb
```

> The notebook was first written in Google Colab. To run it there, upload the CSV and change the path in the loading cell back to `/content/bedtime_screentime_sleep_debt.csv`.

## Limitations

- Stage 2 is trained on Stage 1's predictions for the *training* rows. Those predictions are more accurate than Stage 1's predictions for unseen data, so Stage 2 may rely on them too heavily. Generating Stage 1 predictions out-of-fold (for example with `cross_val_predict`) would make the stacking more robust.
- Deep sleep % and REM % are hard to predict from pre-sleep behaviour (R² ≈ 0.13–0.35).
- The dataset is observational, so the findings are correlations, not causal effects.
