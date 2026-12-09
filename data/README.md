# Data

The dataset is not committed to this repository. Download it from Kaggle:

**[Sleep Debt and Screen Time: Late-Night Phone Habits](https://www.kaggle.com/datasets/samartalwar/sleep-debt-and-screen-time-late-night-phone-habits)**

Place the CSV here as:

```
data/bedtime_screentime_sleep_debt.csv
```

Or with the Kaggle CLI:

```bash
kaggle datasets download -d samartalwar/sleep-debt-and-screen-time-late-night-phone-habits -p data --unzip
```

The file has 8,500 rows and 18 columns: demographics (age, gender, occupation, chronotype), bedtime habits (phone minutes, primary app, screen brightness, blue-light filter, caffeine after 5 PM, physical activity), sleep metrics (latency, total hours, deep %, REM %), and outcomes (alarm snoozes, next-day fatigue score, sleep-debt category).
