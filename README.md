# Day-Ahead Solar Energy Forecasting for Pakistani Cities

Rooftop solar is spreading fast in Pakistan, and anyone running a solar system (a household with batteries, a factory or the grid operator) needs to know **how much sunshine to expect tomorrow**. This project asks how well tomorrow's solar energy can be predicted **from past weather observations alone**, how this differs between six cities with very different climates, and **when and why the forecasts fail**.

## Research questions

1. How much better than simple rules ("tomorrow = today", "tomorrow = the usual for this date") can a machine-learning forecast be?
2. Do weather variables (clouds, humidity, pressure, temperature) help beyond the recent history of sunshine itself?
3. Does a physics-based normalisation, predicting the **clearness index** instead of raw solar energy, help?
4. How does forecastability differ between cities and seasons?
5. Where do the forecasts fail, and why?

## Data

Hourly weather from the [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) (ERA5 reanalysis, CC BY 4.0), downloaded automatically by `src/data.py`, for **2015–2024** and six cities:

| City | Climate | Mean daily solar energy (kWh/m²) |
|---|---|---|
| Karachi | coastal, monsoon | 5.45 |
| Multan | hot, dry plains | 5.03 |
| Quetta | dry, high altitude (1,700 m) | 5.95 |
| Lahore | plains, monsoon, winter fog/smog | 4.81 |
| Islamabad | foothills, monsoon | 4.74 |
| Peshawar | north-west, spring storms | 4.67 |

Hourly values are summed into one row per day: **global horizontal irradiation (GHI)**, the solar energy reaching 1 m² of flat ground in a day, plus daily summaries of cloud cover, humidity, dew point, temperature, pressure, wind and rain.

**Clearness index.** The sunlight that would arrive with no atmosphere (top-of-atmosphere radiation, *Ra*) depends only on latitude and date and can be computed exactly ([FAO-56](https://www.fao.org/4/x0490e/x0490e07.htm), eq. 21). The clearness index *Kt = GHI / Ra* removes this astronomical part and leaves only what the atmosphere does: about 0.75 on a clear day, close to 0 under thick cloud.

<p align="center"><img src="results/seasonal_clearness.png" width="560" alt="Seasonal clearness index"></p>

The monsoon (July–August) is the cloudiest period everywhere except Quetta, and it is strongest in Karachi. Quetta has the clearest skies all year.

## Method

- **Task:** at the end of day *t*, predict GHI of day *t+1* for each city. Inputs are only things known at that moment: today's and recent clearness index, today's weather summaries, tomorrow's top-of-atmosphere radiation and day of year, the climatological clearness for tomorrow's date, and the city.
- **Time-based split (no shuffling):** training on 2015–2022 (17,490 city-days), test on **2023–2024** (4,386 city-days). The model always predicts the future from the past, and the test years are used once.
- **Model selection:** expanding-window cross-validation on the training years: validate on 2020, 2021 and 2022, each time training only on earlier years.
- **Baselines:** *persistence* (tomorrow = today) and *climatology* (the average clearness for that date, from the training years only, times tomorrow's *Ra*).
- **ML grid:** 2 feature sets (history only / history + weather) × 2 targets (GHI directly / clearness index) × 2 models (Ridge regression / gradient boosting) = **8 configurations**.
- **Metrics:** RMSE and MAE in kWh/m²/day, and **skill** = how much the RMSE drops compared with a baseline (1 − RMSE_model / RMSE_baseline).

## Results

### Test set 2023–2024, all six cities

| Model | Features | Target | RMSE | MAE | Skill vs persistence | Skill vs climatology |
|---|---|---|---|---|---|---|
| **Gradient boosting** | **history + weather** | **clearness index** | **0.657** | **0.415** | **+20.2%** | **+15.7%** |
| Gradient boosting | history + weather | GHI | 0.670 | 0.425 | +18.6% | +14.1% |
| Ridge | history + weather | clearness index | 0.673 | 0.429 | +18.3% | +13.8% |
| Ridge | history + weather | GHI | 0.676 | 0.434 | +17.9% | +13.4% |
| Gradient boosting | history only | clearness index | 0.694 | 0.439 | +15.7% | +11.1% |
| Ridge | history only | clearness index | 0.696 | 0.434 | +15.4% | +10.7% |
| Ridge | history only | GHI | 0.698 | 0.437 | +15.2% | +10.5% |
| Gradient boosting | history only | GHI | 0.699 | 0.443 | +15.1% | +10.4% |
| Climatology | – | – | 0.780 | 0.493 | +5.2% | 0 |
| Persistence | – | – | 0.823 | 0.489 | 0 | −5.5% |

The best configuration was chosen by cross-validation before looking at the test set, and it is also the best on the test set. Its RMSE is about **13% of the mean daily solar energy** (4.96 kWh/m²). Full tables: [`results/RESULTS.md`](results/RESULTS.md).

### By city (best model)

| City | RMSE | RMSE as % of mean | Skill vs persistence | Skill vs climatology |
|---|---|---|---|---|
| Multan | 0.489 | 10.0% | +17.5% | +18.2% |
| Quetta | 0.637 | 10.8% | +20.3% | +18.0% |
| Karachi | 0.597 | 11.2% | +17.5% | +13.9% |
| Lahore | 0.645 | 13.9% | +21.3% | +15.1% |
| Islamabad | 0.768 | 16.8% | +21.0% | +13.8% |
| Peshawar | 0.764 | 17.2% | +21.0% | +16.5% |

<p align="center">
  <img src="results/skill_by_city.png" width="460" alt="Skill by city">
  <img src="results/feature_importance.png" width="380" alt="Feature importance">
</p>

### When and where the model fails

<p align="center"><img src="results/error_by_city_month.png" width="640" alt="Error by city and month"></p>
<p align="center"><img src="results/lahore_monsoon_2023.png" width="640" alt="Lahore monsoon 2023"></p>

## Findings

1. **Machine learning clearly beats the simple rules, but only by about a fifth.** The best model cuts the error of "tomorrow = today" by 20% and of the seasonal average by 16%. Without a numerical weather forecast as input, a model can only extrapolate from today, so a large part of tomorrow's weather stays unpredictable.
2. **Weather variables help, consistently.** Adding today's clouds, humidity, pressure and temperature to the sunshine history improved RMSE in **all three cross-validation years for both models** (by 0.04–0.05 for gradient boosting and about 0.02 for Ridge) and on the test set (0.694 → 0.657). Today's clearness index and cloud cover are by far the most useful inputs; pressure, dew point and the day's temperature range add a little.
3. **The physics-based clearness index helps a little.** Predicting *Kt* and multiplying by the known *Ra* was better than predicting GHI directly in 11 of 12 model/feature/year comparisons, but by at most 0.02 RMSE. Gradient boosting benefits most, because it no longer has to learn the seasonal cycle itself.
4. **The north is the hardest place to forecast.** Relative error is 10–11% in Multan, Quetta and Karachi but 17% in Islamabad and Peshawar. The error map shows two distinct failure seasons: **spring (February–May) in the north and in Quetta**, when western weather systems bring sudden cloud and storms, and the **monsoon (June–August) in Karachi and Lahore**. October–December is the easiest period almost everywhere.
5. **A few sudden drops cause a third of the error.** Days on which solar energy falls below 60% of the previous day are only **2.6% of test days (112 of 4,386) but cause 34% of the squared error**. On the worst days the previous day was clear (e.g. Quetta, 17 April 2024: 6.3 kWh/m² predicted, 2.1 measured), so nothing in the inputs warned of the change.
6. **The model hedges towards the average.** It is almost unbiased overall (+0.03 kWh/m²), but it **over-predicts very dark days by 1.5 kWh/m²** and **under-predicts clear days by about 0.2 kWh/m²**. This is visible in the Lahore plot: during clear spells in August 2023 the forecast stays below the actual values. Minimising squared error rewards cautious forecasts when the next day is uncertain.

## Limitations

- **ERA5 is a reanalysis, not a ground measurement.** It has a ~30 km grid and models clouds and aerosols imperfectly, especially local smog and dust. Results should be checked against ground stations.
- **No weather-forecast input.** Real day-ahead solar forecasts use numerical weather prediction. Here the goal was to measure how far observations alone can go; that is a baseline, not an operational system.
- **GHI is not panel output.** Real panels also depend on tilt, temperature and dust on the panels (soiling).
- **Two test years.** 2023–2024 may not represent every kind of year; for example, the 2022 floods fall in the training period.

## Next steps

- [ ] Add archived numerical weather forecasts (e.g. cloud and radiation forecasts for tomorrow) as inputs, and measure how much of the remaining error they remove.
- [ ] Validate against ground measurements, e.g. from the World Bank ESMAP solar measurement stations in Pakistan.
- [ ] Add aerosol and dust data, which matter in Pakistan's spring and in Lahore's winter smog.
- [ ] Convert GHI to expected panel output with a PV model (e.g. `pvlib`) and give **probabilistic** forecasts (ranges instead of one number), which suits the hedging problem in finding 6.

## How to run

```bash
pip install -r requirements.txt
python -m src.data           # downloads and caches the data (~1 minute)
python -m src.experiments    # cross-validation, test evaluation, tables and plots (~2-3 minutes on a CPU)
```

## Project structure

```
src/data.py          download hourly weather, daily aggregation, top-of-atmosphere radiation
src/features.py      day-ahead features, leakage-free climatology
src/experiments.py   baselines, 8-config grid, CV, test evaluation, error analysis, plots
results/             generated tables and figures
```

## Data credits

- Open-Meteo Historical Weather API, CC BY 4.0. https://open-meteo.com
- Hersbach, H. et al. (2020). The ERA5 global reanalysis. *Quarterly Journal of the Royal Meteorological Society*, 146, 1999–2049. https://doi.org/10.1002/qj.3803
- Allen, R. G. et al. (1998). *Crop evapotranspiration*, FAO Irrigation and Drainage Paper 56 (top-of-atmosphere radiation formula).

## Author

**Zukhruf Fatima**, BS Computer Science, COMSATS University Islamabad (Lahore Campus)
