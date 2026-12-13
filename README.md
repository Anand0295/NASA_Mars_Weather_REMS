# NASA Mars Curiosity REMS Weather Analyzer

## About Dataset

This project analyzes 4,745 Martian sols of meteorological telemetry collected by the Rover Environmental Monitoring Station (REMS) aboard NASA's Curiosity rover in Gale Crater, retrieved directly from the official NASA Mars Weather RSS JSON feed (`https://mars.nasa.gov/rss/api/?feed=weather&category=msl&feedtype=json`). Because this feed is published for public outreach, the full calibrated scientific REMS archive is hosted separately at NASA's Planetary Data System ([PDS Atmospheres Node](https://pds-atmospheres.nmsu.edu/data_and_services/atmospheres_data/MARS/curiosity/rems.html)).

**Cleaning Log:** Starting from 4,745 sols, all `"--"` sentinel strings were coerced to `NaN`. Three columns (`abs_humidity`, `wind_speed`, and `wind_direction`) were 100% missing (`4,745 / 4,745` `"--"` entries) and dropped. Core telemetry had minor sensor dropouts (`min_temp`: 28 missing, `max_temp`: 28 missing, `pressure`: 27 missing, `min_gts_temp`/`max_gts_temp`: 29 missing). To catch isolated sensor glitches (such as sudden `-100°C` drops surrounded by `-70°C` neighbors) without deleting points by eye, we applied a centered 15-sol rolling median filter (`abs(min_temp - rolling_median) > 15°C`), removing flagged anomalies before modeling.

The pressure record reveals Mars's global seasonal cycle: atmospheric pressure rises and falls by roughly 200 Pa every Martian year as carbon dioxide freezes onto and sublimates off the polar ice caps, superimposed on a gradual baseline pressure decrease as Curiosity climbs Mount Sharp inside Gale Crater. Using `StandardScaler`, `OneHotEncoder`, seasonal orbital harmonics (`ls_sin`, `ls_cos`, `ls_sin2`, `ls_cos2`), and chronological time-series splitting (`shuffle=False`), we benchmark Linear Regression (unregularized and with Ridge L2 / Lasso L1 regularization) against tree ensembles, KNN, SVR, XGBoost, and a PyTorch LSTM, exporting only the best generalized model to `mars_weather_model.pkl` alongside `cleaned_mars_weather.csv`.

## Dataset Features

- **sol:** Martian solar day since Curiosity landing (~24h 40m per sol).
- **terrestrial_date:** Corresponding Earth observation date (`YYYY-MM-DD`).
- **ls:** Solar longitude (`0°` to `360°`), measuring Mars's orbital position and season.
- **ls_sin, ls_cos, ls_sin2, ls_cos2:** First- and second-order seasonal orbital harmonics.
- **min_temp / max_temp:** Daily minimum and maximum air temperatures (°C).
- **temp_range:** Daily air temperature swing (`max_temp - min_temp`, °C).
- **min_gts_temp / max_gts_temp:** Daily minimum and maximum ground temperatures (°C).
- **season:** Martian meteorological month (`Month 1` through `Month 12`).
- **atmo_opacity:** Atmospheric sky opacity classification (categorical).
- **local_uv_irradiance_index:** UV irradiance tier (categorical).
- **pressure:** Target daily atmospheric pressure at Gale Crater in Pascals (Pa).

## Potential Applications

- Modeling seasonal Martian atmospheric pressure cycles and elevation-driven trends across rover traverses.
- Automated anomaly detection for spacecraft environmental sensor glitches using rolling median filters.
- Forecasting daily Gale Crater atmospheric pressure from seasonal orbital harmonics and temperature readings.

## Learning Objectives

- Clean real, messy telemetry containing stringified numbers, `"--"` sentinels, empty sensor channels, and isolated sensor glitches.
- Preserve chronological integrity (`shuffle=False` and `TimeSeriesSplit`) when evaluating weather forecasting models.
- Compare Ridge/Lasso regularization against nonlinear ML and LSTM models using $R^2$, MSE, MAE, and train-test generalization gaps.

## Dataset Characteristics

- **Source:** Official NASA Mars Science Laboratory (Curiosity) REMS Weather Feed (`https://mars.nasa.gov/rss/api/?feed=weather&category=msl&feedtype=json`).
- **Records:** 4,745 raw sols cleaned into `cleaned_mars_weather.csv`.
- **Format:** Tabular time-series CSV with numeric meteorological readings and categorical atmospheric labels.
- **Domain:** Planetary meteorology and Mars atmospheric science.

This project pairs reproducible notebook-first cleaning and model selection in `EDA.ipynb` with an interactive dashboard in `app.py`.

## Live App

Explore the deployed interactive dashboard on Streamlit Community Cloud: https://nasamarsweatherrems-d8pg7ggmxtrdv5b7qhamgx.streamlit.app/
