# Social Media and Digital Marketing Analytics

Postgraduate capstone project 06. It analyses 10,000 social media posts (2024 to 2025) and provides a dashboard and forecasting app.

**Main results**
- Ad spend shows no link with reach (correlation -0.002).
- Differences between platforms, content types and campaigns are no larger than chance.
- Once reach is known, a simple model explains about 70% of the variation in engagements.
- Monthly engagement totals for 2025 were forecast with an average error of 6.1%.

The data's statistical pattern is consistent with simulated data, so confirm the findings on live data before acting on them.

![Dashboard](screenshots/1_what_happened.png)

## What is in this repository

| File | Purpose |
|---|---|
| `Capstone06_Social_Media_Analytics.ipynb` | Full analysis with code and results |
| `app.py` | Streamlit dashboard and forecasting app |
| `Run_Dashboard_in_Colab.ipynb` | Opens the dashboard from Colab, with nothing to install |
| `model_utils.py`, `model.json` | Shared code and the final model |
| `data/06_social_media_analytics.csv` | Dataset |
| `requirements.txt` | Packages for the dashboard |
| `requirements-notebook.txt` | Packages for the notebook and the dashboard |
| `figures/`, `screenshots/`, `results.json` | Charts, app images and headline results |

If the dataset is not in the `data` folder, the notebook (in Colab) and the dashboard ask you to upload it.

## Run the analysis in Google Colab
1. In Colab, choose **File > Open notebook > GitHub** and paste this repository's address.
2. Open `Capstone06_Social_Media_Analytics.ipynb` and choose **Runtime > Run all**.
3. When asked, choose `06_social_media_analytics.csv`. You can download it from the `data` folder here.

## Open the dashboard in Google Colab
Open `Run_Dashboard_in_Colab.ipynb` the same way, paste this repository's address in the **REPO** box and run the cell.

## Run on your own computer
Install Python 3.10 or later. On this page choose **Code > Download ZIP**, unzip it, open a terminal in the folder and run:

```
python -m pip install -r requirements-notebook.txt
python -m streamlit run app.py
```

For the analysis, run `python -m jupyter notebook` and open the analysis notebook.

## Publish the dashboard at a permanent address
Sign in to https://share.streamlit.io with GitHub, choose **Create app**, select this repository, set the main file to `app.py` and deploy.
