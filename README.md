# 💻 Elecventory: Amazon Laptop Sales Prediction

A university data science final project. We cleaned a dataset of Amazon laptop listings,
trained a machine learning model to predict how many units a laptop will sell, and wrapped
it in a FastAPI web app with user accounts, AI insights and an auto-generated sales report.

## What's inside

| Path | What it does |
|---|---|
| `modelling.ipynb` | Business problem, data cleaning, EDA and model training (Random Forest, CatBoost) |
| `cleaned_data.csv` | The cleaned laptop dataset used for training |
| `sales_count_rf_pipeline.joblib` | The trained Random Forest pipeline |
| `ml_transforms.py` | Custom preprocessing steps used by the pipeline |
| `app/` | FastAPI web app: sign up / log in, AI insights, reports (Jinja2 templates) |
| `save_artifacts_to_mongo.py` | Uploads the model and data to MongoDB |
| `mongo_report.py` | Builds 4 stakeholder aggregations + charts as an HTML report from MongoDB |

## Run it

```bash
python -m venv venv && source venv/bin/activate
pip install -r app/requirements.txt pandas scikit-learn catboost matplotlib joblib

cp .env.example .env              # then edit .env with your own MongoDB URI
export $(grep -v '^#' .env | xargs)

uvicorn app.main:app --reload
```

Then open:
- http://127.0.0.1:8000/signup
- http://127.0.0.1:8000/login
- http://127.0.0.1:8000/ai-insights
- http://127.0.0.1:8000/report

You need a MongoDB database: a free [MongoDB Atlas](https://www.mongodb.com/atlas) cluster
or a local one (`mongodb://localhost:27017`).

## Tech stack

Python · pandas · scikit-learn · CatBoost · FastAPI · MongoDB · Jinja2 · Matplotlib

## Credits

- The exploratory Power BI dashboard we started from, *Amazon Laptop Sales Dashboard* by Kamali,
  is a separate project and isn't included here.
- Built as a team university project.

## License

[MIT](LICENSE)
