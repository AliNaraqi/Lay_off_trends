# Layoff trends — AI workforce transformation

This is my project for exploring AI workforce / layoff panel data in `ai_workforce_transformation.csv`. 
I walk through data checks, exploratory plots, summaries by industry and macro labels, layoffs over time (including a chunked pass over the full ~1M rows so I do not have to load everything into memory), and a scikit-learn pipeline where I predict `layoff_risk_score` from macro, HR, and categorical fields. I deliberately leave `company` out of the model features so I do not blow up memory with a massive one-hot space.

Project folder:

Repo

| Path | What I use it for |
|------|-------------------|
| `work.ipynb` | My main narrative: EDA, figures, tables, model, exports |
| `layoff_trends/config.py` | Paths, default sample size, feature lists |
| `layoff_trends/io.py` | Reading a sample and chunked full-file aggregates by year |
| `layoff_trends/features.py` | Building X/y, temporal train/test split, model pipeline |
| `outputs/` | Where I save plots, CSVs, `model_layoff_risk.joblib`, and `metrics.json` after I run the notebook |
| `requirements.txt` | Dependencies I rely on |
| `pyproject.toml` | Optional editable install (`pip install -e .`) |


