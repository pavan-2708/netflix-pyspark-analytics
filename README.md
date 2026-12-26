# Netflix Content Analytics, ETL Pipeline & ML Recommender (PySpark)

An end-to-end data engineering and machine learning project built in **PySpark** on **Google Colab** using the Kaggle `netflix_titles.csv` (`shivamb/netflix-shows`) dataset.

## Architecture

```mermaid
flowchart LR
    A["Raw CSV (netflix_titles.csv)"] --> B["Safe CSV Ingestion (multiLine & escape)"]
    B --> C["Silver Layer (Clean, Typed & Array Features)"]
    C --> D["Analytics & Spark SQL (explode & Window Functions)"]
    C --> E["PySpark MLlib (TF-IDF Recommender & Classifier)"]
    C --> F["Gold Layer (Partitioned Parquet by type)"]
```

## Tech Stack
- **Compute / ETL:** PySpark, Spark SQL, DataFrame API, Window Functions
- **Machine Learning:** PySpark MLlib (`Pipeline`, `RegexTokenizer`, `StopWordsRemover`, `HashingTF`, `IDF`, `Normalizer`, `LogisticRegression`)
- **Storage:** Partitioned Apache Parquet (Google Drive)
- **Visualization:** Matplotlib, Pandas (for small aggregated outputs only)
- **Environment:** Google Colab, KaggleHub

## Key Engineering Highlights
- **Robust CSV Ingestion:** Handled embedded commas, quotes, and multi-line fields using `multiLine=true` and `escape='"'` plus a single-pass null audit across all 12 columns.
- **Data Cleaning & Feature Engineering:** Parsed string dates into `DateType` with regex validation (`added_date`, `added_year`, `added_month`), separated mixed `duration` strings into numeric `duration_mins` and `num_seasons`, computed `years_to_netflix`, and converted multi-valued columns (`country`, `listed_in`) into `ArrayType`.
- **Distributed Analytics & Spark SQL:** Used `explode()`, `pivot()`, `dense_rank()` Window Functions, and SQL `LAG()` CTEs to analyze Movie vs. TV Show growth, top content-producing countries, genre rankings per type, and runtime trends by decade.
- **Content-Based Recommender:** Built a TF-IDF + L2-normalized vector pipeline over title, genres, director, cast, and description to retrieve top-N similar titles via cosine similarity.
- **Leak-Free Classification:** Trained a regularized `LogisticRegression` pipeline to predict `Movie` vs. `TV Show` using **only** `description` text — intentionally excluding `duration`, `num_seasons`, and `listed_in` to prevent target leakage.
- **Gold Layer Storage:** Persisted cleaned data as Apache Parquet partitioned by `type` and verified partition pruning using `.explain()`.

## Results Summary
| Metric / Insight | Value |
| --- | --- |
| Total records processed | `<TOTAL_ROWS>` |
| Top content-producing country | `<TOP_COUNTRY>` |
| Top Movie / TV Show genres | `<TOP_MOVIE_GENRE>` / `<TOP_TV_GENRE>` |
| Classifier `ROC-AUC` | `<ROC_AUC>` |
| Classifier `Accuracy` | `<ACCURACY>` |
| Classifier `F1 Score` | `<F1_SCORE>` |

## Visualizations
![Titles Added per Year](charts/titles_per_year.png)
![Top 10 Countries](charts/top_countries.png)
![Average Movie Duration by Decade](charts/movie_runtime_trend.png)

## How to Run
1. Open `netflix_pyspark_pipeline.ipynb` in Google Colab.
2. Download the dataset via `kagglehub` (`shivamb/netflix-shows`).
3. Run cells sequentially (update `output_path` to `/content/netflix_gold_parquet` or your mounted Google Drive path).
4. Review the Spark SQL tables, recommender outputs, ML evaluation metrics, and saved Parquet partitions (`type=Movie/`, `type=TV Show/`).

## Future Improvements
- Add Director–Actor collaboration network analysis.
- Replace `HashingTF` with `CountVectorizer` / Word2Vec for improved recommendation interpretability.
- Track ML experiments and visualize KPIs in an interactive dashboard (Plotly / Power BI / Looker Studio).
