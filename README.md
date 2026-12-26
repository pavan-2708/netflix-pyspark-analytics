# Netflix Content Analytics, ETL Pipeline & ML Classifier (PySpark)

An end-to-end data engineering and machine learning project built in **PySpark** on **Google Colab** using the Kaggle `netflix_titles.csv` (`shivamb/netflix-shows`) dataset (**8,807 titles**).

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
- **Storage:** Apache Parquet partitioned by `type` (persisted to Google Drive)
- **Visualization:** Matplotlib, Pandas (used only on small aggregated outputs)
- **Environment:** Google Colab, KaggleHub

## Key Engineering Highlights
- **Robust CSV Ingestion:** Handled embedded commas, quotes, and multi-line text using `multiLine=true` and `escape='"'`, avoiding column-shift parsing errors across all 20 engineered columns.
- **Silver-Layer Feature Engineering:**
  - Standardized missing categoricals (`director`, `cast`, `country`, `rating`) to `"Unknown"` / `"Unrated"`.
  - Parsed string dates into `DateType` with regex validation (`added_date`, `added_year`, `added_month`).
  - Split mixed `duration` strings into numeric `duration_mins` (Movies) and `num_seasons` (TV Shows).
  - Engineered `years_to_netflix` (`added_year - release_year`) and parsed multi-valued fields into `ArrayType` (`genres`, `countries`).
- **Distributed Analytics & Spark SQL:** Used `explode()`, `pivot()`, `dense_rank()` Window Functions, and SQL `LAG()` CTEs to analyze catalog growth, regional production, genre rankings, and movie runtime trends.
- **Content-Based Recommender:** Built a TF-IDF + L2-normalized vector pipeline over metadata and descriptions to recommend top-N similar titles using cosine similarity.
- **Leak-Free Classification:** Trained a regularized `LogisticRegression` pipeline (`regParam=0.1`, 80/20 split, `seed=42`) to classify `Movie` vs. `TV Show` using **only `description` text** — intentionally excluding `duration`, `num_seasons`, and `listed_in` to prevent target leakage.
- **Gold-Layer Storage:** Saved the enriched dataset as Apache Parquet partitioned by `type` (`type=Movie/`, `type=TV Show/`) and verified partition pruning via `.explain()`.

## Results & Key Insights

### Dataset Composition (8,807 total titles)
| Content Type | Count | Share |
| --- | --- | --- |
| `Movie` | 6,131 | 69.6% |
| `TV Show` | 2,676 | 30.4% |

### Top 10 Content-Producing Countries
Exploding multi-country collaborations shows Netflix's catalog is led by:
1. **United States** (~3,700 titles)
2. **India** (>1,000 titles)
3. **United Kingdom**
4. **Canada**
5. **France**
6. **Japan**
7. **Spain**
8. **South Korea**
9. **Germany**
10. **Mexico**

### MLlib Classification Performance (Text-Only, Test Set = 1,699 titles)
| Metric | Score |
| --- | --- |
| `ROC-AUC` | **0.6943** |
| `Accuracy` | **0.7187** (+2.54 pp over 69.3% majority-class baseline) |
| `F1 Score` | **0.6972** |

**Confusion Matrix (`0 = Movie`, `1 = TV Show`):**

| Actual \ Predicted | Predicted `Movie` | Predicted `TV Show` |
| --- | --- | --- |
| **Actual `Movie` (1,178)** | 1,036 | 142 |
| **Actual `TV Show` (521)** | 336 | 185 |

- **`Movie`:** 87.9% recall / 75.5% precision
- **`TV Show`:** 35.5% recall / 56.6% precision
- **Takeaway:** Description text alone carries meaningful signal above the majority baseline, while the 69.6% / 30.4% class imbalance pulls predictions toward `Movie`. Adding class weights (`weightCol`) or dense embeddings (Word2Vec / transformer embeddings) is the clearest lever to lift `TV Show` recall.

## Visualizations
![Top 10 Content-Producing Countries](charts/top_countries.png)
![Titles Added per Year](charts/titles_per_year.png)
![Average Movie Duration by Decade](charts/movie_runtime_trend.png)

## How to Run
1. Open `netflix_pyspark_pipeline.ipynb` in Google Colab.
2. Load `netflix_titles.csv` via `kagglehub` (`shivamb/netflix-shows`).
3. Run cells sequentially (set `output_path` to `/content/netflix_gold_parquet` or your mounted Google Drive folder).
4. Review the analytics tables, recommender outputs, ML evaluation metrics, and saved Parquet partitions.

## Future Improvements
- Address class imbalance in PySpark MLlib with `weightCol` and tune `numFeatures` / `regParam` using `CrossValidator`.
- Add Director–Actor collaboration network analysis.
- Replace `HashingTF` with `CountVectorizer` or Word2Vec for richer similarity matching.
