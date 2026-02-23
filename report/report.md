# Local Used Car Price Estimator
## Machine Learning Project Report

**Module:** Machine Learning  
**Dataset Source:** ikman.lk (Sri Lanka's largest online classifieds platform)  
**Algorithm:** CatBoost Gradient Boosting Regressor  
**Explainability:** SHAP, Feature Importance, Partial Dependence Plots  

---

## 1. Problem Definition & Dataset Collection

### 1.1 Problem Description

The used car market in Sri Lanka is largely informal and lacks transparent pricing mechanisms. Buyers often overpay due to information asymmetry, and sellers struggle to competitively price their vehicles without reference data. This project addresses the problem of **estimating the fair market value of used cars** listed on ikman.lk, Sri Lanka's largest online classifieds platform.

An accurate price estimator benefits both buyers (to avoid overpaying) and sellers (to price competitively), and is directly applicable to the local Sri Lankan market where vehicle prices differ significantly from international benchmarks due to high import taxes and local demand dynamics.

### 1.2 Data Source

Data was collected by building a **custom web scraper** using Python (`requests` and `BeautifulSoup`) targeting the Cars category on ikman.lk. The scraping process involved two stages:

**Stage 1 – Listing Page Scrape (`src/scraper.py`):**  
The scraper iterated through approximately 100 listing pages, collecting the title, price, mileage, location, and detail page URL for each advertisement. Pages were accessed sequentially with random delays (1.5–3 seconds) between requests to avoid rate limiting. Multiple user-agent strings were rotated to reduce blocking. Incremental checkpoints were saved every 10 pages to prevent data loss. A total of **2,000 raw listings** were collected.

**Stage 2 – Detail Page Enrichment (`src/detail_scraper.py`):**  
Each listing URL was visited individually to extract structured specification fields: Brand, Model, Year of Manufacture, Condition, Transmission, Body type, Fuel type, Engine capacity, and Mileage. A resume mechanism tracked already-processed URLs to allow interrupted runs to continue. This yielded **2,000 enriched listings**.

**Ethical Considerations:**  
- Only publicly visible listing data was collected; no login was required and no personal user data (names, phone numbers, emails) was scraped.  
- Data was used solely for academic research purposes.  
- The scraper included polite rate-limiting to avoid overloading the target server.  
- No sensitive or personally identifiable information is stored in any dataset file.

### 1.3 Features and Target Variable

After preprocessing, the final dataset contains the following features:

| Feature | Type | Description |
|---------|------|-------------|
| `make_clean` | Categorical | Car manufacturer brand (e.g., Toyota, Honda, Audi) |
| `model_clean` | Categorical | Specific car model (e.g., Aqua, Fit, A1) |
| `year` | Numeric | Year of manufacture |
| `transmission` | Categorical | Manual or Automatic |
| `fuel` | Categorical | Petrol, Diesel, Hybrid, Electric |
| `engine` | Numeric | Engine displacement in cubic centimetres (cc) |
| `mileage` | Numeric | Odometer reading in kilometres |
| `location` | Categorical | District/city where the car is listed |

**Target Variable:** `price` — the listed selling price in Sri Lankan Rupees (Rs.)

### 1.4 Dataset Size

| Stage | Rows |
|-------|------|
| Raw scraped listings | 2,000 |
| After detail enrichment | 2,000 |
| After preprocessing (clean) | **1,687** |

The reduction from 2,000 to 1,687 rows resulted from removing records with missing price, make, or model values (mandatory fields), and rows where critical data could not be parsed.

### 1.5 Preprocessing (`src/preprocess.py`)

The following preprocessing steps were applied:

1. **Column Mapping:** Raw field names (e.g., `'Year of Manufacture'`, `'Fuel type'`) were mapped to standardised internal names (`year`, `fuel`).

2. **Price Cleaning:** Prices stored as strings (e.g., `"Rs. 5,300,000"`) were converted to integers by stripping non-numeric characters.

3. **Engine Capacity Cleaning:** Values such as `"1,000 cc"` were parsed with regex to extract numeric values (e.g., `1000`).

4. **Mileage Cleaning:** Values such as `"121,000 km"` were cleaned similarly to extract integers.

5. **Missing Value Handling:**
   - Categorical columns (`make_clean`, `model_clean`, `transmission`, `fuel`, `location`): filled with `'Unknown'`.
   - Numeric columns (`year`, `engine`, `mileage`): filled with the **column median** to minimise the influence of outliers.

6. **Row Dropping:** Rows missing the target (`price`) or mandatory identifiers (`make_clean`, `model_clean`) were dropped.

7. **No explicit label encoding or normalisation** was applied to categorical features, as CatBoost handles categorical variables natively.

---

## 2. Selection of a New Machine Learning Algorithm

### 2.1 Algorithm: CatBoost Gradient Boosting Regressor

**CatBoost** (Categorical Boosting) is a gradient boosting algorithm developed by Yandex (2017). It was chosen because it was **not covered in lectures** and is specifically designed to handle datasets with a high proportion of categorical features — which is exactly the nature of this dataset (5 out of 8 features are categorical).

### 2.2 Justification for Selection

| Criterion | Reason |
|-----------|--------|
| **Categorical feature support** | CatBoost natively handles categorical features without one-hot encoding or label encoding, using target-based statistics. With 5 categorical features (make, model, transmission, fuel, location), this is a major advantage. |
| **Ordered Boosting** | CatBoost uses a novel "ordered boosting" technique that builds each tree on a permuted subset of data to prevent target leakage during training — unavailable in standard GBDT. |
| **Symmetric trees** | Unlike standard gradient boosting (which builds oblivious/asymmetric trees), CatBoost uses balanced binary trees, enabling faster predictions at inference time. |
| **Built-in overfitting detection** | CatBoost supports early stopping on a validation set, automatically finding the optimal number of iterations. |
| **Robustness to outliers** | The MAE loss function was selected, which is less sensitive to the extreme price outliers present in this dataset (e.g., Rs. 595 million). |

### 2.3 Comparison with Standard Algorithms

| Algorithm | Categorical Handling | Overfitting Control | Interaction Modelling | Speed |
|-----------|---------------------|--------------------|-----------------------|-------|
| **Decision Tree** | Requires encoding | None (prone to overfitting) | Limited (single tree) | Fast |
| **Logistic Regression** | Requires encoding + dummy | L1/L2 regularisation | Linear only | Very fast |
| **k-NN** | Requires encoding | None | None (instance-based) | Slow at inference |
| **Random Forest** | Requires encoding | Ensemble averaging | Good | Moderate |
| **Standard GBDT (XGBoost)** | Requires encoding | Early stopping | Good | Moderate |
| **CatBoost** | **Native support** | **Ordered boosting + early stopping** | **Excellent** | **Fast** |

CatBoost was selected over XGBoost and LightGBM specifically because of its native categorical support, which removes the risk of information loss from manual encoding of high-cardinality features like `model_clean` (hundreds of unique values).

---

## 3. Model Training and Evaluation

### 3.1 Train / Validation / Test Split

The dataset of 1,687 records was split into three non-overlapping sets:

| Set | Size | Proportion | Purpose |
|-----|------|-----------|---------|
| Training | 1,180 | 70% | Model learning |
| Validation | 253 | 15% | Hyperparameter tuning & early stopping |
| Test | 254 | 15% | Final unbiased evaluation |

A fixed `random_seed=42` was used throughout for reproducibility. Stratification was not applied as this is a regression task.

### 3.2 Hyperparameter Choices

| Hyperparameter | Value | Justification |
|----------------|-------|---------------|
| `iterations` | 1000 (max) | Upper bound; early stopping determines actual count |
| `learning_rate` | 0.05 | Smaller step size → better generalisation than 0.1 |
| `depth` | 6 | Standard depth for tabular data; balances complexity and overfitting |
| `l2_leaf_reg` | 3 | L2 regularisation to penalise large leaf weights |
| `loss_function` | MAE | Robust to the price outliers in the dataset |
| `early_stopping_rounds` | 50 | Stop if no improvement on validation MAE for 50 rounds |
| `use_best_model` | True | Restore weights from the best validation iteration |

Training stopped at **iteration 299** (early stopping triggered), meaning the model converged well before the 1,000-iteration ceiling.

### 3.3 Performance Metrics

Four metrics were computed on both the validation and test sets:

| Metric | Formula | Sensitivity to Outliers | Interpretation |
|--------|---------|------------------------|----------------|
| **MAE** | Mean of \|actual − predicted\| | Low | Average absolute error in Rupees |
| **RMSE** | √(Mean of (actual − predicted)²) | High | Penalises large errors more |
| **MAPE** | Mean of \|(actual − predicted) / actual\| × 100 | Moderate | Percentage error; scale-independent |
| **R²** | 1 − SS_res / SS_tot | Moderate | Proportion of variance explained |

### 3.4 Results

| Metric | Validation Set | Test Set |
|--------|---------------|----------|
| MAE | Rs. 3,135,456 | Rs. 3,249,699 |
| RMSE | Rs. 7,543,453 | Rs. 7,563,312 |
| MAPE | 18.46% | **18.11%** |
| R² | 0.8940 | **0.9185** |

**Interpretation:**

- An **R² of 0.9185** on the test set indicates the model explains approximately 91.85% of the variance in used car prices — a strong result for real-world scraped data.
- The **MAPE of 18.11%** means the model's prediction deviates from the actual price by approximately 18% on average. For a used car market with highly subjective pricing, this is an acceptable margin.
- The **RMSE (Rs. 7.56M) is significantly larger than the MAE (Rs. 3.25M)**, confirming the presence of high-value outliers (luxury vehicles) that generate large individual errors. The MAE better represents typical prediction accuracy.
- Close validation and test metrics confirm the model has **generalised well** and has not overfitted.

*Refer to Figure 1 (Actual vs Predicted) and Figure 2 (Residual Distribution) in the appendix.*

---

## 4. Explainability & Interpretation

Four complementary explainability techniques were applied to fully understand the model's behaviour.

### 4.1 CatBoost Feature Importance

CatBoost computes a built-in feature importance score based on how much each feature contributes to reducing the loss function across all trees.

*Refer to Figure 3 (Feature Importance Plot) in the appendix.*

**Key findings:**
- `make_clean` and `model_clean` are the dominant predictors, reflecting the strong brand and model premium in the Sri Lankan car market (e.g., Toyota Prius commands significantly higher prices than comparable non-hybrid models).
- `year` is the third most important feature, consistent with depreciation — newer cars command higher prices.
- `engine` capacity also plays a role as larger-engine vehicles tend to be pricier.
- `mileage` has moderate importance, as higher mileage signals wear and reduces value.
- `transmission`, `fuel`, and `location` have the lowest individual importance, though they still contribute meaningful signal.

This ranking **aligns well with domain knowledge** of the Sri Lankan car market.

### 4.2 SHAP (SHapley Additive exPlanations) — Global Summary

SHAP values provide a game-theoretic approach to attributing each feature's contribution to individual predictions. The summary plot shows the distribution of SHAP values for all test samples.

*Refer to Figure 4 (SHAP Summary Beeswarm) and Figure 5 (SHAP Mean Bar Chart) in the appendix.*

**Key findings from SHAP summary:**
- `make_clean`: High positive SHAP values for premium brands (BMW, Audi, Mercedes) and high negative values for budget brands (TVS, Bajaj) confirm the model correctly learned brand premiums.
- `year`: Higher year values push predictions upward (newer = more expensive), a clear monotonic relationship.
- `mileage`: Higher mileage consistently produces negative SHAP values — the model correctly penalises high-mileage vehicles.
- `engine`: Larger engines increase predicted price, correctly capturing the premium on large-displacement vehicles.
- `fuel = Hybrid/Electric`: These fuel types push predictions higher, correctly capturing the hybrid premium present in the Sri Lankan market due to tax concessions.

### 4.3 SHAP Waterfall Plot — Individual Prediction

The waterfall plot (shown in the Streamlit application) provides a per-prediction explanation. For a specific test case (Audi A1, 2015, Diesel, 1000cc, 50,000km, Ampara, Automatic), the model predicted **Rs. 15,095,661**:

- `make_clean = Audi` contributed **+Rs. 8,048,439** (brand premium)
- `engine = 1000` contributed **−Rs. 6,200,574** (small engine penalty relative to average Audis)
- `model_clean = A1` contributed **−Rs. 3,609,293** (entry-level Audi model discount)
- `fuel = Diesel` added **+Rs. 2,977,994** (diesel premium)
- `year = 2015` reduced price by **−Rs. 2,614,382** (age depreciation)
- `mileage = 50,000` reduced by **−Rs. 1,763,221**
- `location = Ampara` reduced by **−Rs. 1,067,257** (non-Colombo discount)
- `transmission = Automatic` added **+Rs. 718,753**

All these adjustments are **consistent with real-world domain knowledge**.

### 4.4 Partial Dependence Plots (PDP)

PDPs show the marginal effect of a single numeric feature on predicted price, averaged across all other feature values.

*Refer to Figure 6 (Partial Dependence Plots) in the appendix.*

**Key findings:**
- **Year vs Price:** A strong upward trend from ~2000 to 2020 confirms the depreciation curve. There is a slight plateau for post-2022 vehicles, possibly reflecting market saturation of newer imports.
- **Mileage vs Price:** An approximately monotonically decreasing relationship — as mileage increases, predicted price drops, correctly modelling vehicle wear.
- **Engine vs Price:** Prices rise with engine capacity up to approximately 2,000cc, then plateau and slightly decrease (very high-cc engines may be older commercial vehicles with lower resale value).

All PDP trends align with expected domain knowledge, validating that the model has learned meaningful real-world relationships rather than fitting to noise.

---

## 5. Critical Discussion

### 5.1 Limitations of the Model

- **MAPE of ~18%**: While reasonable for this domain, the model's prediction can still deviate by hundreds of thousands of rupees on mid-range vehicles. For very high-value vehicles (Rs. 50M+), the absolute error can exceed Rs. 5M.
- **High RMSE relative to MAE**: The large gap (Rs. 7.56M vs Rs. 3.25M) indicates the model struggles significantly with luxury or rare vehicle outliers, which have limited representation in the training data.
- **No negotiation factor**: Listed prices are asking prices — actual transaction prices may differ by 5–20%. The model predicts listed price, not market clearing price.
- **Static model**: Car prices are affected by macroeconomic factors (fuel price changes, import duty revisions, exchange rates). The model does not incorporate temporal price trends and must be periodically retrained.
- **Missing features**: Condition (new/used), body type, and number of previous owners could significantly improve accuracy but were inconsistently available in the scraped data.

### 5.2 Data Quality Issues

- **Mileage = 0**: Many listings reported zero mileage (possibly omitted by the seller), which was filled with the median (30,000 km). This introduces noise for low-mileage genuine cases.
- **Price outliers**: Prices ranged from Rs. 550,000 to Rs. 595,000,000. The extreme upper end (exotic cars listed at Rs. 595M) inflates RMSE and is poorly represented in training data.
- **Year outliers**: Records with year = 1957 survived preprocessing, likely due to collector vehicles. These are edge cases that the model cannot price reliably.
- **Title parsing errors**: The initial make/model extraction from listing titles (before detail-page enrichment) was error-prone; however, detail-page enrichment largely corrected this.
- **Location granularity**: Location is at the district level (25 districts), which may mask intra-district price variation (e.g., Colombo 3 vs Colombo 15).

### 5.3 Risks of Bias and Unfairness

- **Geographic bias**: The dataset is dominated by listings from the Western Province (Colombo), which typically has higher car prices due to urban demand. Buyers in rural areas may receive inflated price estimates.
- **Brand bias**: Luxury brands (BMW, Audi, Mercedes) have fewer listings (lower sample size), making predictions for these brands less reliable despite the high SHAP importance of `make_clean`.
- **Recency bias**: The dataset reflects a snapshot of prices at the time of scraping (February 2026). Rapid market changes (e.g., post-import-restriction price spikes) would not be reflected.

### 5.4 Potential Real-World Impact and Ethical Considerations

- **Positive impact**: Democratises pricing information for ordinary buyers and sellers; can reduce exploitation of less-informed buyers.
- **Risk of misuse**: If used by dealers as a definitive price-setting tool, systematic biases could propagate into market pricing.
- **Transparency**: The SHAP explanations provided in the Streamlit app ensure the model is not a black box — users can see exactly why a particular price was estimated, which supports informed decision-making.
- **Data consent**: Only publicly listed advertisement data was collected. No user accounts, personal data, or private communications were accessed.

---

## 6. Report Quality & Technical Clarity

This report documents all stages of the machine learning pipeline — from raw data collection through model training to explainability and deployment. All source code is modular and reproducible:

| Script | Purpose |
|--------|---------|
| `src/scraper.py` | Scrapes listing pages from ikman.lk |
| `src/detail_scraper.py` | Enriches each listing with structured specs |
| `src/preprocess.py` | Cleans and normalises the enriched data |
| `src/train.py` | Trains CatBoost, evaluates, and generates all plots |
| `src/pipeline.py` | Single-command end-to-end pipeline runner |
| `notebooks/EDA.ipynb` | Exploratory Data Analysis (10 sections) |
| `app/main.py` | Streamlit web application |

The full pipeline can be reproduced with:
```bash
python src/pipeline.py
python -m streamlit run app/main.py
```

---

## 7. Bonus: Front-End Integration (Streamlit Application)

A fully functional **Streamlit web dashboard** was built and integrated with the trained CatBoost model. The application is accessible at `http://localhost:8501` when running locally.

**Features:**
- **Sidebar input form**: Users select car make/model (dynamically filtered), year, transmission, fuel type, location, mileage, and engine capacity.
- **Instant prediction**: Clicking "Estimate Price" returns the predicted market value in Sri Lankan Rupees.
- **SHAP Waterfall Explanation**: A per-prediction SHAP waterfall chart explains exactly which features pushed the price up or down and by how much, making the model fully transparent.
- **Model Insights tabs**: Four tabs display the feature importance chart, SHAP summary plot, actual vs predicted scatter, and partial dependence plots — giving users insight into overall model behaviour.

The application bridges the gap between a technical ML model and an end-user tool, making it practically usable by anyone without ML knowledge.

---

## Appendix: Figures

**Figure 1 – Actual vs Predicted Car Prices**  
*(src/plots/residual_plot.png)*

**Figure 2 – Residual Distribution**  
*(src/plots/residual_distribution.png)*

**Figure 3 – CatBoost Feature Importance**  
*(src/plots/feature_importance.png)*

**Figure 4 – SHAP Summary Beeswarm Plot**  
*(src/plots/shap_summary.png)*

**Figure 5 – SHAP Mean Absolute Value Bar Chart**  
*(src/plots/shap_bar.png)*

**Figure 6 – Partial Dependence Plots (Year, Mileage, Engine)**  
*(src/plots/partial_dependence.png)*

**Figure 7 – SHAP Waterfall Plot (Individual Prediction: Audi A1)**  
*(Sample prediction from Streamlit app)*
