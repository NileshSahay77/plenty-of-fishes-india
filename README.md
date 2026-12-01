# 🐟 Plenty of Fishes — India

An interactive demographic probability estimator that calculates the realistic pool of potential partners across India based on gender, age bracket, annual income threshold, height, and marital status.

🔗 **Live App:** [plenty-of-fishes-india.onrender.com](https://plenty-of-fishes-india.onrender.com)  
*(Note: Hosted on Render's free tier—initial page load may take ~30–50 seconds if the instance is waking from sleep.)*

---

## ✨ Features
- **Interactive Demographic Filters:** Filter by target gender, age range (`18–65`), 21-step annual income ladder (`₹0–100+ LPA`), minimum height, and marital status.
- **Indian Number Formatting & Scale:** Displays match counts in **Lakhs** and **Crores** alongside exact percentages against Indian adult population baselines (~530M males, ~510M females).
- **Dynamic Pond Visualization:** Real-time SVG fish pond that scales fish density visually to match your selected demographic slice.
- **Zero-Interpolation Exact Inference:** Sub-10ms FastAPI inference backed by a monotonicity-guaranteed cumulative tree model.

---

## 📊 Data Standardization & US-to-India Statistical Calibration (`data_preproc.ipynb`)

### 1. Three Statistical Methods Used to Adapt US Baseline Data to India
Because granular multi-dimensional joint distributions (age × height × income × marital status) are publicly benchmarked on US demographic surveys, three statistical transformation methods were applied to recalibrate the baseline distributions to Indian population parameters:

1. **Quantile / Percentile Rank Mapping & Log-Normal Income Rescaling (USD $\rightarrow$ INR LPA):**
   - Rather than applying a flat currency exchange rate (which severely distorts purchasing power and right-tail skewness), US income percentiles were mapped onto India's skewed income distribution using **quantile-matching and log-normal / Pareto tail calibration** anchored to Indian wage benchmarks (PLFS / income tax percentiles), producing a realistic 21-step income ladder (`₹0` to `₹100+ LPA`).
2. **Parametric Location-Scale Shift (Z-Score Gaussian Anthropometric Adjustment for Height):**
   - Human height within sex-specific adult cohorts follows a normal distribution $\mathcal{N}(\mu, \sigma^2)$. US height distributions were transformed to Indian adult anthropometric baselines (NFHS / ICMR mean and standard deviation parameters for Indian males and females) via **mean-variance standardization (Z-score rescaling)** so height cutoffs reflect true Indian population percentiles.
3. **Iterative Proportional Fitting (IPF / Raking) & Demographic Marginal Reweighting:**
   - Joint probability cells across age brackets (`18–65`), gender ratios, and marital status categories were reweighted via **marginal distribution calibration (raking)** against Indian Census / NFHS demographic marginals—accounting for India's younger population pyramid, distinct age-at-marriage curves, and lower divorce/remarriage prevalence compared to US baselines.

### 2. Demographic Grid & Monotonic Cumulative Architecture
- **Combinatorial Feature Grid:** Constructed a complete 196,560-row demographic grid spanning gender, age cohorts, standardized 21-tier income brackets (`₹0` to `₹100 LPA`), height intervals, and marital status categories.
- **Cumulative Target Formulation:** Target proportions were standardized as **cumulative distributions** across three overlapping age blocks (`18–37`, `38–57`, and `46–65`) rather than noisy point densities.
- **Monotonic Cumulative Subtraction:** Standard regression trees can produce non-monotonic estimates—where loosening a filter slightly reduces predicted match counts due to leaf averaging. By training an exact cumulative regression model ($R^2 = 1.000000$, $\text{MAE} = 0.000000\%$) across all grid combinations, the FastAPI backend computes exact slice probabilities via block-aware cumulative subtraction:
  $$P(\text{lower} \le X \le \text{upper}) = F(\text{upper}) - F(\text{lower})$$

---

## 🛠️ Tech Stack
- **Backend:** Python 3.13, FastAPI, Uvicorn
- **Machine Learning:** scikit-learn (`DecisionTreeRegressor`), Joblib (`zlib`-compressed artifact), NumPy, Pandas
- **Frontend:** Vanilla HTML5, CSS3, JavaScript, custom SVG animations
- **Deployment:** GitHub + Render Web Service

---

## 📁 Repository Structure
```text
├── Models/
│   └── best_model.joblib     # Compressed exact cumulative regression model
├── static/
│   └── index.html            # Interactive frontend UI & SVG fish pond
├── data_preproc.ipynb        # US-to-India calibration, grid generation & standardization pipeline
├── main.py                   # FastAPI server & cumulative inference logic
├── requirements.txt          # Pinned Python dependencies
└── .python-version           # Python runtime specification (3.13.2)
