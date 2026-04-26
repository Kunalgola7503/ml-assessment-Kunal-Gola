# B1. Problem Formulation

## (a) Machine Learning Problem Formulation

This problem can be formulated as a **supervised regression problem**.

- **Target Variable:**  
  `items_sold` — the number of items sold in a store during a given month.

- **Candidate Input Features:**  
  - Store characteristics: `store_id`, `store_size`, `location_type`  
  - Promotion details: `promotion_type`  
  - Temporal features: `month`, `day_of_week`, `is_weekend`, `is_festival`, `is_month_end`  
  - Market conditions: `competition_density`  
  - Customer activity: `footfall` (if available)

- **Type of ML Problem:**  
  This is a **regression problem** because the target variable (`items_sold`) is continuous and numerical.

- **Justification:**  
  The objective is to predict the quantity of items sold under different conditions and promotions. Since the output is not categorical but a numeric value, regression is the appropriate choice. This allows the business to estimate expected sales under different promotion strategies.

---

## (b) Why Use Items Sold Instead of Revenue

Using **items sold (sales volume)** is more reliable than total revenue for this problem because:

- Revenue can be influenced by **price variations**, discounts, or product mix, which may distort the actual effectiveness of a promotion.
- Promotions like **BOGO or discounts** may reduce revenue per item but increase the number of items sold.
- The goal of the campaign is to **maximize customer engagement and product movement**, which is better captured by volume rather than revenue.

### Broader Principle

This illustrates an important principle in machine learning:

> **The target variable should directly reflect the business objective, not a proxy that may introduce bias.**

Choosing the wrong target can lead to misleading conclusions. In this case, revenue may understate the success of promotions designed to increase volume.

---

## (c) Alternative Modelling Strategy

Instead of using a single global model across all 50 stores, a better approach would be:

### **Segmented or Cluster-Based Modelling**

- Group stores based on similar characteristics such as:
  - Location type (urban, semi-urban, rural)
  - Store size
  - Customer behavior patterns

- Train **separate models for each segment** or include segment-based features in the model.

### Justification

- Different store types respond differently to promotions. For example:
  - Urban stores may respond better to loyalty-based promotions
  - Rural stores may respond better to price discounts
- A single global model may **average out these differences**, reducing prediction accuracy.
- Segment-specific models capture **localized patterns**, leading to better decision-making and more effective promotion strategies.

This approach improves both model performance and business relevance.

# B2. Data and EDA Strategy

## (a) Data Joining and Dataset Design

The data is spread across four tables:
- **Transactions** (sales records)
- **Store Attributes** (store size, location, etc.)
- **Promotion Details** (type of promotion applied)
- **Calendar** (weekend and festival indicators)

### Joining Strategy

- Start with the **transactions table** as the base.
- Join **store attributes** using `store_id`.
- Join **promotion details** using `promotion_id` or promotion-related keys.
- Join **calendar data** using `transaction_date`.

All joins should be performed using **left joins** to retain all transaction records.

### Grain of Final Dataset

- The final dataset should have **one row per store per day (or per transaction_date)**.

### Aggregations

Before modelling, aggregate transaction-level data to the chosen grain:
- Total `items_sold` per store per day (target variable)
- Average or total `basket_size`
- Count of transactions (proxy for footfall)
- Ensure promotion type is consistent per store-date (or take the dominant promotion)

This ensures consistency and avoids duplicate or overly granular data.

---

## (b) Exploratory Data Analysis (EDA)

Before modelling, the following analyses should be performed:

### 1. Promotion Type vs Items Sold
- **Chart:** Bar plot or box plot  
- **Purpose:** Compare sales across different promotion types  
- **Insight:** Identify which promotions generally perform better  
- **Impact:** Helps in feature importance and model expectations

---

### 2. Location Type / Store Size vs Sales
- **Chart:** Box plot or grouped bar chart  
- **Purpose:** Understand how store characteristics affect sales  
- **Insight:** Urban vs rural differences, large vs small store behavior  
- **Impact:** Suggests need for interaction features or segmentation

---

### 3. Time-Based Trends
- **Chart:** Line plot of sales over time (monthly/weekly trends)  
- **Purpose:** Identify seasonality, trends, and spikes (festivals, weekends)  
- **Insight:** Detect patterns like higher sales on weekends or festivals  
- **Impact:** Justifies creation of temporal features (month, weekend, etc.)

---

### 4. Correlation Heatmap
- **Chart:** Correlation matrix heatmap  
- **Purpose:** Identify relationships between numerical features  
- **Insight:** Detect multicollinearity or strong predictors  
- **Impact:** Helps in feature selection and avoiding redundant variables

---

### 5. Distribution of Target Variable (Items Sold)
- **Chart:** Histogram or KDE plot  
- **Purpose:** Understand distribution (skewness, outliers)  
- **Insight:** Check if transformation (e.g., log) is needed  
- **Impact:** Improves model performance and stability

---

## (c) Handling Promotion Imbalance

Since **80% of transactions occur without any promotion**, the dataset is highly imbalanced.

### Potential Issues

- The model may become biased toward **no-promotion scenarios**
- It may **underestimate the true impact of promotions**
- Poor learning of patterns for minority promotion types

### Mitigation Strategies

- **Resampling techniques:**  
  Oversample promotion cases or undersample non-promotion cases

- **Feature engineering:**  
  Add a binary feature `has_promotion` to explicitly highlight promotion presence

- **Stratified analysis:**  
  Ensure evaluation considers both promotion and non-promotion cases

- **Model weighting:**  
  Assign higher importance to promotion instances during training

These steps ensure the model properly learns the effect of promotions instead of being dominated by the majority class.

# B3. Model Evaluation and Deployment

## (a) Train-Test Split and Evaluation Metrics

### Train-Test Split Strategy

Given monthly store-level data over three years, a **temporal (time-based) split** should be used:

- Use the **first ~80% of time (e.g., first 2.5 years)** as the training set  
- Use the **most recent ~20% (last 6–8 months)** as the test set  

This ensures the model is trained on past data and evaluated on future data.

### Why Random Split is Inappropriate

- Time-ordered data has **temporal dependencies**
- A random split would mix past and future observations, causing **data leakage**
- The model could indirectly learn from future patterns, leading to overly optimistic performance

A temporal split better reflects **real-world deployment**, where predictions are made on unseen future data.

---

### Evaluation Metrics

Since this is a regression problem, the following metrics should be used:

- **RMSE (Root Mean Squared Error):**  
  Measures the average magnitude of error, penalizing large errors more heavily.  
  → Important because large prediction errors (e.g., overestimating demand) can lead to inventory issues.

- **MAE (Mean Absolute Error):**  
  Measures the average absolute error.  
  → Easier to interpret and gives a clear idea of average prediction deviation.

### Interpretation in Business Context

- Lower RMSE and MAE indicate better prediction accuracy
- MAE tells the business: *“On average, we are off by X items per store per month”*
- RMSE highlights whether there are **large mistakes**, which are costly in operations

---

## (b) Explaining Different Recommendations Using Feature Importance

The model recommends different promotions for the same store in different months because:

- The model considers **contextual features** such as:
  - Month (seasonality)
  - Festival indicators
  - Day of week patterns
  - Promotion effectiveness history

### Investigation Approach

- Use **feature importance from the Random Forest model** to identify key drivers
- Analyze how features like `month`, `is_festival`, or `is_weekend` influence predictions
- Compare feature values for:
  - December → likely festival season, higher demand
  - March → normal or lower demand period

### Communication to Marketing Team

Explain in simple terms:

- In **December**, high demand (due to festivals/seasonality) makes **Loyalty Points Bonus** more effective for maximizing engagement and repeat purchases
- In **March**, demand is lower, so **Flat Discount** is more effective to attract price-sensitive customers

This shows that:
> **The model adapts recommendations based on time, customer behavior, and expected demand patterns**

---

## (c) Deployment and Monitoring Strategy

### Model Saving

- Save the trained pipeline (preprocessing + model) using:
  - `joblib` or `pickle`
- This ensures the exact same transformations and model are reused

---

### Monthly Prediction Workflow

1. Collect new monthly data for all 50 stores
2. Apply the same preprocessing pipeline (no retraining)
3. Generate predictions for `items_sold` under different promotion scenarios
4. Select the promotion with the highest predicted sales for each store

---

### Automation

- Schedule the process (e.g., monthly batch job)
- Automatically generate recommendations for all stores at the start of each month

---

### Monitoring and Retraining

To ensure model reliability:

- **Track prediction performance** over time (compare predicted vs actual sales)
- Monitor key metrics like RMSE and MAE
- Watch for **data drift**, such as:
  - Changes in customer behavior
  - New promotion types
  - Seasonal shifts

### Retraining Trigger

- If performance degrades beyond a threshold (e.g., RMSE increases significantly)
- Retrain the model using updated data

---

### Summary

This deployment strategy ensures:
- Consistent predictions using the trained pipeline
- Scalable recommendations across all stores
- Continuous monitoring to maintain model accuracy over time