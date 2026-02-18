# Customer Segmentation Using RFM Analysis and Machine Learning

1.Overview

This project performs customer segmentation using transaction data to identify distinct customer groups based on purchasing behavior. The segmentation is built using RFM (Recency, Frequency, Monetary) analysis combined with PCA dimensionality reduction and K-Means clustering.

The goal is to help businesses understand customer behavior and enable targeted marketing strategies, retention campaigns, and revenue optimization.

---

2.Problem Statement

Businesses often treat all customers the same, leading to inefficient marketing spend and missed revenue opportunities. This project identifies meaningful customer segments so companies can personalize strategies based on customer value and engagement.

---

3.Dataset

Online retail transaction dataset containing customer purchase history.

Key fields used:

* CustomerID
* InvoiceDate
* InvoiceNo
* Quantity
* UnitPrice

---

4.Project Pipeline

4.1 Data Cleaning

   * Removed missing Customer IDs
   * Filtered invalid transactions
   * Converted date formats

4.2 Feature Engineering

   * Created RFM metrics
   * Calculated total transaction value

4.3 Feature Scaling

   * Standardized features for clustering

4.4 Dimensionality Reduction

   * Applied PCA retaining 95% variance

4.5 Clustering

   * Used K-Means algorithm
   * Determined optimal clusters using Elbow Method and Silhouette Score

4.6 Cluster Analysis

   * Identified customer behavior patterns
   * Generated business insights



5. Results

* Optimal clusters identified using Silhouette Score
* PCA reduced dimensionality while preserving variance
* Clear separation of customer behavior groups
* Identified high-value, regular, and dormant customer segments


6.Customer Segments Interpretation

High Value Customers
Low recency, high frequency, high monetary value. These customers contribute the most revenue.
Business Action: Loyalty rewards, premium offers, personalized engagement.

Regular Customers
Moderate recency and frequency with steady spending.
Business Action: Upsell and cross-sell campaigns.

Dormant Customers
High recency and low engagement. These customers have not purchased recently.
Business Action: Re-engagement campaigns and targeted promotions.

New / Low Value Customers
Low frequency and spending.
Business Action: Onboarding incentives and targeted marketing.



7.Visualizations

7.1 Elbow Method

7.2 Cluster Heatmap

7.3 Silhouette Scores

7.4 Business Impact

Customer segmentation enables:

* Targeted marketing campaigns
* Improved customer retention
* Better allocation of marketing budget
* Personalized customer experience
* Increased revenue through focused strategies



8. Tech Stack

* Python
* Pandas
* NumPy
* Scikit-learn
* Matplotlib
* Seaborn


9. How To Run

Clone repository:

```
git clone https://github.com/Madhan-Kdev/customer-segmentation-ml.git
cd customer-segmentation-ml
```

Install dependencies:

```
pip install -r requirements.txt
```

Run the project:

```
python customer_segmentation.py
```

---

10. Project Structure

```
customer-segmentation-ml/
│
├── data/
│   ├── transactions.csv
│   ├── rfm_clusters.csv
│   └── cluster_summary.csv
│
├── images/
│   ├── elbow.png
│   ├── pca_clusters.png
│   ├── heatmap.png
│   └── silhouette.png
│
├── customer_segmentation.py
├── requirements.txt
└── README.md
```

---

11. Future Improvements

* Add churn prediction model
* Predict customer lifetime value
* Build interactive dashboard
* Compare clustering algorithms
* Deploy model as API

---

Author

Madhan-Kdev

---

License

This project is for educational and portfolio purposes.
