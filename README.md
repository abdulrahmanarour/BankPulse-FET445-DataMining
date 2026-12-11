# BankPulse — Term Deposit Subscription Prediction (FET445)

**Course:** Veri Madenciliği (FET445), Fall 2026  
**Track:** Classification (`Sınıflandırma`)  
**Dataset:** Bank Marketing (`bank-additional-full.csv`) — UCI Machine Learning Repository (CC BY 4.0)

---

## 1. Project Overview
**BankPulse** investigates whether pre-call client demographics, past campaign history, and macroeconomic indicators can accurately predict whether a bank client will subscribe to a term deposit (`y = yes` vs. `no`) **before** placing a telemarketing call. To strictly prevent data leakage, the post-call `duration` attribute is excluded prior to modeling.

## 2. Team Members & Responsibilities
| Member Name | Student ID | Role & Contributions |
| :--- | :--- | :--- |
| **Abdul Rahman AROUR** | `22040301131` | Data Preparation & Pipeline (`§6`), Baseline, Logistic Regression & Random Forest (`§7`), Final Evaluation & Fairness Analysis (`§8–§9`). |
| **Ahmed Aboulila** | `22040301089` | Exploratory Data Analysis & Visualizations (`§4–§5`), k-Nearest Neighbors (k-NN) & Decision Tree (`§7`), Error Analysis (`§9.2`). |

## 3. Repository Structure
```text
BankPulse-FET445-DataMining/
├── README.md
├── requirements.txt
├── src/
│   └── data_loader.py
├── notebooks/
│   ├── AhmedAboulila_22040301089_BankPulse_FET445_1.ipynb
│   └── AbdulRahmanAROUR_22040301131_BankPulse_FET445_1.ipynb
├── figures/
└── reports/
    └── AbdulRahmanAROUR_22040301131_BankPulse_FET445_ProjectOutline.pdf
