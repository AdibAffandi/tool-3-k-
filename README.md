# ⚡ Energy Baseline M&V Web Tool

> **Final Year Project (FYP)** by Adib Affandi  
> A web-based Measurement & Verification (M&V) tool compliant with **IPMVP Option C** using **Multiple Linear Regression (MLR)** for energy baseline analysis and savings verification.

---

## 📸 Preview

### 🔐 Login Screen
- Beautiful split-layout design with animated system ticker
- Role-based access (Admin / Staff)
- Live system metrics dashboard

### ⚡ Main Dashboard
- Hero banner with gradient styling
- Step-by-step progress wizard
- Interactive quick savings estimator
- Professional data visualization

---

## 🚀 Features

| Feature | Description |
|---------|-------------|
| **🔐 Role-Based Login** | Admin (full access) and Staff (reporting only) with secure credential system |
| **📤 Baseline Setup** | Upload CSV, select variables, train MLR model with one click |
| **🤖 MLR Analysis** | Full Multiple Linear Regression with R², standard error, residuals, and confidence intervals |
| **💾 Server Persistence** | Models saved to disk via pickle — survive page refreshes and work across devices |
| **📊 Reporting Analysis** | Upload reporting data, calculate savings, visualize baseline vs actual |
| **📈 Rich Visualizations** | 4 chart types: Model Fit, Residuals, Savings Breakdown, Cumulative Trend |
| **🎲 Demo Data Generator** | Built-in demo data for testing and presentations |
| **🧮 Quick Estimator** | Sidebar widget for instant savings estimation |
| **📥 Export Results** | Download CSV files for baseline, reporting, and results |
| **📱 Responsive Design** | Clean, modern UI with custom CSS styling |

---

## 🛠️ Tech Stack

- **Frontend**: Streamlit
- **Data Processing**: Pandas, NumPy
- **Machine Learning**: Scikit-learn (LinearRegression)
- **Statistics**: SciPy
- **Visualization**: Matplotlib
- **Storage**: Pickle (server-side model persistence)

---

## 📋 Prerequisites

- Python 3.8 or higher
- pip (Python package manager)
- Git (for GitHub deployment)

---

## ⚙️ Installation & Local Setup

### Step 1: Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/energy-baseline-mv-tool.git
cd energy-baseline-mv-tool
```

### Step 2: Create Virtual Environment (Recommended)
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Run the Application
```bash
streamlit run app.py
```

The app will open automatically in your browser at `http://localhost:8501`

---

## 👤 Demo Credentials

| Role | Username | Password | Access |
|------|----------|----------|--------|
| **Admin** | `adib` | `admin123` | Full access: baseline setup, model training, reporting |
| **Staff** | `staff` | `user123` | Limited access: reporting and savings analysis only |

---

## 📁 Project Structure

```
energy-baseline-mv-tool/
│
├── app.py                 # Main Streamlit application
├── requirements.txt       # Python dependencies
├── .gitignore            # Git ignore rules
├── saved_baseline.pkl    # Auto-generated: trained model storage
└── README.md             # This file
```

---

## 📊 How to Use

### For Admin (Baseline Setup)
1. Login with Admin credentials
2. Upload your baseline CSV file (or generate demo data)
3. Select the **Energy Consumption column (Y)**
4. Select **Independent Variables (X)** — e.g., Temperature, Operating Hours, Occupancy
5. Click **"Run MLR Baseline Analysis"**
6. Review model equation, R² score, and charts
7. The model is automatically saved to the server

### For Staff (Savings Analysis)
1. Login with Staff credentials
2. Wait for Admin to train and save a baseline model (or use demo data)
3. Upload your reporting period CSV file
4. Select the **Actual Energy Consumption column**
5. Click **"Calculate Energy Savings"**
6. View total savings, charts, and download detailed results

---

## 🎯 IPMVP Option C Methodology

This tool follows the **International Performance Measurement and Verification Protocol (IPMVP) Option C**: **Whole Building Measurement**.

**Workflow:**
1. **Baseline Period**: Collect pre-retrofit energy data and variables
2. **MLR Model**: Create regression model: `Energy = f(Temperature, Hours, Occupancy, ...)`
3. **Reporting Period**: Collect post-retrofit data
4. **Adjusted Baseline**: Apply baseline model to reporting period conditions
5. **Savings**: `Savings = Adjusted Baseline − Actual Consumption`

---

## 🚀 Deploy to Streamlit Cloud (Free Hosting)

The easiest way to share your FYP with examiners:

1. Push your code to GitHub (see guide below)
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Sign in with GitHub
4. Click **"New App"**
5. Select your repository, branch (`main`), and file (`app.py`)
6. Click **Deploy**

Your app will be live at: `https://your-app-name.streamlit.app`

---

## 🐙 Full GitHub Repository Setup Guide

### Step 1: Install Git
Download from [git-scm.com](https://git-scm.com/downloads) and install.

Verify installation:
```bash
git --version
```

### Step 2: Configure Git
```bash
git config --global user.name "Your Name"
git config --global user.email "your.email@example.com"
```

### Step 3: Create a New Repository on GitHub
1. Go to [github.com](https://github.com) and sign in
2. Click the **+** icon → **New repository**
3. Name: `energy-baseline-mv-tool`
4. Description: `FYP - Energy Baseline M&V Web Tool using IPMVP Option C and MLR`
5. Set to **Public** (or Private)
6. **DO NOT** initialize with README (we already have one)
7. Click **Create repository**

### Step 4: Initialize Local Repository
Open terminal in your project folder:
```bash
# Navigate to your project folder
cd path/to/your/project

# Initialize Git
git init

# Add all files
git add .

# Commit
git commit -m "Initial commit: Energy Baseline M&V Tool v1.0"
```

### Step 5: Connect to GitHub and Push
```bash
# Add remote (replace with your actual GitHub URL)
git remote add origin https://github.com/YOUR_USERNAME/energy-baseline-mv-tool.git

# Push to main branch
git branch -M main
git push -u origin main
```

### Step 6: Verify
Refresh your GitHub repository page — your files should appear!

---

## 🔄 Common Git Commands (Cheat Sheet)

```bash
# Check status
git status

# Add specific file
git add filename.py

# Commit changes
git commit -m "Your message here"

# Push to GitHub
git push origin main

# Pull latest changes
git pull origin main

# View commit history
git log --oneline

# Create new branch
git checkout -b feature-name

# Switch branch
git checkout main
```

---

## 🐛 Troubleshooting

| Issue | Solution |
|-------|----------|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` |
| Port 8501 in use | Run `streamlit run app.py --server.port 8502` |
| Pickle file not found | Admin must train and save model first |
| CSV columns missing | Ensure reporting CSV has same variable names as baseline |
| Git push rejected | Run `git pull origin main` first, then push |
| Streamlit Cloud fails | Check that `requirements.txt` is in root folder |

---

## 📚 Sample CSV Format

### Baseline CSV (`baseline_data.csv`)
```csv
Temperature_C,Operating_Hours,Occupancy,Energy_kWh
28.5,12,200,1520.3
29.1,14,250,1680.7
27.8,10,180,1380.2
...
```

### Reporting CSV (`reporting_data.csv`)
```csv
Temperature_C,Operating_Hours,Occupancy,Energy_kWh
28.3,11,190,1420.5
29.0,13,240,1580.3
...
```

---

## 📝 License

This project is created for educational purposes as part of a Final Year Project.

---

## 🙋‍♂️ Author

**Adib Affandi**  
Final Year Project — Energy Baseline Measurement & Verification Tool

---

## 🌟 Acknowledgments

- IPMVP (International Performance Measurement and Verification Protocol)
- Streamlit Team for the amazing framework
- Scikit-learn for machine learning tools
