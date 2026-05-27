import streamlit as st
import pandas as pd
import numpy as np
from scipy.stats import t
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt
import pickle
import os
import base64
from io import BytesIO

# ==========================================
# PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="Adib M&V Web Tool",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# CUSTOM CSS STYLING
# ==========================================
st.markdown("""
<style>
    /* Main background gradient */
    .stApp {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    }

    /* Login container styling */
    .login-container {
        background: white;
        padding: 2rem;
        border-radius: 15px;
        box-shadow: 0 10px 40px rgba(0,0,0,0.1);
    }

    /* Hero banner */
    .hero-banner {
        background: linear-gradient(90deg, #1e3c72 0%, #2a5298 100%);
        padding: 25px;
        border-radius: 15px;
        margin-bottom: 25px;
        color: white;
        text-align: center;
    }

    /* Metric cards */
    .metric-card {
        background: white;
        padding: 20px;
        border-radius: 12px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.08);
        text-align: center;
        border-left: 4px solid #2ecc71;
    }

    /* Step indicator */
    .step-active {
        background: #3498db;
        color: white;
        padding: 10px 15px;
        border-radius: 25px;
        font-weight: bold;
        text-align: center;
    }
    .step-completed {
        background: #2ecc71;
        color: white;
        padding: 10px 15px;
        border-radius: 25px;
        text-align: center;
    }
    .step-pending {
        background: #ecf0f1;
        color: #7f8c8d;
        padding: 10px 15px;
        border-radius: 25px;
        text-align: center;
    }

    /* Animated ticker */
    @keyframes scroll {
        0% { transform: translateX(100%); }
        100% { transform: translateX(-100%); }
    }
    .ticker-wrap {
        width: 100%;
        overflow: hidden;
        background: #1e3c72;
        color: white;
        padding: 8px 0;
        border-radius: 8px;
        margin-top: 15px;
    }
    .ticker-content {
        display: inline-block;
        white-space: nowrap;
        animation: scroll 20s linear infinite;
        font-size: 0.9em;
    }

    /* Role cards */
    .role-card {
        background: white;
        border: 2px solid #e0e0e0;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        transition: all 0.3s ease;
        cursor: pointer;
    }
    .role-card:hover {
        border-color: #3498db;
        transform: translateY(-3px);
        box-shadow: 0 5px 20px rgba(52, 152, 219, 0.2);
    }
    .role-selected {
        border-color: #3498db;
        background: #ebf5fb;
    }

    /* Section headers */
    .section-header {
        color: #2c3e50;
        border-bottom: 3px solid #3498db;
        padding-bottom: 10px;
        margin-bottom: 20px;
    }

    /* Savings highlight */
    .savings-box {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        color: white;
        padding: 25px;
        border-radius: 15px;
        text-align: center;
        font-size: 1.2em;
        box-shadow: 0 5px 20px rgba(17, 153, 142, 0.3);
    }

    /* Button enhancements */
    .stButton>button {
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# SESSION & SERVER MEMORY SETUP
# ==========================================
if 'logged_in' not in st.session_state:
    st.session_state['logged_in'] = False
if 'role' not in st.session_state:
    st.session_state['role'] = None
if 'login_step' not in st.session_state:
    st.session_state['login_step'] = 'select_role'
if 'selected_role' not in st.session_state:
    st.session_state['selected_role'] = None

# Global server memory - checks hard drive for saved model
if 'model_data' not in st.session_state or st.session_state['model_data'] is None:
    if os.path.exists("saved_baseline.pkl"):
        with open("saved_baseline.pkl", "rb") as f:
            st.session_state['model_data'] = pickle.load(f)
    else:
        st.session_state['model_data'] = None

# ==========================================
# HELPER FUNCTIONS
# ==========================================
def trigger_logout():
    st.session_state['logged_in'] = False
    st.session_state['role'] = None
    st.session_state['login_step'] = 'select_role'
    st.session_state['selected_role'] = None

def show_progress_step(current_step):
    steps = [
        ("🔐 Login", 0),
        ("📤 Baseline", 1),
        ("🤖 Train Model", 2),
        ("📊 Reporting", 3),
        ("💰 Savings", 4)
    ]
    cols = st.columns(len(steps))
    for i, (col, (label, step_num)) in enumerate(zip(cols, steps)):
        with col:
            if step_num < current_step:
                st.markdown(f'<div class="step-completed">✅ {label}</div>', unsafe_allow_html=True)
            elif step_num == current_step:
                st.markdown(f'<div class="step-active">🔄 {label}</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="step-pending">⬜ {label}</div>', unsafe_allow_html=True)

def generate_demo_data(data_type="baseline", n=100):
    np.random.seed(42)
    if data_type == "baseline":
        temp = np.random.normal(28, 3, n)
        hours = np.random.randint(8, 24, n)
        occupancy = np.random.randint(50, 500, n)
        # Energy = base + temp_factor + hours_factor + occupancy_factor + noise
        energy = 200 + temp * 25 + hours * 15 + occupancy * 0.5 + np.random.normal(0, 50, n)
        df = pd.DataFrame({
            'Temperature_C': temp,
            'Operating_Hours': hours,
            'Occupancy': occupancy,
            'Energy_kWh': energy
        })
    else:  # reporting with some savings
        temp = np.random.normal(28, 3, n)
        hours = np.random.randint(8, 22, n)  # Slightly less hours
        occupancy = np.random.randint(50, 450, n)  # Slightly less occupancy
        # Same formula but with reduced inputs = natural savings
        energy = 200 + temp * 25 + hours * 15 + occupancy * 0.5 + np.random.normal(0, 50, n)
        df = pd.DataFrame({
            'Temperature_C': temp,
            'Operating_Hours': hours,
            'Occupancy': occupancy,
            'Energy_kWh': energy
        })
    return df

def get_table_download_link(df, filename="data.csv", text="📥 Download CSV"):
    csv = df.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()
    href = f'<a href="data:file/csv;base64,{b64}" download="{filename}" style="text-decoration:none;"><button style="padding:8px 16px;background:#3498db;color:white;border:none;border-radius:5px;cursor:pointer;">{text}</button></a>'
    return href

# ==========================================
# LOGIN SCREEN
# ==========================================
if not st.session_state['logged_in']:

    # Top spacing
    st.markdown("<br>", unsafe_allow_html=True)

    # Main login layout
    col_left, col_right = st.columns([1.3, 1])

    with col_left:
        st.markdown("""
        <div style="text-align: center; padding: 40px 20px;">
            <div style="font-size: 5em; margin-bottom: 10px;">⚡</div>
            <h1 style="color: #1e3c72; margin-bottom: 15px; font-weight: 800;">
                Energy Baseline<br>M&V Tool
            </h1>
            <p style="color: #555; font-size: 1.15em; line-height: 1.6; margin-bottom: 30px;">
                <b>Measure, Verify, and Save.</b><br>
                IPMVP Option C compliant energy baseline analysis<br>
                using Multiple Linear Regression (MLR).
            </p>
            <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                        padding: 25px; border-radius: 15px; color: white; margin-top: 20px;">
                <h3 style="margin: 0 0 15px 0; color: #f1c40f;">📊 System Dashboard</h3>
                <div style="display: flex; justify-content: space-around;">
                    <div>
                        <p style="font-size: 1.8em; margin: 0; font-weight: bold;">12</p>
                        <p style="font-size: 0.8em; margin: 5px 0 0 0; opacity: 0.9;">Baselines Active</p>
                    </div>
                    <div>
                        <p style="font-size: 1.8em; margin: 0; font-weight: bold;">5</p>
                        <p style="font-size: 0.8em; margin: 5px 0 0 0; opacity: 0.9;">Facilities</p>
                    </div>
                    <div>
                        <p style="font-size: 1.8em; margin: 0; font-weight: bold;">2.4M</p>
                        <p style="font-size: 0.8em; margin: 5px 0 0 0; opacity: 0.9;">kWh Verified</p>
                    </div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Animated ticker
        st.markdown("""
        <div class="ticker-wrap">
            <div class="ticker-content">
                🟢 System Online &nbsp;&nbsp;|&nbsp;&nbsp; 📊 IPMVP Option C Compliant &nbsp;&nbsp;|&nbsp;&nbsp; 
                🏭 5 Facilities Monitored &nbsp;&nbsp;|&nbsp;&nbsp; ⚡ 2.4M kWh Verified &nbsp;&nbsp;|&nbsp;&nbsp; 
                🌍 1,200 Tons CO₂ Avoided &nbsp;&nbsp;|&nbsp;&nbsp; 💰 RM 1.2M Cost Savings &nbsp;&nbsp;|&nbsp;&nbsp;
                🔒 Secure Server Storage &nbsp;&nbsp;|&nbsp;&nbsp; 📈 Real-time MLR Analysis
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col_right:
        st.markdown('<div class="login-container">', unsafe_allow_html=True)

        st.markdown("<h2 style='text-align: center; margin-bottom: 25px;'>🔐 Secure Login</h2>", unsafe_allow_html=True)

        # Role Selection
        if st.session_state['login_step'] == 'select_role':
            st.markdown("<p style='text-align: center; color: #666; margin-bottom: 20px;'>Select your role to continue</p>", unsafe_allow_html=True)

            role_col1, role_col2 = st.columns(2)

            with role_col1:
                admin_clicked = st.button("👨‍💼 Admin", use_container_width=True, 
                                          help="Full access to baseline setup and model training")
                if admin_clicked:
                    st.session_state['selected_role'] = 'admin'
                    st.session_state['login_step'] = 'enter_credentials'
                    st.rerun()

            with role_col2:
                user_clicked = st.button("👤 Staff", use_container_width=True,
                                        help="Access to reporting and savings analysis")
                if user_clicked:
                    st.session_state['selected_role'] = 'user'
                    st.session_state['login_step'] = 'enter_credentials'
                    st.rerun()

            st.markdown("""
            <div style="margin-top: 25px; padding: 15px; background: #f8f9fa; border-radius: 10px; font-size: 0.85em; color: #666;">
                <b>👨‍💼 Admin:</b> Upload baseline data, train MLR model, save to server<br>
                <b>👤 Staff:</b> Upload reporting data, calculate savings, generate charts
            </div>
            """, unsafe_allow_html=True)

        # Credential Entry
        elif st.session_state['login_step'] == 'enter_credentials':
            role_display = "Admin" if st.session_state['selected_role'] == 'admin' else "Staff"
            st.markdown(f"<p style='text-align: center; color: #3498db; font-weight: bold;'>Role: {role_display}</p>", unsafe_allow_html=True)

            username = st.text_input("Username", placeholder="Enter username")
            password = st.text_input("Password", type="password", placeholder="Enter password")

            col_btn1, col_btn2 = st.columns([1, 1])
            with col_btn1:
                if st.button("⬅️ Back", use_container_width=True):
                    st.session_state['login_step'] = 'select_role'
                    st.session_state['selected_role'] = None
                    st.rerun()
            with col_btn2:
                if st.button("Login", type="primary", use_container_width=True):
                    if st.session_state['selected_role'] == 'admin' and username == "adib" and password == "admin123":
                        st.session_state['logged_in'] = True
                        st.session_state['role'] = "Admin"
                        st.session_state['login_step'] = 'select_role'
                        st.rerun()
                    elif st.session_state['selected_role'] == 'user' and username == "staff" and password == "user123":
                        st.session_state['logged_in'] = True
                        st.session_state['role'] = "User"
                        st.session_state['login_step'] = 'select_role'
                        st.rerun()
                    else:
                        st.error("❌ Incorrect username or password for selected role")

            st.markdown("""
            <div style="margin-top: 20px; padding: 12px; background: #fff3cd; border-radius: 8px; font-size: 0.8em; color: #856404;">
                <b>Demo Credentials:</b><br>
                Admin: adib / admin123<br>
                Staff: staff / user123
            </div>
            """, unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

# ==========================================
# AUTHENTICATED VIEW
# ==========================================
else:

    # --- SIDEBAR ---
    with st.sidebar:
        st.markdown(f"""
        <div style="text-align: center; padding: 15px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                    border-radius: 12px; color: white; margin-bottom: 20px;">
            <h3 style="margin: 0; font-size: 1.2em;">👤 {st.session_state['role']}</h3>
            <p style="margin: 5px 0 0 0; font-size: 0.8em; opacity: 0.9;">Logged In</p>
        </div>
        """, unsafe_allow_html=True)

        st.button("🚪 Logout", on_click=trigger_logout, use_container_width=True)
        st.markdown("---")

        # Quick Savings Estimator Widget
        with st.expander("🧮 Quick Savings Estimator", expanded=False):
            st.markdown("<p style='font-size: 0.85em; color: #666;'>Estimate potential savings instantly</p>", unsafe_allow_html=True)
            current_usage = st.number_input("Current Monthly kWh", value=50000, step=1000, key="est_usage")
            reduction_pct = st.slider("Expected Reduction %", 0, 50, 15, key="est_reduction")
            cost_per_kwh = st.number_input("Cost per kWh (RM)", value=0.50, step=0.05, key="est_cost")

            savings_kwh = current_usage * (reduction_pct / 100)
            savings_rm = savings_kwh * cost_per_kwh

            st.metric("Monthly Savings", f"RM {savings_rm:,.2f}")
            st.caption(f"⚡ {savings_kwh:,.0f} kWh saved")

            annual_savings = savings_rm * 12
            st.markdown(f"<p style='color: #27ae60; font-weight: bold; font-size: 0.9em;'>💰 Annual: RM {annual_savings:,.2f}</p>", unsafe_allow_html=True)

        st.markdown("---")
        st.caption("© 2026 Adib Affandi")
        st.caption("FYP - Energy Baseline M&V")

    # --- HERO BANNER ---
    st.markdown("""
    <div class="hero-banner">
        <h1 style="margin: 0; font-size: 2em;">⚡ Energy Baseline M&V Tool</h1>
        <p style="margin: 10px 0 0 0; font-size: 1.1em; opacity: 0.9;">
            IPMVP Option C Compliant | Multiple Linear Regression Analysis | Real-time Savings Verification
        </p>
    </div>
    """, unsafe_allow_html=True)

    # --- PROGRESS STEP INDICATOR ---
    current_progress = 1
    if st.session_state['model_data'] is not None:
        current_progress = 3
    show_progress_step(current_progress)

    st.markdown("---")

    # ==========================================
    # ADMIN ONLY: STEP 1 BASELINE SETUP
    # ==========================================
    if st.session_state['role'] == "Admin":
        st.markdown("<h2 class='section-header'>📤 Step 1: Admin Baseline Setup</h2>", unsafe_allow_html=True)

        # Demo data generator
        demo_col1, demo_col2 = st.columns([1, 3])
        with demo_col1:
            st.markdown("""
            <div style="background: #f8f9fa; padding: 15px; border-radius: 10px; border-left: 4px solid #9b59b6;">
                <p style="margin: 0; font-weight: bold; color: #9b59b6;">🎲 No data?</p>
                <p style="margin: 5px 0 0 0; font-size: 0.85em; color: #666;">Generate demo data for testing</p>
            </div>
            """, unsafe_allow_html=True)
        with demo_col2:
            demo_size = st.slider("Demo Data Points", 50, 500, 100, key="demo_size")
            if st.button("🎲 Generate Demo Baseline Data", use_container_width=True):
                demo_df = generate_demo_data("baseline", demo_size)
                st.session_state['demo_baseline'] = demo_df
                st.success(f"✅ Generated {demo_size} rows of demo baseline data!")
                st.dataframe(demo_df.head(), use_container_width=True)

                # Provide download
                csv = demo_df.to_csv(index=False)
                st.download_button("📥 Download Demo Baseline CSV", csv, "demo_baseline.csv", "text/csv")

        st.markdown("<br>", unsafe_allow_html=True)

        # File uploader
        base_file = st.file_uploader("📁 Upload Baseline CSV", type=['csv'], key="base", 
                                     help="Upload your baseline period data with energy consumption and variables")

        # Use demo data if available and no file uploaded
        if base_file is not None:
            df_baseline = pd.read_csv(base_file)
        elif 'demo_baseline' in st.session_state:
            df_baseline = st.session_state['demo_baseline']
            st.info("ℹ️ Using generated demo data. Upload a file to override.")
        else:
            df_baseline = None

        if df_baseline is not None:
            st.markdown("<h4 style='color: #2c3e50; margin-top: 20px;'>📋 Data Preview</h4>", unsafe_allow_html=True)
            st.dataframe(df_baseline.head(5), use_container_width=True)

            st.markdown(f"<p style='color: #7f8c8d; font-size: 0.9em;'>📊 {len(df_baseline)} rows × {len(df_baseline.columns)} columns</p>", unsafe_allow_html=True)

            cols = list(df_baseline.columns)

            col1, col2 = st.columns(2)
            with col1:
                target_y = st.selectbox("⚡ Select Energy Consumption Column (Y):", cols, key="y_col")
            with col2:
                selected_x_vars = st.multiselect("📊 Select Independent Variables (X):", cols, key="x_cols")

            # Data stats
            if selected_x_vars and target_y:
                st.markdown("<h4 style='color: #2c3e50;'>📈 Variable Statistics</h4>", unsafe_allow_html=True)
                stats_df = df_baseline[selected_x_vars + [target_y]].describe()
                st.dataframe(stats_df, use_container_width=True)

            st.markdown("<br>", unsafe_allow_html=True)

            if st.button("🚀 Run MLR Baseline Analysis", type="primary", use_container_width=True):
                if target_y and selected_x_vars:
                    with st.spinner("Training MLR model... Please wait"):
                        clean_df = df_baseline[selected_x_vars + [target_y]].dropna()

                        if len(clean_df) < 10:
                            st.error("❌ Insufficient data points after cleaning. Need at least 10 rows.")
                        else:
                            X = clean_df[selected_x_vars]
                            y = clean_df[target_y]

                            model = LinearRegression()
                            model.fit(X, y)
                            y_pred = model.predict(X)
                            r2 = r2_score(y, y_pred)

                            n = len(X)
                            p = len(selected_x_vars)
                            residuals = y - y_pred
                            mse = np.sum(residuals**2) / (n - p - 1)
                            se = np.sqrt(mse)

                            # Model coefficients display
                            coef_df = pd.DataFrame({
                                'Variable': selected_x_vars,
                                'Coefficient': model.coef_,
                                'Abs_Coefficient': np.abs(model.coef_)
                            }).sort_values('Abs_Coefficient', ascending=False)

                            # Save to session
                            st.session_state['model_data'] = {
                                'model': model,
                                'vars': selected_x_vars,
                                'se': se,
                                'r2': r2,
                                'intercept': model.intercept_,
                                'n_points': n,
                                'mse': mse,
                                'equation': f"Y = {model.intercept_:.4f} + " + " + ".join([f"{c:.4f}×{v}" for c, v in zip(model.coef_, selected_x_vars)])
                            }

                            # Save to disk
                            with open("saved_baseline.pkl", "wb") as f:
                                pickle.dump(st.session_state['model_data'], f)

                            # Success display
                            st.balloons()
                            st.markdown("""
                            <div class="savings-box">
                                <h2 style="margin: 0 0 10px 0;">✅ Model Trained & Saved!</h2>
                                <p style="margin: 0; font-size: 1.3em;">
                                    R² Score: <b>{}</b> | Standard Error: <b>{:.2f}</b>
                                </p>
                            </div>
                            """.format(f"{r2:.4f}" if r2 >= 0.7 else f"{r2:.4f} ⚠️ (Consider improving)", se), unsafe_allow_html=True)

                            # Model details
                            col_m1, col_m2 = st.columns(2)
                            with col_m1:
                                st.markdown("<h4 style='color: #2c3e50;'>📐 Model Equation</h4>", unsafe_allow_html=True)
                                st.code(st.session_state['model_data']['equation'], language="text")
                            with col_m2:
                                st.markdown("<h4 style='color: #2c3e50;'>📊 Coefficients</h4>", unsafe_allow_html=True)
                                st.dataframe(coef_df[['Variable', 'Coefficient']], use_container_width=True, hide_index=True)

                            # Baseline chart
                            st.markdown("<h4 style='color: #2c3e50; margin-top: 20px;'>📈 Baseline Model Fit</h4>", unsafe_allow_html=True)
                            fig, ax = plt.subplots(figsize=(12, 5))
                            ax.scatter(clean_df.index, y, alpha=0.6, color='#3498db', label='Actual', s=50)
                            ax.plot(clean_df.index, y_pred, color='#e74c3c', linewidth=2, label='Predicted (Baseline)')
                            ax.fill_between(clean_df.index, y_pred - 1.96*se, y_pred + 1.96*se, 
                                           alpha=0.2, color='#e74c3c', label='95% Confidence Interval')
                            ax.set_title(f'Baseline Model Performance (R² = {r2:.4f})', fontsize=14, fontweight='bold')
                            ax.set_ylabel('Energy (kWh)', fontsize=12)
                            ax.set_xlabel('Data Point Index', fontsize=12)
                            ax.legend(loc='best', framealpha=0.9)
                            ax.grid(True, alpha=0.3, linestyle='--')
                            plt.tight_layout()
                            st.pyplot(fig)

                            # Residual plot
                            st.markdown("<h4 style='color: #2c3e50;'>📉 Residual Analysis</h4>", unsafe_allow_html=True)
                            fig2, ax2 = plt.subplots(figsize=(12, 4))
                            ax2.scatter(y_pred, residuals, alpha=0.6, color='#9b59b6')
                            ax2.axhline(y=0, color='#e74c3c', linestyle='--', linewidth=2)
                            ax2.set_title('Residual Plot', fontsize=14, fontweight='bold')
                            ax2.set_xlabel('Predicted Values', fontsize=12)
                            ax2.set_ylabel('Residuals', fontsize=12)
                            ax2.grid(True, alpha=0.3, linestyle='--')
                            plt.tight_layout()
                            st.pyplot(fig2)

                else:
                    st.warning("⚠️ Please select Y (energy) and at least one X variable.")

        st.markdown("---")

    # ==========================================
    # ALL USERS: STEP 2 REPORTING PERIOD
    # ==========================================
    st.markdown("<h2 class='section-header'>📊 Step 2: Reporting Period Analysis</h2>", unsafe_allow_html=True)

    if st.session_state['model_data'] is None:
        st.info("⏳ Waiting for Admin to setup the Baseline Model. Please ask your administrator to train and save a baseline model first.")

        # Show what a model would look like
        with st.expander("📖 What is a Baseline Model?"):
            st.markdown("""
            **IPMVP Option C - Whole Building Measurement**

            1. **Baseline Period**: Historical data before energy conservation measures (ECMs) were implemented
            2. **MLR Model**: Multiple Linear Regression correlates energy use with independent variables (weather, occupancy, operating hours)
            3. **Reporting Period**: Post-ECM data where we apply the baseline model to predict what energy use WOULD have been
            4. **Savings**: Difference between predicted (baseline) and actual consumption

            **Example Equation:** `Energy = 200 + 25×Temp + 15×Hours + 0.5×Occupancy`
            """)
    else:
        # Model status card
        model_info = st.session_state['model_data']
        st.markdown(f"""
        <div style="background: #d4edda; border-left: 5px solid #28a745; padding: 15px; border-radius: 8px; margin-bottom: 20px;">
            <h4 style="margin: 0; color: #155724;">✅ Baseline Model Active</h4>
            <p style="margin: 5px 0 0 0; color: #155724; font-size: 0.9em;">
                R² = <b>{model_info['r2']:.4f}</b> | 
                Variables: <b>{', '.join(model_info['vars'])}</b> | 
                Training Points: <b>{model_info['n_points']}</b>
            </p>
        </div>
        """, unsafe_allow_html=True)

        # Demo data generator for reporting
        demo_rep_col1, demo_rep_col2 = st.columns([1, 3])
        with demo_rep_col1:
            st.markdown("""
            <div style="background: #f8f9fa; padding: 15px; border-radius: 10px; border-left: 4px solid #9b59b6;">
                <p style="margin: 0; font-weight: bold; color: #9b59b6;">🎲 Need test data?</p>
            </div>
            """, unsafe_allow_html=True)
        with demo_rep_col2:
            demo_rep_size = st.slider("Reporting Demo Size", 30, 300, 100, key="demo_rep_size")
            if st.button("🎲 Generate Demo Reporting Data", use_container_width=True):
                demo_rep_df = generate_demo_data("reporting", demo_rep_size)
                st.session_state['demo_reporting'] = demo_rep_df
                st.success(f"✅ Generated {demo_rep_size} rows of demo reporting data!")
                st.dataframe(demo_rep_df.head(), use_container_width=True)
                csv = demo_rep_df.to_csv(index=False)
                st.download_button("📥 Download Demo Reporting CSV", csv, "demo_reporting.csv", "text/csv")

        st.markdown("<br>", unsafe_allow_html=True)

        # File uploader
        rep_file = st.file_uploader("📁 Upload Reporting CSV", type=['csv'], key="rep",
                                    help="Upload your reporting period data to calculate savings")

        if rep_file is not None:
            df_reporting = pd.read_csv(rep_file)
        elif 'demo_reporting' in st.session_state:
            df_reporting = st.session_state['demo_reporting']
            st.info("ℹ️ Using generated demo reporting data. Upload a file to override.")
        else:
            df_reporting = None

        if df_reporting is not None:
            st.markdown("<h4 style='color: #2c3e50; margin-top: 20px;'>📋 Reporting Data Preview</h4>", unsafe_allow_html=True)
            st.dataframe(df_reporting.head(5), use_container_width=True)
            st.markdown(f"<p style='color: #7f8c8d; font-size: 0.9em;'>📊 {len(df_reporting)} rows × {len(df_reporting.columns)} columns</p>", unsafe_allow_html=True)

            rep_cols = list(df_reporting.columns)
            y_col = st.selectbox("⚡ Select Actual Energy Consumption Column (Y):", rep_cols, key="rep_y")

            st.markdown("<br>", unsafe_allow_html=True)

            if st.button("💰 Calculate Energy Savings", type="primary", use_container_width=True):
                model_data = st.session_state['model_data']
                x_vars = model_data['vars']

                missing = [col for col in x_vars if col not in df_reporting.columns]
                if missing:
                    st.error(f"❌ Missing required columns in reporting CSV: {', '.join(missing)}")
                    st.info(f"Your model requires these variables: {', '.join(x_vars)}")
                else:
                    with st.spinner("Calculating savings... Please wait"):
                        clean_rep = df_reporting[x_vars + [y_col]].dropna()

                        if len(clean_rep) == 0:
                            st.error("❌ No valid data after removing missing values.")
                        else:
                            X_rep = clean_rep[x_vars]
                            y_actual = clean_rep[y_col]

                            adjusted_baseline = model_data['model'].predict(X_rep)
                            savings = adjusted_baseline - y_actual
                            total_savings = savings.sum()
                            avg_savings = savings.mean()
                            pct_savings = (total_savings / adjusted_baseline.sum()) * 100

                            # Results display
                            st.markdown("<br>", unsafe_allow_html=True)

                            if total_savings > 0:
                                st.balloons()
                                st.markdown(f"""
                                <div class="savings-box">
                                    <h2 style="margin: 0 0 10px 0;">💰 Total Savings Achieved!</h2>
                                    <p style="margin: 0; font-size: 1.5em;">
                                        <b>{total_savings:,.2f} kWh</b>
                                    </p>
                                    <p style="margin: 5px 0 0 0; font-size: 1em; opacity: 0.9;">
                                        Average per period: {avg_savings:,.2f} kWh | 
                                        Percentage: {pct_savings:.2f}%
                                    </p>
                                </div>
                                """, unsafe_allow_html=True)
                            else:
                                st.markdown(f"""
                                <div style="background: linear-gradient(135deg, #e74c3c 0%, #c0392b 100%); 
                                            color: white; padding: 25px; border-radius: 15px; text-align: center;">
                                    <h2 style="margin: 0 0 10px 0;">⚠️ Overconsumption Detected</h2>
                                    <p style="margin: 0; font-size: 1.5em;">
                                        <b>{abs(total_savings):,.2f} kWh excess</b>
                                    </p>
                                    <p style="margin: 5px 0 0 0; font-size: 1em; opacity: 0.9;">
                                        Energy use is higher than baseline prediction
                                    </p>
                                </div>
                                """, unsafe_allow_html=True)

                            # Metrics row
                            m_col1, m_col2, m_col3, m_col4 = st.columns(4)
                            with m_col1:
                                st.metric("Total Actual", f"{y_actual.sum():,.0f} kWh")
                            with m_col2:
                                st.metric("Total Baseline", f"{adjusted_baseline.sum():,.0f} kWh")
                            with m_col3:
                                st.metric("Savings", f"{total_savings:,.0f} kWh", 
                                         delta=f"{pct_savings:.1f}%", delta_color="normal" if total_savings > 0 else "inverse")
                            with m_col4:
                                rmse = np.sqrt(np.mean(savings**2))
                                st.metric("RMSE", f"{rmse:.2f} kWh")

                            # Main chart
                            st.markdown("<h4 style='color: #2c3e50; margin-top: 25px;'>📈 IPMVP Option C: Reporting Period Analysis</h4>", unsafe_allow_html=True)

                            fig, ax = plt.subplots(figsize=(14, 6))
                            x_index = clean_rep.index

                            ax.plot(x_index, adjusted_baseline, label='Adjusted Baseline (Predicted)', 
                                   color='#e67e22', linestyle='--', linewidth=2.5, marker='o', markersize=4)
                            ax.plot(x_index, y_actual, label='Actual Energy Used', 
                                   color='#2980b9', linewidth=2.5, marker='s', markersize=4)

                            # Fill savings/overconsumption areas
                            ax.fill_between(x_index, adjusted_baseline, y_actual, 
                                           where=(adjusted_baseline > y_actual), 
                                           color='#27ae60', alpha=0.25, label='💰 Savings Zone', interpolate=True)
                            ax.fill_between(x_index, adjusted_baseline, y_actual, 
                                           where=(adjusted_baseline <= y_actual), 
                                           color='#e74c3c', alpha=0.25, label='⚠️ Overconsumption', interpolate=True)

                            ax.set_title('Baseline vs Actual Energy Consumption', fontsize=16, fontweight='bold', pad=15)
                            ax.set_ylabel('Energy (kWh)', fontsize=13)
                            ax.set_xlabel('Data Point Index', fontsize=13)
                            ax.legend(loc='best', framealpha=0.95, fontsize=11)
                            ax.grid(True, alpha=0.3, linestyle='--')
                            plt.tight_layout()
                            st.pyplot(fig)

                            # Savings breakdown chart
                            st.markdown("<h4 style='color: #2c3e50; margin-top: 20px;'>📉 Savings Breakdown by Period</h4>", unsafe_allow_html=True)
                            fig2, ax2 = plt.subplots(figsize=(14, 5))
                            colors = ['#27ae60' if s > 0 else '#e74c3c' for s in savings]
                            ax2.bar(x_index, savings, color=colors, alpha=0.7, edgecolor='black', linewidth=0.5)
                            ax2.axhline(y=0, color='black', linestyle='-', linewidth=1)
                            ax2.set_title('Energy Savings per Data Point', fontsize=16, fontweight='bold', pad=15)
                            ax2.set_ylabel('Savings (kWh)', fontsize=13)
                            ax2.set_xlabel('Data Point Index', fontsize=13)
                            ax2.grid(True, alpha=0.3, linestyle='--', axis='y')
                            plt.tight_layout()
                            st.pyplot(fig2)

                            # Cumulative savings
                            st.markdown("<h4 style='color: #2c3e50; margin-top: 20px;'>📊 Cumulative Savings Trend</h4>", unsafe_allow_html=True)
                            fig3, ax3 = plt.subplots(figsize=(14, 5))
                            cum_savings = np.cumsum(savings)
                            ax3.plot(x_index, cum_savings, color='#8e44ad', linewidth=3, marker='o', markersize=4)
                            ax3.fill_between(x_index, 0, cum_savings, 
                                            where=(cum_savings > 0), color='#27ae60', alpha=0.3)
                            ax3.fill_between(x_index, 0, cum_savings, 
                                            where=(cum_savings <= 0), color='#e74c3c', alpha=0.3)
                            ax3.axhline(y=0, color='black', linestyle='-', linewidth=1)
                            ax3.set_title('Cumulative Energy Savings Over Time', fontsize=16, fontweight='bold', pad=15)
                            ax3.set_ylabel('Cumulative Savings (kWh)', fontsize=13)
                            ax3.set_xlabel('Data Point Index', fontsize=13)
                            ax3.grid(True, alpha=0.3, linestyle='--')
                            plt.tight_layout()
                            st.pyplot(fig3)

                            # Detailed results table
                            with st.expander("📋 View Detailed Results Table", expanded=False):
                                results_df = pd.DataFrame({
                                    'Index': x_index,
                                    'Baseline_Predicted': adjusted_baseline,
                                    'Actual': y_actual.values,
                                    'Savings': savings,
                                    'Savings_%': (savings / adjusted_baseline) * 100
                                })
                                results_df['Status'] = results_df['Savings'].apply(lambda x: '✅ Savings' if x > 0 else '⚠️ Overconsumption')
                                st.dataframe(results_df, use_container_width=True)

                                csv_results = results_df.to_csv(index=False)
                                st.download_button("📥 Download Full Results CSV", csv_results, "energy_savings_results.csv", "text/csv")

                            # Summary statistics
                            with st.expander("📊 Statistical Summary", expanded=False):
                                col_s1, col_s2 = st.columns(2)
                                with col_s1:
                                    st.markdown("**Savings Distribution**")
                                    st.write(f"Mean: {savings.mean():.2f} kWh")
                                    st.write(f"Median: {savings.median():.2f} kWh")
                                    st.write(f"Std Dev: {savings.std():.2f} kWh")
                                    st.write(f"Min: {savings.min():.2f} kWh")
                                    st.write(f"Max: {savings.max():.2f} kWh")
                                with col_s2:
                                    st.markdown("**Model Performance**")
                                    st.write(f"R² (Baseline): {model_data['r2']:.4f}")
                                    st.write(f"Standard Error: {model_data['se']:.2f}")
                                    st.write(f"Reporting Points: {len(clean_rep)}")
                                    st.write(f"Positive Savings Periods: {(savings > 0).sum()}/{len(savings)}")
