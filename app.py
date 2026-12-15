import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import scipy
import sklearn
from scipy.stats import f_oneway
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel, VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier
from sklearn.utils import estimator_html_repr
import streamlit.components.v1 as components
import pickle
import os  

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(page_title="Cyber Attack Detection", page_icon="🛡️", layout="wide")

st.title("🛡️ Cyber Attack Classification")

st.markdown("### Machine Learning Based Network Intrusion Detection")

st.caption("Dataset: CICIDS2017 | Models: Random Forest & XGBoost")

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🏠 Overview",
        "📊 Data Analysis",
        "🤖 Model Performance",
        "🔍 Attack Prediction"
        
    ]
)

# =====================================================
# TAB 1 - OVERVIEW
# =====================================================

with tab1:

    st.header("Project Overview")
    ca_df = pd.read_csv(r"files\CICIDS2017_300K_With_Missing_Values.csv")
    st.write(ca_df)

    st.write("Dataset Shape")
    st.dataframe(ca_df.shape)

    st.write("Dataset Info")
    info_df = pd.DataFrame(
        {
            "Column": ca_df.columns,
            "Non-Null Count": ca_df.notnull().sum().values,
            "Null Count": ca_df.isnull().sum().values,
            "Data Type": ca_df.dtypes.astype(str).values,
        }
    )

    st.dataframe(info_df, use_container_width=True)


# =====================================================
# TAB 2 - DATA ANALYSIS
# =====================================================

with tab2:

    st.header("Exploratory Data Analysis")

    st.write("Dataset DTypes")

    dtypes_df = ca_df.dtypes.astype(str).reset_index()
    dtypes_df.columns = ["Column Name", "Data Type"]
    st.dataframe(dtypes_df, use_container_width=True)

    st.write("Dataset Duplicates:", int(ca_df.duplicated().sum()))

    st.write("Checking Null")
    st.dataframe(ca_df.isnull().sum())

    st.dataframe(ca_df["Flow Duration"].describe())
    ca_df.loc[ca_df["Flow Duration"] < 0, "Flow Duration"] = np.nan
    fig, ax = plt.subplots()
    ca_df["Flow Duration"].plot(kind="hist", ax=ax)
    st.pyplot(fig)
    plt.close(fig)
    ca_df["Flow Duration"] = ca_df["Flow Duration"].fillna(
        ca_df["Flow Duration"].median()
    )
    st.write(
        "Since its heavily right skewed ,filling median keeps the real realistic without skewing the model"
    )

    st.dataframe(ca_df["Total Fwd Packets"].describe())
    fig, ax = plt.subplots()
    ca_df["Total Fwd Packets"].plot(kind="hist", ax=ax)
    st.pyplot(fig)
    plt.close(fig)
    ca_df["Total Fwd Packets"] = ca_df["Total Fwd Packets"].fillna(
        ca_df["Total Fwd Packets"].median()
    )
    st.write(
        "Since its heavily right skewed ,filling median keeps the real realistic without skewing the model"
    )

    st.dataframe(ca_df["Total Length of Fwd Packets"].describe())
    fig, ax = plt.subplots()
    ca_df["Total Length of Fwd Packets"].plot(kind="hist", ax=ax)
    st.pyplot(fig)
    plt.close(fig)
    ca_df["Total Length of Fwd Packets"] = ca_df["Total Length of Fwd Packets"].fillna(
        ca_df["Total Length of Fwd Packets"].median()
    )
    st.write(
        "Since its heavily right skewed ,filling median keeps the real realistic without skewing the model"
    )

    st.dataframe(ca_df["Fwd Packet Length Max"].describe())
    fig, ax = plt.subplots()
    ca_df["Total Length of Fwd Packets"].plot(kind="hist", ax=ax)
    st.pyplot(fig)
    plt.close(fig)
    ca_df["Fwd Packet Length Max"] = ca_df["Fwd Packet Length Max"].fillna(
        ca_df["Fwd Packet Length Max"].median()
    )
    st.write(
        "Since its heavily right skewed ,filling median keeps the real realistic without skewing the model"
    )

    st.dataframe(ca_df["Fwd Packet Length Min"].describe())
    fig, ax = plt.subplots()
    ca_df["Fwd Packet Length Min"].plot(kind="hist", ax=ax)
    st.pyplot(fig)
    plt.close(fig)
    ca_df["Fwd Packet Length Min"] = ca_df["Fwd Packet Length Min"].fillna(
        ca_df["Fwd Packet Length Min"].median()
    )
    st.write(
        "Since its heavily right skewed ,filling median keeps the real realistic without skewing the model"
    )

    st.dataframe(ca_df["Fwd Packet Length Mean"].describe())
    fig, ax = plt.subplots()
    ca_df["Fwd Packet Length Mean"].plot(kind="hist", ax=ax)
    st.pyplot(fig)
    plt.close(fig)
    ca_df["Fwd Packet Length Mean"] = ca_df["Fwd Packet Length Mean"].fillna(
        ca_df["Fwd Packet Length Mean"].median()
    )
    st.write(
        "Since its heavily right skewed ,filling median keeps the real realistic without skewing the model"
    )

    st.dataframe(ca_df["Fwd Packet Length Std"].describe())
    fig, ax = plt.subplots()
    ca_df["Fwd Packet Length Std"].plot(kind="hist", ax=ax)
    st.pyplot(fig)
    plt.close(fig)
    ca_df["Fwd Packet Length Std"] = ca_df["Fwd Packet Length Std"].fillna(
        ca_df["Fwd Packet Length Std"].median()
    )
    st.write(
        "Since its heavily right skewed ,filling median keeps the real realistic without skewing the model"
    )

    st.write("Cleaned data")
    st.dataframe(ca_df.isnull().mean() * 100)

    st.header("Univariate Analysis")

    st.subheader("Categorical Feature Distribution")
    ca_df["Attack Type"].value_counts()
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.countplot(
        data=ca_df,
        y="Attack Type",
        hue="Attack Type",
        order=ca_df["Attack Type"].value_counts().index,
        palette="viridis",
        legend=False,
        ax=ax,
    )
    ax.set_title("Attack Type Distribution")
    ax.set_xlabel("Count")
    ax.set_ylabel("Attack Type")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Numerical Feature Distribution ")

    num_cols = ca_df.select_dtypes(include=[np.number]).columns.tolist()
    selected_col = st.selectbox("Select a numerical feature:", num_cols)

    fig, axes = plt.subplots(1, 2, figsize=(12, 3))
    sns.histplot(ca_df[selected_col], bins=40, ax=axes[0], color="steelblue")
    axes[0].set_title(f"{selected_col} - Histogram")
    sns.boxplot(x=ca_df[selected_col], ax=axes[1], color="coral")
    axes[1].set_title(f"{selected_col} - Boxplot")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.header("Insights")
    st.write("Destination port:2,30,000 records fall into very first histogram bins and its heavily right skewed")
    st.write("Flow duration:1,80,000 in bin near 0.0microseconds,spikes between 0.8-1.0microseconds")
    st.write("Fwd packets:Most fwd packets are right skewed,most of the records fall in the first bin")
    st.write("Bwd packets:Most bwd packets are right skewed,Over 1,75,000 records sits in the first histogram bin")
    st.write("Flow bites:All 3,00,00 flows fall into the first bin near 0,it has ouliers so median imputation is done")
    st.write("Flow Packets:It is right skewed distribution of average of inter-arrival time between packets.Almost 2,20,000 records sit in the first bin 0.0 microseconds")
    st.write("Fwd IAT:It shows bimodal distribution with wide interquartile spread and 0 outlier")
    st.write("Bwd IAT:It is a right skewed distribution,where vast variety of network flows have low backward packets")
    st.write("Attack Type:This horizontal bar shows severe class imbalance across 7 categories.Normal,Dos,DDos,port scanning have high records,brute force,web attacks,bots have low records compared to the other 4.")
    
    st.header("Bivariate Analysis")
    st.subheader("Attack Type vs Numerical Features")

    cat_num_columns = [
        ("Attack Type", "Destination Port"),
        ("Attack Type", "Flow Duration"),
        ("Attack Type", "Total Fwd Packets"),
        ("Attack Type", "Fwd Packet Length Max"),
        ("Attack Type", "Bwd Packet Length Max"),
        ("Attack Type", "Packet Length Std"),
        ("Attack Type", "Flow Packets/s"),
        ("Attack Type", "Flow IAT Mean"),
        ("Attack Type", "Init_Win_bytes_forward"),
        ("Attack Type", "PSH Flag Count"),
    ]
    features = [y for _, y in cat_num_columns]
    selected_y = st.selectbox("Select a feature to compare by Attack Type:", features)

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.boxplot(
        x="Attack Type",
        y=selected_y,
        hue="Attack Type",
        data=ca_df,
        palette="viridis",
        legend=False,
        showfliers=False,
        ax=ax,
    )

    ax.set_title(f"Attack Type vs {selected_y}")
    ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("One-Way ANOVA Feature Selection Results")

    anova_results = []

    for x, y in cat_num_columns:
        groups = [group[y].dropna().values for _, group in ca_df.groupby(x)]
        f_stat, p_val = f_oneway(*groups)

    anova_results.append(
        {
            "Categorical (X)": x,
            "Numerical (Y)": y,
            "F_Score": round(float(f_stat), 2),
            "P_Value": float(p_val),
            "Significant?": "Yes (p < 0.05)" if p_val < 0.05 else "No",
        }
    )

    anova_df = (
        pd.DataFrame(anova_results)
        .sort_values(by="F_Score", ascending=False)
        .reset_index(drop=True)
    )

    st.dataframe(anova_df, use_container_width=True, hide_index=True)

    st.header("Insights")
    st.write("Attack Type vs Destination Port:Port Scanning shows a broad interquartile box from roughly port 1,000 to 8,200, Bots distribution is compressed into a flat line,DoS, DDoS, Brute Force, and Web Attacks cluster near port zero,Normal Traffic stays within standard low ports")
    st.write("Attack Type vs Total Fwd Packets :Brute Force sends the highest volume of forward packets,Port Scanning appears as a flat line,DoS traffic sits between 5 and 8 packets,Normal Traffic, Bots, DDoS, and Web Attacks stay consistently low")
    st.write("Attack Type vs Bwd Packet Length Max:DDoS shows the largest and widest backward packet sizes,DoS maintains consistently high backward packet sizes,Brute Force exhibits a moderate response size,Port Scanning, Web Attacks, Normal Traffic, and Bots stay near zero")
    st.write("Attack Type vs Packet Length Std:DDoS shows the widest packet-size variation,DoS maintains consistently high packet-size variance,Port Scanning and Web Attacks have zero variance,sit completely flat at 0 bytes because they transmit uniform")
    st.write("Attack Type vs Flow Packets:Port Scanning exhibits the highest sustained packet rate,Normal Traffic maintains moderate packet rates,DoS, DDoS, Brute Force, and Web Attacks sit flat near zero")
    st.write("Attack Type vs Flow IAT:DoS exhibits the longest packet inter-arrival delays,DDoS shows wide timing variability,Web Attacks maintain a distinct, narrow delay band,Port Scanning, Normal Traffic, Bots, and Brute Force cluster near zero")
    st.write("Attack Type vs PSH Flag Count:Port Scanning, Brute Force, and Web Attacks always set the PSH flag,these three classes appear as flat lines fixed at 1.0,DoS attacks never set the PSH flag sits completely flat at 0.0,Normal Traffic, Bots, and DDoS span both states")
    st.write("Attack Type vs Init_Win_bytes:Brute Force and Web Attacks use a fixed high TCP window,Port Scanning spans the widest window range,DoS advertises a near-zero initial window,Normal Traffic, Bots, and DDoS share a standard baseline")
    
    st.subheader("Numerical Feature Relationships")

    num_num_columns = [
        ("Flow Duration", "Total Fwd Packets"),
        ("Packet Length Mean", "Packet Length Std"),
        ("Flow IAT Mean", "Flow Packets/s"),
        ("Fwd Packet Length Max", "Bwd Packet Length Max"),
        ("Init_Win_bytes_forward", "Init_Win_bytes_backward"),
        ("Destination Port", "Flow Duration"),
    ]

    pair_labels = [f"{x} vs {y}" for x, y in num_num_columns]
    selected_pair = st.selectbox("Select a feature pair:", pair_labels)

    x, y = num_num_columns[pair_labels.index(selected_pair)]

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.scatterplot(
        x=x,
        y=y,
        hue="Attack Type",
        data=ca_df,
        palette="tab10",
        alpha=0.5,
        s=20,
        edgecolor=None,
        ax=ax,
    )
    ax.set_xscale("symlog")
    ax.set_yscale("symlog")
    ax.set_title(f"{x} vs {y} (Log Scale)")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    cols = list(set([c for pair in num_num_columns for c in pair]))

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(ca_df[cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    ax.set_title("Feature Correlation Matrix")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Insights")
    st.write("Flow Duration vs Total Fwd Packets: A dense horizontal line sits right at 1 forward packet across durations from 10⁰ up to 10⁸ microseconds. Port Scanning (purple) dominates the short-duration left side (10⁰–10³ µs) with rapid 1-packet probes, while Normal Traffic (blue) extends further right for single-packet keep-alive or background pings.")
    st.write("Packet Length Mean vs Packet Length Std:Strong positive correlation along the main diagonal,Packet Length Std rises proportionally with Packet Length Mean from 10¹ up to 10³ bytes.DoS (orange) and DDoS (red) concentrate heavily in the upper-right corner")
    st.write("Flow IAT Mean vs Flow Packets:It reveals a near-perfect inverse linear relationship across the seven traffic classes,")
    st.write("Fwd Packet Length Max vs Bwd Packet Length Max:The largest outgoing request packet against the largest incoming server response packet,DDoS (red) forms a sharp vertical column,A horizontal line sits flat at 0 on the vertical axis")
    st.write("Init_Win_bytes_forward vs Init_Win_bytes_backward:It compares the initial TCP window sizes advertised by both the client and the server,A solid horizontal band sits at -10⁰ (-1) on the vertical axis across forward window sizes from 0 to 10⁴ bytes,A second horizontal line sits right at 0")
    
    st.write("Correlation Heatmap:Packet Length Std, Bwd Packet Length Max, and Packet Length Mean share near-perfect positive correlations (0.98, 0.96, and 0.92). Flow Duration shows a moderate positive correlation with Bwd Packet Length Max (0.50), Packet Length Std (0.44), and Packet Length Mean (0.42). Longer connections (such as DoS/DDoS sessions) tend to accumulate larger maximum response packets over time.Total Fwd Packets, Init_Win_bytes_forward, and Init_Win_bytes_backward show near-zero linear correlations (-0.14 to 0.17).Destination Port correlates negatively with packet sizes (-0.23 to -0.25)")
    
    st.subheader("Multivariate Correlation Heatmap")

    top_features = [
        "Destination Port",
        "Flow Duration",
        "Total Fwd Packets",
        "Fwd Packet Length Max",
        "Bwd Packet Length Max",
        "Packet Length Mean",
        "Packet Length Std",
        "Flow Packets/s",
        "Flow IAT Mean",
        "Init_Win_bytes_forward",
        "PSH Flag Count",
    ]

    fig, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(
        ca_df[top_features].corr(),
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title(
        "Multivariate Correlation Heatmap of Key Network Features",
        fontsize=14,
        fontweight="bold",
    )
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.header("Multivariate Insight")
    st.write("Multivariate Correlation Heatmap of Key Network Features resolves the overlapping text issue completely and reveals clear feature, Bwd Packet Length Max, Packet Length Mean, and Packet Length Std share near-perfect positive correlations (0.98, 0.96, and 0.92).PSH Flag Count and ACK Flag Count show the strongest negative correlation on the heatmap (-0.69), while PSH Flag Count correlates positively with Init_Win_bytes_forward (0.60).Flow Duration correlates strongly with Flow IAT Mean (0.65) and moderately with packet-size metrics (0.42 to 0.50).Total Fwd Packets shows near-zero linear correlation (-0.00 to 0.01) with every other feature on the grid")


# =====================================================
# TAB 3 - MODEL PERFORMANCE
# =====================================================

with tab3:
    st.header("Feature Selection")
    st.write(
        "•Isolated Attack Type as the target variable (y) and retained the remaining columns as predictive features (X)."
        "• Applied encoding to the target column because machine learning models require numerical representations rather than raw text labels."
        "• Selected LabelEncoder to convert the seven distinct attack classes into integer values (0 through 6), making the target compatible with multi-class classification algorithms."
    )
    x = ca_df.drop(["Attack Type"], axis=1)
    y = ca_df["Attack Type"]

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    st.header("Train Test Split")

    x_train, x_test, y_train, y_test = train_test_split(
        x, y_encoded, test_size=0.2, random_state=42
    )

    st.write("Shapes:", x_train.shape, x_test.shape, y_train.shape, y_test.shape)

    st.header("Model Building - Random Forest")

    model_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("var_filter", VarianceThreshold(threshold=0.0)),
            (
                "selector",
                SelectFromModel(
                    RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1),
                    threshold="median",
                ),
            ),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=100,
                    random_state=42,
                    n_jobs=-1,
                    class_weight="balanced",
                ),
            ),
        ]
    )

    components.html(estimator_html_repr(model_pipeline), height=450, scrolling=True)

    if st.button("Train Pipeline"):
        with st.spinner("Fitting pipeline on training data..."):
            model_pipeline.fit(x_train, y_train)
            st.session_state["trained_pipeline"] = model_pipeline
            st.success("Pipeline trained successfully!")

    if "trained_pipeline" in st.session_state:
        trained_rf = st.session_state["trained_pipeline"]
        y_pred = trained_rf.predict(x_test)

        st.write("**Accuracy:**", accuracy_score(y_test, y_pred))
        st.write("**Macro F1-Score:**", f1_score(y_test, y_pred, average="macro"))
        st.text(classification_report(y_test, y_pred, target_names=le.classes_))
        st.subheader("Confusion Matrix")
        st.write(
            "A confusion matrix is a summary table that compares your model's predicted attack labels against the actual true labels, showing exactly where your model got confused"
        )
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(10, 8))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=le.classes_)
        disp.plot(cmap="Blues", ax=ax, xticks_rotation=45, values_format="d")
        plt.title("Cyber Attack Classification (RF) - Confusion Matrix")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.header("Model Building - XGBoost")

    xgb_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("var_filter", VarianceThreshold(threshold=0.0)),
            (
                "selector",
                SelectFromModel(
                    XGBClassifier(
                        n_estimators=50,
                        random_state=42,
                        n_jobs=-1,
                        eval_metric="mlogloss",
                    ),
                    threshold="median",
                ),
            ),
            (
                "classifier",
                XGBClassifier(
                    n_estimators=100,
                    max_depth=6,
                    random_state=42,
                    n_jobs=-1,
                    eval_metric="mlogloss",
                ),
            ),
        ]
    )
    components.html(estimator_html_repr(xgb_pipeline), height=450, scrolling=True)
    if st.button("Train XGBoost Pipeline"):
        with st.spinner("Fitting XGBoost pipeline on training data..."):
            sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)
            xgb_pipeline.fit(x_train, y_train, classifier__sample_weight=sample_weights)
            xgb_artifacts = {
                "model": xgb_pipeline,
                "label_encoder": le,
                "feature_cols": list(x_train.columns),
                "medians": x_train.median().to_dict(),
                "X_test_sample": x_test.iloc[:100],
                "y_test_sample": le.inverse_transform(y_test[:100]),
        }
            with open("xgb_cyber_model.pkl", "wb") as f:
                pickle.dump(xgb_artifacts, f)
            st.session_state["trained_xgb_pipeline"] = xgb_pipeline
            st.success("XGBoost pipeline trained successfully!")

        if "trained_xgb_pipeline" in st.session_state:
            trained_xgb = st.session_state["trained_xgb_pipeline"]
            y_pred_xgb = trained_xgb.predict(x_test)

        st.write("**Accuracy:**", accuracy_score(y_test, y_pred_xgb))
        st.write("**Macro F1-Score:**", f1_score(y_test, y_pred_xgb, average="macro"))
        st.text(classification_report(y_test, y_pred_xgb, target_names=le.classes_))

        st.subheader("Confusion Matrix (XGBoost)")
        cm_xgb = confusion_matrix(y_test, y_pred_xgb)
        fig_xgb, ax_xgb = plt.subplots(figsize=(10, 8))
        disp_xgb = ConfusionMatrixDisplay(
            confusion_matrix=cm_xgb, display_labels=le.classes_
        )
        disp_xgb.plot(cmap="Blues", ax=ax_xgb, xticks_rotation=45, values_format="d")
        plt.title("Cyber Attack Classification (XGBoost) - Confusion Matrix")
        plt.tight_layout()
        st.pyplot(fig_xgb)
        plt.close(fig_xgb)
    else:
        st.info(
            "Click 'Train XGBoost Pipeline' above to view Accuracy, F1-Score, and"
            " Confusion Matrix."
        )


# =====================================================
# TAB 4 - Evaluation Metrics
# =====================================================

with tab4:
    st.header("🔍 Live Cyber Attack Prediction (XGBoost)")
    if not os.path.exists("xgb_cyber_model.pkl"):
        st.info(
            "Please go to **Tab 3 (Model Performance)** and click **Train XGBoost"
            " Pipeline** first."
        )
        st.stop()
    with open("xgb_cyber_model.pkl", "rb") as f:
            data = pickle.load(f)
    model = data["model"]
    le = data["label_encoder"]
    feature_cols = data["feature_cols"]
    medians = data["medians"]
    X_sample = data["X_test_sample"]
    y_sample = data["y_test_sample"]

    mode = st.radio("Input Mode:", ["Pick Test Sample", "Manual Entry"])
    user_input = medians.copy()
    actual_label = None 

    if mode == "Pick Test Sample":
        idx = st.selectbox("Select sample row:", range(len(X_sample)))
        user_input = X_sample.iloc[idx].to_dict()
        actual_label = y_sample[idx]
        st.write("Actual Label:", actual_label) 
    else:
        for col in feature_cols[:6]: 
            user_input[col] = st.number_input(col, value=float(medians[col])) 
    if st.button("Predict"):
        input_df = pd.DataFrame([user_input])[feature_cols]
        pred = model.predict(input_df)[0]
        pred_label = le.inverse_transform([pred])[0]
        probs = model.predict_proba(input_df)[0]

        normal_idx = list(le.classes_).index("Normal Traffic")
        risk_score = round(float((1 - probs[normal_idx]) * 100), 2)

        if risk_score >= 80:
            risk_status = "🔴 High Risk"
        elif risk_score >= 40:
            risk_status = "🟠 Medium Risk"
        else:
            risk_status = "🟢 Low Risk"
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric(
                label="Actual Attack Type",
                value=actual_label if actual_label is not None else "Manual Input",
      )
        with col2:
            st.metric(
                label="Predicted Attack Type",
                value=pred_label,
                delta=(
                    ("✅ Match" if pred_label == actual_label else "❌ Mismatch")
              if actual_label is not None
              else None
          ),
          delta_color="normal" if pred_label == actual_label else "inverse",
            )
        with col3:
            st.metric(
                label="Threat Risk Score",
                value=f"{risk_score:.2f}%",
                delta=risk_status,
                delta_color="inverse" if risk_score >= 40 else "normal",
      )   
        st.progress(min(int(risk_score), 100))

        

        prob_df = pd.DataFrame(
        {"Attack Type": le.classes_, "Probability (%)": probs * 100}
    )
        st.dataframe(prob_df)  
                


    
        

    st.header("Model Comparison: Random Forest vs. XGBoost")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(
            label="Total Mistakes (XGBoost)",
            value="43",
            delta="-61 errors vs. RF (58.7% drop)",
            delta_color="inverse",
        )
    with col2:
        st.metric(
            label="Missed Attacks (XGBoost)",
            value="2",
            delta="-22 missed vs. RF",
            delta_color="inverse",
        )
    with col3:
        st.metric(
            label="Web Attack False Alarms",
            value="0",
            delta="-28 false alarms vs. RF",
            delta_color="inverse",
        )
    comparison_data = {
        "Comparison Area": [
            "Correct Predictions",
            "Total Mistakes",
            "Missed Attacks (Predicted as Normal)",
            "False Alarms (Normal Predicted as Attack)",
            "Web Attacks Performance",
            "DoS & DDoS Performance",
        ],
        "Random Forest": [
            "59,896 / 60,000",
            "104",
            "24 attacks missed",
            "60 false alarms",
            "433 caught / 28 false alarms",
            "25 total errors",
        ],
        "XGBoost (Winner)": [
            "59,957 / 60,000",
            "43",
            "2 attacks missed",
            "27 false alarms",
            "435 caught / 0 false alarms",
            "2 total errors",
        ],
        "Simple Explanation": [
            "XGBoost got 61 more predictions right out of 60,000 rows.",
            "XGBoost cut overall errors by 58.7%.",
            (
                "Biggest security win: Random Forest let 24 attacks sneak past"
                " as safe traffic; XGBoost only missed 2."
            ),
            (
                "XGBoost cut fake alerts in half, meaning fewer innocent users"
                " get blocked."
            ),
            (
                "Random Forest frequently confused normal browsing with Web"
                " Attacks; XGBoost fixed this completely."
            ),
            (
                "XGBoost detected 99.99% of flooding attacks, missing only 1"
                " DDoS and 1 DoS flow."
            ),
        ],
    }

    df_comparison = pd.DataFrame(comparison_data)

    st.subheader("Detailed Performance Breakdown")
    st.table(df_comparison.set_index("Comparison Area"))

    st.success(
        "**Final Conclusion:** XGBoost outperforms Random Forest across every"
        " security metric, cutting missed cyber attacks from 24 down to 2 and"
        " eliminating false alarms on Web Attacks."
    )
