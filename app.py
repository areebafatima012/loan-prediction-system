import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sb
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

# Page Config
st.set_page_config(page_title="Loan Prediction System", page_icon="🏦", layout="wide")

# Custom CSS
st.markdown("""
<style>
.main {
    background-color: #f5f7fa;
}
h1 {
    color: #2c3e50;
}
.stButton>button {
    background-color: #27ae60;
    color: white;
    font-size: 18px;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

# Title
st.title("🏦 Loan Eligibility Prediction System")
st.markdown("### 💡 Smart ML-Based Loan Approval System")

# Sidebar
st.sidebar.title("📌 Navigation")
option = st.sidebar.radio("Go to", ["Dashboard", "Prediction"])

# Load Data
df = pd.read_csv("loan_data.csv")

# Data Cleaning
df['LoanAmount'] = df['LoanAmount'].fillna(df['LoanAmount'].mean())
df = df.drop('Loan_ID', axis=1)

# Encoding
le = LabelEncoder()
for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = le.fit_transform(df[col])

# Split
X = df.drop('Loan_Status', axis=1)
y = df['Loan_Status']

X_train, X_val, Y_train, Y_val = train_test_split(X, y, test_size=0.2, random_state=10)

# Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)

# Model
model = SVC(kernel='rbf')
model.fit(X_train, Y_train)

# ================= DASHBOARD =================
if option == "Dashboard":

    st.subheader("📊 Dataset Overview")

    col1, col2 = st.columns(2)

    with col1:
        if st.checkbox("Show Dataset"):
            st.dataframe(df.head())

    with col2:
        st.write("### Statistics")
        st.write(df.describe())

    # Charts
    st.subheader("📈 Visualizations")

    col3, col4 = st.columns(2)

    with col3:
        st.write("#### 🥧 Loan Status")
        temp = df['Loan_Status'].value_counts()
        fig1, ax1 = plt.subplots()
        ax1.pie(temp.values, labels=temp.index, autopct='%1.1f%%')
        st.pyplot(fig1)

    with col4:
        st.write("#### 🔥 Correlation Heatmap")
        fig2, ax2 = plt.subplots()
        sb.heatmap(df.corr(), annot=True, cmap="coolwarm")
        st.pyplot(fig2)

    # Performance
    st.subheader("📈 Model Performance")

    train_roc = roc_auc_score(Y_train, model.predict(X_train))
    val_roc = roc_auc_score(Y_val, model.predict(X_val))

    col5, col6 = st.columns(2)
    col5.metric("Training Score", f"{train_roc:.2f}")
    col6.metric("Validation Score", f"{val_roc:.2f}")

    # Confusion Matrix
    st.subheader("🔲 Confusion Matrix")
    cm = confusion_matrix(Y_val, model.predict(X_val))
    fig3, ax3 = plt.subplots()
    sb.heatmap(cm, annot=True, fmt='d', cmap="Blues")
    st.pyplot(fig3)

# ================= PREDICTION =================
elif option == "Prediction":

    st.subheader("🔍 Enter Details for Prediction")

    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        married = st.selectbox("Married", ["No", "Yes"])

    with col2:
        income = st.number_input("Applicant Income", min_value=0)
        loan_amount = st.number_input("Loan Amount", min_value=0)

    input_data = pd.DataFrame([[gender, married, income, loan_amount]],
                              columns=['Gender', 'Married', 'ApplicantIncome', 'LoanAmount'])

    # Encode input
    for col in input_data.columns:
        if input_data[col].dtype == 'object':
            input_data[col] = le.fit_transform(input_data[col])

    input_data = scaler.transform(input_data)

    if st.button("🚀 Predict Loan Status"):

        prediction = model.predict(input_data)

        if prediction[0] == 1:
            st.success("✅ Loan Approved 🎉")
            st.balloons()
        else:
            st.error("❌ Loan Rejected")
