
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    page_icon="📊",
    layout="wide"
)


st.markdown("""
<style>
.main {
    background-color: #F5F7FB;
}

h1 {
    color: #17365D;
}

h2, h3 {
    color: #24476B;
}

[data-testid="stMetric"] {
    background-color: #E8F0FE;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #B7C9E2;
}

[data-testid="stMetricLabel"] {
    color: #17365D !important;
}

[data-testid="stMetricValue"] {
    color: #17365D !important;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)


data = pd.read_csv("Segmented_Customers.csv")


cluster_names = {
    0: "Average Customers",
    1: "Premium Customers",
    2: "Enthusiastic Spenders",
    3: "Careful Customers",
    4: "Low Income - Low Spending"
}

cluster_details = {
    0: "These customers have moderate income and moderate spending behaviour.",

    1: "These customers have high income and high spending scores. "
       "They represent valuable customers with strong purchasing activity.",

    2: "These customers have lower income but high spending scores. "
       "They show a strong tendency to spend despite limited income.",

    3: "These customers have high income but low spending scores. "
       "They may prefer saving or making selective purchases.",

    4: "These customers have lower income and low spending scores. "
       "Their purchasing activity is relatively limited."
}

data["Segment"] = data["Cluster"].map(cluster_names)

st.title("📊 Customer Segmentation Dashboard")

st.subheader("Mall Customer Behaviour Analysis")

st.markdown("---")


st.sidebar.title("Dashboard Filters")

selected_cluster = st.sidebar.multiselect(
    "Select Customer Cluster",
    sorted(data["Cluster"].unique()),
    default=sorted(data["Cluster"].unique())
)

selected_gender = st.sidebar.multiselect(
    "Select Gender",
    sorted(data["Gender"].unique()),
    default=sorted(data["Gender"].unique())
)

filtered_data = data[
    (data["Cluster"].isin(selected_cluster)) &
    (data["Gender"].isin(selected_gender))
].copy()


st.subheader("Customer Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Customers",
    len(filtered_data)
)

col2.metric(
    "Average Age",
    round(filtered_data["Age"].mean(), 1)
    if not filtered_data.empty else 0
)

col3.metric(
    "Average Income",
    round(filtered_data["Annual Income (k$)"].mean(), 2)
    if not filtered_data.empty else 0
)

col4.metric(
    "Average Spending Score",
    round(filtered_data["Spending Score (1-100)"].mean(), 2)
    if not filtered_data.empty else 0
)

st.markdown("---")


if not filtered_data.empty:

    st.subheader("Gender Distribution")

    col1, col2 = st.columns(2)

    with col1:

        fig1, ax1 = plt.subplots()

        filtered_data["Gender"].value_counts().plot(
            kind="bar",
            ax=ax1
        )

        ax1.set_xlabel("Gender")
        ax1.set_ylabel("Number of Customers")
        ax1.set_title("Customers by Gender")

        st.pyplot(fig1, width="stretch")
        plt.close(fig1)

    with col2:

        fig2, ax2 = plt.subplots()

        cluster_counts = (
            filtered_data["Cluster"]
            .value_counts()
            .sort_index()
        )

        cluster_labels = [
            cluster_names[c] for c in cluster_counts.index
        ]

        ax2.pie(
            cluster_counts,
            labels=cluster_labels,
            autopct="%1.1f%%",
            startangle=90
        )

        ax2.set_title("Customer Cluster Distribution")

        st.pyplot(fig2, width="stretch")
        plt.close(fig2)

    st.markdown("---")


    st.subheader("Customer Segmentation Analysis")

    fig3, ax3 = plt.subplots(figsize=(10, 5))

    sns.scatterplot(
        data=filtered_data,
        x="Annual Income (k$)",
        y="Spending Score (1-100)",
        hue="Cluster",
        palette="Set1",
        s=90,
        ax=ax3
    )

    ax3.set_title("Customer Segments using K-Means")

    st.pyplot(fig3, width="stretch")
    plt.close(fig3)

    st.markdown("---")

    st.subheader("Number of Customers in Each Segment")

    cluster_chart = (
        filtered_data["Cluster"]
        .value_counts()
        .sort_index()
    )

    cluster_chart.index = [
        cluster_names[c] for c in cluster_chart.index
    ]

    st.bar_chart(cluster_chart)

    st.markdown("---")


    st.subheader("Customer Segment Descriptions")

    for cluster in sorted(filtered_data["Cluster"].unique()):

        st.info(
            f"Cluster {cluster}: {cluster_names[cluster]}\n\n"
            f"{cluster_details[cluster]}"
        )

    st.markdown("---")


    st.subheader("Customer Cluster Summary")

    summary = filtered_data.groupby("Cluster").agg({
        "Age": "mean",
        "Annual Income (k$)": "mean",
        "Spending Score (1-100)": "mean",
        "CustomerID": "count"
    })

    summary = summary.rename(
        columns={
            "CustomerID": "Number of Customers"
        }
    )

    summary["Customer Segment"] = summary.index.map(
        cluster_names
    )

    st.dataframe(
        summary.round(2),
        width="stretch"
    )

else:

    st.warning("No customers match the selected filters.")

st.markdown("---")


st.subheader("🔍 Search Customer by ID")

customer_id = st.number_input(
    "Enter Customer ID",
    min_value=int(data["CustomerID"].min()),
    max_value=int(data["CustomerID"].max()),
    step=1
)

if st.button("Search Customer"):

    customer_result = data[
        data["CustomerID"] == customer_id
    ]

    if not customer_result.empty:

        st.success("Customer Found!")

        st.dataframe(
            customer_result,
            width="stretch"
        )

    else:

        st.warning("Customer ID not found.")

st.markdown("---")

st.subheader("Download Customer Data")

csv = filtered_data.to_csv(
    index=False
).encode("utf-8")

st.download_button(
    label="Download Filtered Customer Data",
    data=csv,
    file_name="Filtered_Customers.csv",
    mime="text/csv"
)

st.markdown("---")

st.subheader("Customer Records")

st.dataframe(
    filtered_data,
    width="stretch"
)

st.markdown("---")
st.subheader("📌 Project Information")

st.write("""
**Project Title:** Customer Segmentation using K-Means Clustering

**Objective:** To identify different groups of mall customers
based on their annual income and spending scores.

**Dataset:** Mall Customers Dataset

**Algorithm:** K-Means Clustering

**Number of Clusters:** 5

**Programming Language:** Python

**Libraries Used:** Pandas, Matplotlib, Seaborn, Scikit-learn and Streamlit

**Application:** Interactive Customer Segmentation Dashboard

**Outcome:** The project identifies five customer segments
that can help businesses understand customer behaviour
and develop suitable marketing strategies.
""")

st.markdown("---")

st.caption(
    "Customer Segmentation Project | K-Means Clustering"
)
