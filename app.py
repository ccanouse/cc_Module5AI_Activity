import numpy as np
import pandas as pd
import streamlit as st


st.set_page_config(page_title="Lending Decision Cost Dashboard", layout="wide")


@st.cache_data
def load_scored_data():
    return pd.read_csv("data/m5_key_holdout_scored.csv")


def format_currency(amount):
    rounded_amount = int(np.rint(amount))
    if rounded_amount < 0:
        return f"-${abs(rounded_amount):,}"
    return f"${rounded_amount:,}"


def evaluate_threshold(actual_default, predicted_default_probability, threshold, costs):
    # Applicants at or above the threshold are rejected; the rest are approved.
    rejected = predicted_default_probability >= threshold
    approved = ~rejected

    # With Default=1 as the positive class, these masks define the four outcomes.
    tp = int(np.count_nonzero(rejected & actual_default))
    fn = int(np.count_nonzero(approved & actual_default))
    tn = int(np.count_nonzero(approved & ~actual_default))
    fp = int(np.count_nonzero(rejected & ~actual_default))
    total_applicants = len(actual_default)

    # Sum outcome costs and divide by the full applicant count for average cost.
    average_cost = (
        costs["fn"] * fn
        + costs["tp"] * tp
        + costs["tn"] * tn
        + costs["fp"] * fp
    ) / total_applicants

    return {
        "tp": tp,
        "fn": fn,
        "tn": tn,
        "fp": fp,
        "average_cost": average_cost,
        "approval_rate": np.count_nonzero(approved) / total_applicants,
    }


st.title("Lending Decision Cost Dashboard")
st.caption(
    "Evaluate how the rejection threshold and outcome costs affect lending decisions."
)

try:
    data = load_scored_data()
except FileNotFoundError:
    st.error("Required scored data file not found: data/m5_key_holdout_scored.csv")
    st.stop()

required_columns = [
    "LoanID",
    "Default",
    "p_default",
    "LoanAmount",
    "CreditScore",
    "Income",
    "LoanPurpose",
]
missing_columns = [column for column in required_columns if column not in data.columns]
if missing_columns:
    st.error(f"The scored data file is missing required columns: {', '.join(missing_columns)}")
    st.stop()

if data.empty:
    st.error("The scored data file contains no applicants.")
    st.stop()

actual_default = data["Default"].to_numpy() == 1
predicted_default_probability = data["p_default"].to_numpy()

st.sidebar.header("Decision settings")
threshold = st.sidebar.slider(
    "Rejection threshold",
    min_value=0.01,
    max_value=0.99,
    value=0.16,
    step=0.001,
    format="%.3f",
    help="Reject applicants whose predicted probability of default is at or above this value.",
)

st.sidebar.subheader("Cost per outcome")
st.sidebar.caption("Negative costs represent financial gains.")
fn_cost = st.sidebar.number_input(
    "FN - Missed default",
    value=15000.0,
    step=100.0,
    format="%.2f",
)
tp_cost = st.sidebar.number_input(
    "TP - Caught default",
    value=0.0,
    step=100.0,
    format="%.2f",
)
tn_cost = st.sidebar.number_input(
    "TN - Approved good loan",
    value=-3000.0,
    step=100.0,
    format="%.2f",
)
fp_cost = st.sidebar.number_input(
    "FP - Rejected good loan",
    value=0.0,
    step=100.0,
    format="%.2f",
)

costs = {"fn": fn_cost, "tp": tp_cost, "tn": tn_cost, "fp": fp_cost}
standard_results = evaluate_threshold(
    actual_default, predicted_default_probability, 0.50, costs
)
tuned_results = evaluate_threshold(
    actual_default, predicted_default_probability, 0.16, costs
)
selected_results = evaluate_threshold(
    actual_default, predicted_default_probability, threshold, costs
)

standard_column, tuned_column, selected_column = st.columns(3)
standard_column.metric(
    "Cost per applicant - Standard (0.50)",
    format_currency(standard_results["average_cost"]),
)
tuned_column.metric(
    "Cost per applicant - Tuned (0.16)",
    format_currency(tuned_results["average_cost"]),
)
selected_column.metric(
    f"Cost per applicant - Selected ({threshold:.3f})",
    format_currency(selected_results["average_cost"]),
)

st.subheader(f"Decision outcomes at threshold {threshold:.3f}")
matrix = pd.DataFrame(
    [
        [selected_results["tp"], selected_results["fn"]],
        [selected_results["fp"], selected_results["tn"]],
    ],
    index=["Defaulted (1)", "No default (0)"],
    columns=["Rejected", "Approved"],
)
st.caption("Rows show actual outcomes; columns show the lending decision.")
st.dataframe(matrix, use_container_width=True)
st.metric("Approval rate", f"{selected_results['approval_rate']:.1%}")
