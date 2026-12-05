"""Descriptive analytics of the prepared public CFPB complaint subset."""
import pandas as pd
import plotly.express as px
import streamlit as st

from bankassist.config import PROCESSED_COMPLAINTS_FILE
from ui.workspace import pagehead, band


@st.cache_data(show_spinner=False)
def load_complaints(path, modified_ns):
    frame = pd.read_csv(path, dtype={"Complaint ID": "string"}, low_memory=False)
    frame["Date received"] = pd.to_datetime(frame["Date received"], errors="coerce")
    return frame


def counts(frame, field, limit=None):
    values = frame[field].fillna("Not recorded").value_counts()
    if limit is not None:
        values = values.head(limit)
    return values.rename_axis(field).reset_index(name="Complaints")


def chart_counts(frame, field, color, limit=8):
    data = counts(frame, field, limit).sort_values("Complaints")
    fig = px.bar(data, x="Complaints", y=field, orientation="h", color_discrete_sequence=[color])
    fig.update_layout(height=285, margin=dict(l=0,r=10,t=8,b=0), yaxis_title=None,
                      xaxis_title="Complaint records", font_size=12)
    st.plotly_chart(fig, width="stretch")


def render_analytics():
    pagehead(
        "Public banking statistics",
        "Complaint Analytics",
        "Explore real consumer banking complaints and "
        "understand reported issues and response trends.",
    )

    st.markdown(
        """
        <div class="bank-overview">
            <strong>What can you learn here?</strong>
            <p>
                Explore which banking issues consumers report,
                how complaint volumes change over time,
                and how financial companies respond.
                Use the filters to focus on a particular
                banking product or month.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        path = PROCESSED_COMPLAINTS_FILE
        data = load_complaints(str(path), path.stat().st_mtime_ns)
        if data.empty:
            st.warning("The prepared complaint dataset is empty.")
            return
        products = sorted(data["Product"].dropna().unique().tolist())
        dated = data["Date received"].dropna()
        if dated.empty:
            st.error("No valid complaint receipt dates were found.")
            return
    except (OSError, ValueError, KeyError):
        st.error("Prepared complaint data is unavailable. Run scripts/inspect_data.py and the complaint preparation step.")
        return
        band(
        f"Dataset: {len(data):,} public complaint records "
        f"across {len(products)} banking product groups.",
        "gray",
    )

    st.caption(
        f"Source: US Consumer Financial Protection Bureau. "
        f"Prepared data period: "
        f"{dated.min():%B %Y} to {dated.max():%B %Y}."
    )

    with st.expander("About this dataset"):

        st.write(
            "This dashboard uses a prepared subset of the "
            "public CFPB Consumer Complaint Database."
        )

        st.write(
            "Complaint records describe issues reported "
            "by consumers. They do not independently establish "
            "that a financial institution committed an error."
        )

        st.write(
            "The dashboard contains descriptive statistics "
            "calculated directly from the dataset. "
            "It does not use generated complaint records."
        )

    st.subheader("Filter complaint records")

    st.caption(
        "Changing the filters updates the statistics "
        "and charts below."
    )

    left, right = st.columns([2, 1])
    with left:
        selected = st.multiselect("Banking product", products, default=products)
    with right:
        months = sorted(dated.dt.strftime("%Y-%m").unique())
        month = st.selectbox("Receipt month", ["All months", *months])
    filtered = data[data["Product"].isin(selected)]
    if month != "All months":
        filtered = filtered[filtered["Date received"].dt.strftime("%Y-%m") == month]
    if filtered.empty:
        st.info("No records match the selected filters.")
        return
    timely = filtered["Timely response?"].astype("string").str.strip().str.lower()
    known = timely.isin(["yes", "no"])
    rate = (timely.eq("yes").sum() / known.sum() * 100) if known.sum() else None
    a,b,c = st.columns(3)
    a.metric("Complaint records", f"{len(filtered):,}")
    b.metric("Timely response (reported)", f"{rate:.2f}%" if rate is not None else "Unknown")
    c.metric("Companies listed", f'{filtered["Company"].nunique():,}')
    st.caption(f"Timely-response denominator: {known.sum():,} records with Yes/No values; {len(filtered)-known.sum():,} unknown. Timely does not mean resolved in the consumer's favor.")
    overview, issues, records = st.tabs([
        "Complaint trends and responses",
        "Common banking problems",
        "Explore the data",
    ])
    with overview:
        st.write(
            "See when complaints were received and how "
            "companies reported responding to consumers."
        ) 
        left,right = st.columns(2)
        with left:
            st.markdown("**Monthly complaint receipts**")
            dates = filtered.dropna(subset=["Date received"])
            series = dates.groupby(dates["Date received"].dt.to_period("M")).size().rename("Complaints").reset_index()
            series["Month"] = series["Date received"].astype(str)
            fig = px.bar(series, x="Month", y="Complaints", color_discrete_sequence=["#087F75"])
            fig.update_layout(height=285, margin=dict(l=0,r=8,t=8,b=0), xaxis_title=None)
            st.plotly_chart(fig, width="stretch")
        with right:
            st.markdown("**Company responses to consumers**")
            chart_counts(filtered, "Company response to consumer", "#5145A6")
        st.caption("Month counts are preserved as recorded. Unusual volumes do not by themselves establish their cause.")
    with issues:
        st.write(
            "Compare the most frequently reported banking "
            "issues within the selected records. "
            "Higher complaint volume does not necessarily "
            "mean a product is less reliable."
        )
        left,right = st.columns(2)
        with left:
            st.markdown("**Most frequent reported issues (top 8)**")
            chart_counts(filtered, "Issue", "#163A63")
        with right:
            st.markdown("**Banking products**")
            chart_counts(filtered, "Product", "#087F75")
    with records:
        st.write(
            "Inspect a sample of the actual public records "
            "behind these statistics."
        )
        st.dataframe(filtered.head(100), hide_index=True, width="stretch")
        st.caption("First 100 matching public records. Complaint allegations are not independently verified findings.")
        st.download_button("Download filtered issue counts", counts(filtered, "Issue").to_csv(index=False), file_name="cfpb_filtered_issue_counts.csv", mime="text/csv")
    st.caption("Complaint volume is not a failure rate or company quality ranking: account and transaction exposure denominators are unavailable. No narrative text is included in the prepared subset.")
    st.link_button("Official CFPB complaint database", "https://www.consumerfinance.gov/data-research/consumer-complaints/")
