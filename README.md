# Water Revenue Dashboard

A simplified municipal office dashboard for water consumption anomaly review.

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Accepted dataset formats

1. Standard monthly format:
```text
account_id, suburb, property_type, month_1, month_2, ..., month_n
```

2. Wide meter-reading format:
```text
Property reference, Postal District, Jan-10, Feb-10, ..., Jun-15
```

## User flow

1. Upload Data
2. Review Data
3. Check Accounts
4. View Results
5. Download Audit List
