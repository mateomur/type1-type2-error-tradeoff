# Type I vs Type II Error — Fraud Detection Threshold Trade-off

Type I and Type II error. I could recite the definitions in my sleep. I never
asked which one my models were actually choosing to make.

I once tuned a fraud detection model to 99% precision and called it a win.
I never asked how many real fraud cases slipped through to get there.

## The scenario

A bank scores every transaction for fraud risk. Set the threshold low, and
you catch almost everything — but you also flag a lot of legitimate
customers as fraudsters. Set it high, and legitimate customers stop getting
blocked — but real fraud starts slipping through undetected.

- **Type I error**: rejecting a true H0. A legitimate transaction, flagged as fraud.
- **Type II error**: failing to reject a false H0. A fraudulent transaction, waved through.

There is no threshold that eliminates both. Every decision to move it is a
decision about which mistake you're more willing to make — and for whom.

![Type I vs Type II Error](type1_type2_tradeoff.png)

**Left panel** — Two overlapping score distributions: legitimate transactions
(H0) and fraudulent transactions (H1). The decision threshold splits the
space. The Type I error zone is where legitimate transactions fall past the
threshold and get flagged. The Type II error zone is where fraudulent
transactions fall short of the threshold and get waved through.

**Right panel** — Moving the threshold traces a trade-off curve: Type I
error rate falls as Type II error rate rises, and vice versa. There is no
point on this curve where both errors are zero.

## Setup

- H0 (legitimate transaction risk score) ~ N(50, 15)
- H1 (fraudulent transaction risk score) ~ N(85, 15)
- Decision threshold = 65

## Run it

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python3 type1_type2_error.py
```

Generates `type1_type2_tradeoff.png` in the same directory.

## Stack

Python, matplotlib, scipy, numpy

---

Part of an ongoing series on returning to statistics fundamentals.
Follow along: [linkedin.com/in/mateomur](https://linkedin.com/in/mateomur)
