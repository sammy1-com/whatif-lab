# whatif-lab

A model score tells you little about why it predicts what it does. Pick a column, train a random forest, see which inputs matter, then move them and watch the prediction change.

![whatif-lab](docs/screenshot.jpg)

## Run it

```
pip install -r requirements.txt
streamlit run app.py
```

- Importance is permutation importance on held-out rows. It is a hint, not causation.
- The demo is scikit-learn's diabetes data, where the model is only mildly useful (R2 around 0.26).
