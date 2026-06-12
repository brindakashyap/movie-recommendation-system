# 🎬 Movie Recommendation System

A hybrid ML-powered movie recommender trained on the MovieLens 100k dataset.

**Live Demo →** https://your-link.hf.space

## Overview
This project combines two recommendation approaches:
- **Content-Based Filtering** — TF-IDF on genres & descriptions + cosine similarity
- **Collaborative Filtering** — Matrix Factorisation (SGD) on 100,836 real user ratings
- **Hybrid mode** — weighted blend (75% content + 25% CF)

## Tech Stack
Python · scikit-learn · Pandas · NumPy · Gradio

## Run Locally
pip install -r requirements.txt
python app.py

## Dataset
MovieLens Latest Small — https://grouplens.org/datasets/movielens/latest/
