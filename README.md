# 🎓 Ontario Education Equity Analyser

![Python](https://img.shields.io/badge/Python-3.9+-blue)
![LangChain](https://img.shields.io/badge/LangChain-0.2-green)
![Streamlit](https://img.shields.io/badge/Streamlit-1.50+-red)
![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4o--mini-purple)
![License](https://img.shields.io/badge/License-MIT-yellow)

An AI-powered tool that lets Ontario school board policy makers query
Grade 6 reading achievement data conversationally — built on original
research covering 4,726 schools across 321 municipalities.

## 🖥️ Demo

![App Screenshot](screenshots/ask_the_data_tab.png)
![App Screenshot](screenshots/visualization_tab.png)
![App Screenshot](screenshots/vis_tab.png)


**Live app:** [ontario-equity-analyser.streamlit.app](https://ontario-equity-analyser.streamlit.app)---

## 🔍 What It Does

Ask plain-English questions about Ontario school performance and get
data-grounded answers in seconds:

- *"Which schools have the lowest reading scores?"*
- *"Which municipalities have high low-income rates and low achievement?"*
- *"What does the research say about parental education and outcomes?"*
- *"Which boards show the largest reading-math performance gap?"*

---

## 🏗️ Architecture

```
User Question
    ↓
Question Router
  ├── Ranking question → the AI reads what is asked (place, measure, order),
  │   then Pandas sorts and filters the dataset itself
  └── Conceptual query → RAG Pipeline
          ↓
      Chroma Vector Store (3,101 schools embedded)
          ↓
      LangChain + GPT-4o-mini
          ↓
      Grounded Answer → Streamlit Chat UI
```

The hybrid approach uses **pandas for numeric ranking queries**
(where vector similarity search underperforms) and **RAG for
conceptual questions** (where semantic retrieval excels).

---

## 📊 Research Background

Built on original statistical research:
**"The Impact of Socioeconomic Factors on Grade 6 Reading Achievement
in Ontario"** — Manal Saleh Al Adlouni, June 2025

**Dataset:** 2023–24 EQAO school performance + 2021 Canada Census
**Scope:** 4,726 schools · 321 municipalities · OLS regression analysis

**Key findings (study of June 2025, corrected December 2026):**
- Low-income rates: strongest predictor (r = -0.31)
- Parental education: second strongest (r = -0.27)
- Each 10pp increase in low-income ≈ 4.7pt drop in reading scores
- Population density: minimal impact (R² = 0.002)
- Model explains 13% of achievement variance (R² = 0.134)

📄 [Full research repo](https://github.com/msadlouni-lab/ontario-educational-equity-analysis)

---

## ⚙️ Setup

**Prerequisites:** Python 3.9+, OpenAI API key

```bash
# 1. Clone the repo
git clone https://github.com/msadlouni-lab/equity-rag-app
cd equity-rag-app

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add your OpenAI API key
echo "OPENAI_API_KEY=your-key-here" > .env

# 4. Only if research_data_clean.csv changed: rebuild the search data
python vector_store_research.py

# 5. Launch the app
python -m streamlit run app_research.py
```

🔗 Live app: ontario-equity-analyser.streamlit.app

📂 GitHub: github.com/msadlouni-lab/equity-rag-app
---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| LLM | GPT-4o-mini (OpenAI) |
| Embeddings | text-embedding-3-small |
| Vector store | Chroma |
| Orchestration | LangChain |
| UI | Streamlit |
| Data | Pandas + EQAO CSV |
| Language | Python 3.9 |

---

## 📁 Project Structure

```
equity-rag-app/
├── app_research.py          # Streamlit UI + routing logic
├── data_lookup.py           # Ranking answers, sorted from the dataset
├── vector_store_research.py # Prepares and loads the search data (Chroma)
├── search_data.npz         # Saved embeddings, for a faster start
├── prepare_research_data.py # Cleans raw research data
├── research_data_clean.csv  # Processed dataset (3,101 schools)
├── assets/                 # Adlounify logo files
├── .streamlit/config.toml  # Adlounify colours
├── requirements.txt
└── screenshots/
    └── app_demo.png
```

---

## 👩‍💻 Author

**Manal Saleh Al Adlouni**
M.S. Data Science & AI — University of London
[GitHub](https://github.com/msadlouni-lab) ·
[Research Repo](https://github.com/msadlouni-lab/ontario-educational-equity-analysis)
