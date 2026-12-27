# Literature Review, 2023–2026

## Geopolitical Event-Aware Stock Market Prediction and Trading

**Prepared:** 26 November 2026  
**Scope:** 35 papers published between 2023 and 2026, all with a verifiable DOI, ACL Anthology ID, NeurIPS proceedings entry, or arXiv ID.  
**Method:** candidate papers were found through academic search, then every bibliographic record was checked against Crossref (for DOIs), OpenAlex (for abstracts and years) and the arXiv API (for preprints); abstracts were read to describe findings accurately. Publisher pages were used for venue confirmation.

> **What this document is.** A conceptual literature map for the project in this repository. It lists papers whose *ideas* overlap with the project's components and research question. It is not a citation search of this repository, and no paper here cites this student project.

---

## 1. The project being matched

The repository implements a seven-phase, simulation-only research prototype:

| Phase | Component | Implementation | What it does |
|---|---|---|---|
| 1 | Data ingestion | `src/stock_project/data/` | Downloads SPY daily OHLCV from Yahoo Finance (`yfinance`) and filters 5,930 HuffPost Politics headlines from the pinned `heegyu/news-category-dataset` revision, 2018–2022. |
| 2 | NLP baseline | `nlp/taxonomy.py`, `event_classifier.py`, `sentiment.py`, `classify_news.py` | Assigns one of six geopolitical event categories by keyword/rule priority and scores financial sentiment with a transparent lexicon. Evaluated on 200 human labels. |
| 3 | Market-only prediction | `features/technical_indicators.py`, `models/train_baseline.py` | Builds returns (1/5/20d), SMA ratios (10/50), RSI-14, volatility-20, volume ratio, range and gap; trains logistic regression with chronological train/validation/test splits. |
| 4 | Market + news prediction | `features/news_features.py`, `models/train_news_aware.py` | Adds 13 pre-cutoff news features over a 7-day lookback (counts by category, positive/negative/neutral counts, sentiment sum, days since last article, `no_news`) and compares the same model family with and without them. |
| 5 | Trading simulator | `trading/simulator.py` | Deterministic, long-only, whole-share, open-fill, close-mark simulation with 10 bps cost on buys and sells. |
| 6 | Reinforcement learning | `trading/gym_env.py`, `trading/train_rl.py` | Gymnasium `Discrete(3)` buy/sell/hold environment around the simulator; PPO from Stable-Baselines3, 50,000 timesteps, seeds 0–2. |
| 7 | Dashboard | `backend/app.py`, `frontend/index.html` | Read-only Flask API over saved CSV/JSON artifacts plus a React + Plotly dashboard. |

The project's stated research question is deliberately modest: **does adding structured geopolitical-news features improve next-session SPY direction prediction over a market-only baseline, on later unseen data?**

Its own reported results are negative or inconclusive:

* Rule classifier: **90.5% accuracy** but only **42.3% balanced accuracy** and **0.270 Cohen's κ** on 200 human labels — mostly an `other_or_uncertain` detector.
* Market-only: **0.506 balanced accuracy**; market + news: **0.514** — a **+0.008** change, with ROC-AUC falling by 0.007 on 182 held-out sessions.
* Momentum-5: **−33.13%** after 323 trades and 31,227.96 in costs.
* PPO mean return: **−4.94%**, seed range **+0.84% to −8.14%**, only one seed beating cash.

Those numbers define what the literature has to be compared against. A paper is only a fair positive counter-example if it tests a similar task under similar constraints; otherwise it is a design alternative, not a refutation.

---

## 2. How papers were selected

Inclusion criteria:

1. **Published 2023–2026** (the requested window).
2. **Verifiable venue or identifier** — peer-reviewed journal, peer-reviewed conference, ACL Anthology, NeurIPS proceedings, SSRN, or arXiv preprint. Preprints are labelled as such.
3. **At least one substantive idea in common** with the project: news/sentiment features for market prediction, geopolitical event extraction or risk, financial LLM pipelines, reinforcement-learning trading, transaction-cost simulation, or financial-ML evaluation.

A deliberate effort was made to include papers that **cut against** the project's weak results as well as papers that report strong positive results. A literature review that only cites successes would misrepresent the evidence.

**Verification.** Every DOI/ID in this document was resolved on 26 November 2026. Bibliographic metadata (authors, title, venue, year) was cross-checked against Crossref and OpenAlex. Abstract quotations are short excerpts from the published abstracts and are marked as such.

---

## 3. Coverage map

| Project element | Papers |
|---|---|
| News/sentiment features + market data | A1–A10, C1–C5, E3 |
| Technical indicators and session-level features | A1, A3, A5, A6, A7, B8, D6 |
| Fixed event taxonomy / event extraction | A8, B1–B5, B10 |
| Geopolitical risk and market response | B6–B10 |
| Logistic / linear baseline | A3, A5 |
| Market-only vs market+news comparison | A1, A2, A5, A6, A7, A9 |
| Single-index vs multi-asset prediction | A9, A10, C1, B7, D6 |
| PPO / Gymnasium simulator | D1–D6 |
| Transaction costs | C1, D5, D6, E4 |
| No-look-ahead / chronological evaluation | A9, E1, E2, E4 |
| Honest negative results and limitations | D3, D4, E2, E3, E4 |
| Reproducible artifacts / dashboards | D1, D2 |

**Overlap labels used below**

* **Direct** — same task family, similar data, or the same model/feature design.
* **Strong** — a core idea is shared, but the setting differs (multi-asset, LLM, longer horizon, different target).
* **Context** — useful for framing, evaluation, or limitations rather than for a like-for-like comparison.

---

## 4. Papers

### A. News/sentiment features and market prediction

#### A1. News sentiment plus technical indicators → stock price · **Direct**
**Haryono, A. T., Sarno, R., & Sungkono, K. R. (2023).** *Transformer-gated recurrent unit method for predicting stock price based on news sentiments and technical indicators.* IEEE Access. https://doi.org/10.1109/ACCESS.2023.3298445

**Matches:** `technical_indicators.py`, `news_features.py`, `train_news_aware.py`.

**Idea.** Quantifies daily news sentiment with an active-learning classification model, turns it into sentiment indicators, and feeds those indicators together with conventional technical indicators into a Transformer-GRU predictor. The paper's premise is that news sentiment affects prices *indirectly*, through the same sequence that technical indicators describe.

**Relevance.** This is the closest methodological analogue to the project's Phase 3 + Phase 4 design: hand-built technical features, aggregated news sentiment, one model, next-session prediction. It also exposes the main difference: the project uses a linear model and a rule/lexicon sentiment score, while this paper uses a learned classifier and a sequence model.

> "News sentiment can influence stock prices indirectly, in addition to the technical indicators already used to analyze stock prices." — abstract

#### A2. FinBERT + LSTM on the S&P 500 · **Direct**
**Kim, J., Kim, H. S., & Choi, S. Y. (2023).** *Forecasting the S&P 500 index using mathematical-based sentiment analysis and deep learning models: A FinBERT transformer model and LSTM.* Axioms, 12(9), 835. https://doi.org/10.3390/axioms12090835

**Matches:** SPY as an S&P 500 proxy; index-level direction prediction; sentiment-plus-sequence modelling.

**Idea.** Extracts sentiment from financial text with FinBERT and combines it with an LSTM to forecast the S&P 500. The authors compare LSTM models with and without sentiment scores and report lower MSE, RMSE and MAE when sentiment is included.

**Relevance.** Almost the same target as the project (a broad US equity index), but with a domain-tuned transformer sentiment encoder and a sequence model instead of a lexicon and logistic regression. It is the natural "next model up" if the project ever moves beyond its baseline.

#### A3. FinBERT + ensemble SVM on SPY · **Direct**
**Liu, J. X., Leu, J. S., & Holst, S. (2023).** *Stock price movement prediction based on Stocktwits investor sentiment using FinBERT and ensemble SVM.* PeerJ Computer Science, 9, e1403. https://doi.org/10.7717/peerj-cs.1403

**Matches:** SPY; sentiment classification; classical machine learning; neutral-class handling.

**Idea.** Uses FinBERT to score investor sentiment from Stocktwits and an ensemble SVM to predict price movement. The paper explicitly grapples with sparse user-provided sentiment labels and with sentiment analysers that misclassify neutral comments.

**Relevance.** The neutral-class problem is the same one that dominates the project: most headlines land in `other_or_uncertain`, and most lexicon scores are neutral. The paper is useful evidence that the problem is structural, not a bug in one classifier.

#### A4. FinBERT sentiment vs BERT, LSTM and ARIMA · **Direct**
**Jiang, T., & Zeng, Q. (2023).** *Financial sentiment analysis using FinBERT with application in predicting stock movement.* arXiv:2306.02136. **[preprint]** https://arxiv.org/abs/2306.02136

**Matches:** `nlp/sentiment.py`; the lexicon-vs-transformer choice; stock-movement prediction.

**Idea.** Builds a FinBERT-LSTM model and compares it with standard BERT, a standalone LSTM, and ARIMA on stock-market news. The authors report that incorporating FinBERT sentiment improves predictive performance over those baselines.

**Relevance.** A direct upgrade path from the project's lexicon baseline. It also illustrates a common confound: the comparison changes *both* the sentiment encoder and the sequence model, so the improvement cannot be attributed to sentiment alone.

#### A5. FinBERT, GPT-4 and logistic regression · **Direct**
**Shobayo, O., Adeyemi-Longe, S., Popoola, O., & Ogunleye, B. (2024).** *Innovative sentiment analysis and prediction of stock price using FinBERT, GPT-4 and logistic regression: A data-driven approach.* Big Data and Cognitive Computing, 8(11), 143. https://doi.org/10.3390/bdcc8110143

**Matches:** logistic regression baseline; sentiment scores as features; index-level prediction.

**Idea.** Compares FinBERT, GPT-4 and logistic regression for sentiment classification and stock-index prediction using financial news and NGX All-Share Index data.

**Relevance.** This is one of the few papers that treats logistic regression as a first-class comparator rather than a straw man. That matters for the project: a linear baseline losing to a transformer is expected; a linear baseline *with and without* news features is the cleaner test of whether news adds information.

#### A6. FinBERT-LSTM with price history · **Direct**
**Gu, W., Zhong, Y., Li, S., Wei, C., et al. (2024).** *Predicting stock prices with FinBERT-LSTM: Integrating news sentiment analysis.* Proceedings of the 2024 8th International Conference on Cloud and Big Data Computing (ICCBDC), ACM. https://doi.org/10.1145/3694860.3694870

**Matches:** fusing market history with news sentiment; the market+news arm of Phase 4.

**Idea.** Combines FinBERT-derived news sentiment with historical price sequences in an LSTM to predict stock prices.

**Relevance.** Same fusion premise as the project, but nonlinear and sequence-aware. The project's +0.008 balanced-accuracy change is a useful low-complexity reference point against which such models can be judged.

#### A7. Deep fusion of headlines and time series · **Direct**
**Chen, P., Boukouvalas, Z., & Corizzo, R. (2024).** *A deep fusion model for stock market prediction with news headlines and time series data.* Neural Computing and Applications. https://doi.org/10.1007/s00521-024-10303-1

**Matches:** the simple concatenation of 10 market + 13 news features in `train_news_aware.py`.

**Idea.** Proposes a multimodal deep-fusion model for news headlines and time-series data. The authors argue that single-modality models, or models that combine modalities in isolation with simple strategies, lose modelling power.

**Relevance.** This is a direct critique of the project's feature-concatenation approach. It does not prove that fusion would help on 182 SPY sessions, but it identifies why a linear concatenation may fail to exploit news even when news contains signal.

> "… consider multiple modalities in isolation and rely on simple combination strategies, with a potential reduction in their modeling power." — abstract

#### A8. LLM-extracted factors instead of a fixed taxonomy · **Strong**
**Wang, M., Izumi, K., & Sakaji, H. (2024).** *LLMFactor: Extracting profitable factors through prompts for explainable stock movement prediction.* Findings of the Association for Computational Linguistics: ACL 2024. https://doi.org/10.18653/v1/2024.findings-acl.185

**Matches:** `nlp/taxonomy.py`; the choice to classify headlines into six fixed geopolitical categories.

**Idea.** Uses sequential knowledge-guided prompting to extract factors that influence stock movements, rather than relying on keyphrases or sentiment scores. The output is intended to be explainable.

**Relevance.** Offers an escape from the project's fixed taxonomy and its rare-category problem: instead of forcing every headline into one of six buckets, extract the factors the text actually mentions. The trade-off is reproducibility and cost.

> "Unlike previous methods that relied on keyphrases or sentiment analysis, this approach focuses on extracting factors more directly related to stock market dynamics." — abstract

#### A9. FNSPID: 15.7 million time-aligned news items · **Strong**
**Dong, Z., Fan, X., & Peng, Z. (2024).** *FNSPID: A comprehensive financial news dataset in time series.* Proceedings of the 30th ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD '24). https://doi.org/10.1145/3637528.3671629

**Matches:** the news corpus; the data-alignment problem; the project's 5,930 headlines and day-precision `available_from` rule.

**Idea.** Releases a large financial-news dataset with 15.7 million time-aligned news items spanning 1999–2023 from four market-news websites, explicitly designed to support joint sentiment and numerical analysis.

**Relevance.** Scale and timestamp precision are the two biggest data limitations in the project. FNSPID shows what a corpus looks like when it is built for time-series alignment rather than category classification.

#### A10. Causal discovery for multi-stock news prediction · **Strong**
**Li, S., Sun, Y., Lin, Y., Gao, X., & Shang, S. (2024).** *CausalStock: Deep end-to-end causal discovery for news-driven multi-stock movement prediction.* Advances in Neural Information Processing Systems 37 (NeurIPS 2024). https://doi.org/10.52202/079017-1504

**Matches:** the single-instrument SPY design; the implicit claim that news causes or predicts market movement.

**Idea.** Predicts multi-stock movements from news while discovering causal structure end-to-end, rather than treating each stock's news in isolation.

**Relevance.** The project has one instrument and a correlational classifier. CausalStock highlights two things the project cannot capture: cross-asset spillovers (e.g. a sanctions headline moving energy, defence and the index differently) and the difference between predictive correlation and causal effect.

---

### B. Geopolitical events, event extraction and market risk

#### B1. LLM + retrieval for geopolitical event prediction · **Strong**
**Mouakher, A., Morgado, N., & Ftouhi, F. (2026).** *LLM4Geopolitics: A framework leveraging large language models for predicting geopolitical events.* Expert Systems. https://doi.org/10.1111/exsy.70258

**Matches:** the geopolitical event layer; the need to turn unstructured news into event categories.

**Idea.** Couples a domain-adapted LLM with retrieval-augmented generation grounded in a structured knowledge graph to anticipate geopolitical events, with an emphasis on explanations that decision-makers can read.

**Relevance.** A modern alternative to keyword rules. It predicts *events*, not market reactions, which is exactly the boundary the project also stops at: its labels describe text, not causal market impact.

#### B2. GENOME: a 16-type geopolitical event ontology · **Strong**
**Dell'Orto, A., & Kommandeur, J. (2026).** *GENOME: A new geopolitical event methodology and dataset using large language models.* Proceedings of the 9th Workshop on Event Extraction and Understanding: Challenges and Applications (EEUCA 2026). https://doi.org/10.18653/v1/2026.eeuca-1.9

**Matches:** the six-category taxonomy (`armed_conflict`, `trade_restriction`, `sanctions`, `diplomatic_development`, `energy_or_supply_disruption`, `other_or_uncertain`).

**Idea.** Builds an automatically extracted geopolitical event dataset using GPT models. It implements PLOVER's 16 event types, extends the Actor–Recipient schema with a **Third Party** role to capture multilateral relations, and uses ontology-based classification, entity normalisation and deduplication.

**Relevance.** The most useful taxonomy comparison in this review. The project's six categories are coarser, lack an explicit third-party role, and collapse most multilateral events into `other_or_uncertain` — which is consistent with the classifier's weak balanced accuracy.

#### B3. Socio-political event extraction with LLMs: risks and limits · **Direct**
**Thapa, S., Adhikari, S., Tanev, H., & Hürriyetoğlu, A. (2025).** *Challenges and applications of automated extraction of socio-political events at the age of large language models.* Proceedings of the 8th Workshop on Challenges and Applications of Automated Extraction of Socio-political Events from Text (CASE 2025). https://doi.org/10.26615/978-954-452-099-1-002

**Matches:** the rule-based classifier; the 200-article human evaluation; the project's insistence on traceable matched terms.

**Idea.** Reviews LLM-based socio-political event extraction and identifies risks: hallucinated outputs, lack of transparency, geopolitical bias, and potential misuse in surveillance.

**Relevance.** Supports the project's decision to use a transparent rule baseline and to publish its weak rare-class results. It also warns against replacing the rule classifier with an LLM without a human-validated evaluation protocol.

#### B4. A validated dataset for forecasting international events · **Strong**
**Gwak, D., Park, J., Park, M., Park, C., Lee, H., et al. (2024).** *Forecasting future international events: A reliable dataset for text-based event modeling.* Findings of the Association for Computational Linguistics: EMNLP 2024. https://doi.org/10.18653/v1/2024.findings-emnlp.526

**Matches:** geopolitical event labels; the project's 200 human-labelled articles; label-quality concerns.

**Idea.** Introduces a dataset for predicting future international events from news, with high-quality labels generated by LLM prompting and then validated by domain experts.

**Relevance.** The project's human-labelled evaluation set is a small version of the same idea. This paper shows the standard the field expects: expert validation, documented label protocol, and reliability checks — not only accuracy on a sample.

#### B5. Structured event representations and return predictability · **Direct**
**Li, G., Qiao, D., & Zheng, M. (2025).** *Structured event representation and stock return predictability.* arXiv:2512.19484. **[preprint]** https://arxiv.org/abs/2512.19484

**Matches:** the project's central hypothesis — that structured event features extracted from news improve return prediction.

**Idea.** Examines whether structured event representations, extracted from text, carry information about stock returns.

**Relevance.** This is the closest direct test of the project's research question in the 2023–2026 window. It should be the first paper compared against when the project's design is written up. The preprint status is a caveat; its design is still informative.

#### B6. Geopolitical risk effects are asymmetric and market-specific · **Direct**
**Bossman, A., & Gubareva, M. (2023).** *Asymmetric impacts of geopolitical risk on stock markets: A comparative analysis of the E7 and G7 equities during the Russian-Ukrainian conflict.* Heliyon, 9, e13626. https://doi.org/10.1016/j.heliyon.2023.e13626

**Matches:** the geopolitical-news → SPY hypothesis; the 2018–2022 sample that includes the start of the war.

**Idea.** Uses a nonparametric quantile-on-quantile regression to show that the impact of geopolitical risk (GPR) on E7 and G7 stock markets is market-specific and asymmetric. Most markets respond positively to GPR in normal conditions; some are resilient in bearish stages, while Russia and China are exceptions.

**Relevance.** A single logistic coefficient on "geopolitical news count" is a strong simplifying assumption. If the true relationship is asymmetric and regime-dependent, a linear model with 13 aggregated news features is likely to find a small, unstable coefficient — which is what the project found.

> "… the impact of GPR on stock markets is not only market-specific but also asymmetric." — abstract

#### B7. Geopolitical risk spills across stocks, oil and gold · **Strong**
**Shaik, M., Jamil, S. A., Hawaldar, I. T., Sahabuddin, M., et al. (2023).** *Impact of geo-political risk on stocks, oil, and gold returns during GFC, COVID-19, and Russian–Ukraine War.* Cogent Economics & Finance, 11(1), 2190213. https://doi.org/10.1080/23322039.2023.2190213

**Matches:** the `energy_or_supply_disruption` category; the decision to model only SPY.

**Idea.** Uses wavelet power spectrum and wavelet coherence to measure how geopolitical risk affects stocks, oil and gold during the GFC, COVID-19 and the Russia–Ukraine war. GPR variation is highest during the war period, with time- and frequency-dependent co-movement across assets.

**Relevance.** Geopolitical events often transmit through oil and gold before reaching a broad equity index. A SPY-only model averages those channels away, which may explain why the news features add little.

#### B8. Sentiment + RSI/MACD + VIX around geopolitical tensions · **Direct**
**Maddodi, S., & Kunte, S. R. (2024).** *Market resilience in turbulent times: A proactive approach to predicting stock market responses during geopolitical tensions.* Journal of Capital Markets Studies, 8(2), 173. https://doi.org/10.1108/JCMS-12-2023-0049

**Matches:** Twitter/news sentiment, RSI, momentum indicators, market data; prediction during geopolitical tensions.

**Idea.** Builds a hybrid predictor for the Indian market using Twitter sentiment, market data, the VIX, MACD and RSI during periods of geopolitical tension.

**Relevance.** The most direct combination of the project's feature families, plus two features the project does not use: implied volatility (VIX) and MACD. It also uses social-media sentiment rather than headline categories, which is a different noisy proxy.

#### B9. Media coverage of a specific geopolitical event → firm-level returns · **Strong**
**Gude, V., & Hsiao, D. (2025).** *Incorporating media coverage and the impact of geopolitical events for stock market predictions with machine learning.* Journal of Risk and Financial Management, 18(6), 288. https://doi.org/10.3390/jrfm18060288

**Matches:** media coverage counts as features; event-specific analysis; ML prediction.

**Idea.** Studies the Israel–Palestine conflict and combines corporate announcements, media sentiment (headline and article-body tone) and philanthropic activities in ML models to predict corporate affiliations with Israel and 30-day abnormal stock returns.

**Relevance.** Shows that geopolitical effects are heterogeneous at the firm level. A single index model can only capture the average effect, which may be close to zero even when individual firms are strongly affected in opposite directions.

#### B10. Sanctions announcements and global stock market reaction · **Direct**
**Tee, C. M., Wong, W. Y., & Hooy, C. W. (2023).** *Financial sanctions and global stock market reaction: Evidence from the Russia-Ukraine conflict.* Finance Research Letters. https://doi.org/10.1016/j.frl.2023.104398

**Matches:** the `sanctions` event category; event-window logic.

**Idea.** Uses an event-study methodology to test global stock-market reactions to financial sanctions at the beginning of the Russia–Ukraine conflict.

**Relevance.** Event studies of this kind look for abnormal returns in a narrow window around the announcement. The project instead aggregates sanctions headlines over a 7-day lookback into a count, which blurs the event date and mixes the announcement with subsequent commentary — a likely attenuation of any event effect.

---

### C. LLM-based financial NLP

#### C1. LLM sentiment vs lexicon sentiment, with 10 bps costs · **Direct**
**Kirtac, K., & Germano, G. (2024).** *Sentiment trading with large language models.* Finance Research Letters. https://doi.org/10.1016/j.frl.2024.105227

**Matches:** sentiment features; the lexicon baseline; the project's **10 bps** transaction-cost assumption; cross-sectional trading.

**Idea.** Analyses 965,375 US financial news articles (2010–2023) with OPT, BERT, FinBERT and the Loughran–McDonald dictionary. OPT is reported to predict market returns with 74.4% sentiment accuracy; a long–short strategy with 10 bps costs yields a Sharpe ratio of 3.05 and a 355% gain from August 2021 to July 2023.

**Relevance.** The strongest positive contrast to the project's weak news result, and it happens to use the same 10 bps cost assumption. The comparison is not like-for-like: this is a cross-sectional long–short portfolio over many stocks, not a single long-only SPY classifier. It shows what a *strong* sentiment signal can do, not that the project's features should have worked.

#### C2. MarketSenseAI: GPT-4 as a multi-source analyst · **Strong**
**Fatouros, G., Metaxas, K., Soldatos, J., & Kyriazis, D. (2024).** *Can large language models beat wall street? Evaluating GPT-4's impact on financial decision-making with MarketSenseAI.* Neural Computing and Applications. https://doi.org/10.1007/s00521-024-10613-4

**Matches:** the multi-source idea; the project's market + news features; the dashboard's role as an artifact viewer.

**Idea.** Uses GPT-4 with chain-of-thought and in-context learning to select stocks from market trends, news, fundamentals and macroeconomic factors, producing interpretable signals.

**Relevance.** Represents the high-complexity end of the design space. The project is a deliberate low-cost baseline by comparison; the paper is useful for stating what the project is *not* claiming.

#### C3. ChatGPT-informed graph neural network · **Strong**
**Chen, Z., Zheng, L. N., Lu, C., Yuan, J., & Zhu, D. (2023).** *ChatGPT-informed graph neural network for stock movement prediction.* arXiv:2306.03763. **[preprint]** https://arxiv.org/abs/2306.03763

**Matches:** news text → stock movement; relational structure across stocks.

**Idea.** Uses ChatGPT-derived information to inform a graph neural network for stock movement prediction, evaluated on DOW 30 companies over October 2021–December 2022.

**Relevance.** A different way to inject news: not as a count/sentiment feature per stock, but as relational context in a graph. It highlights that the project's per-headline classification discards cross-company relationships.

#### C4. Survey of LLMs in finance · **Context**
**Nie, Y., Kong, Y., Dong, X., Mulvey, J. M., Poor, H. V., et al. (2024).** *A survey of large language models for financial applications: Progress, prospects and challenges.* arXiv:2406.11903. **[preprint]** https://arxiv.org/abs/2406.11903

**Matches:** the NLP layer; the choice between rule/lexicon and LLM methods.

**Idea.** Surveys LLM applications across finance — sentiment, forecasting, decision-making and more — and discusses progress, capabilities and challenges.

**Relevance.** A map of the design space. It helps position the project's transparent, cheap NLP baseline as a deliberate choice rather than a failure to use modern models.

#### C5. FinBen: 36 datasets, 24 financial tasks · **Strong**
**Xie, Q., Han, W., Chen, Z., Xiang, R., et al. (2024).** *FinBen: A holistic financial benchmark for large language models.* Advances in Neural Information Processing Systems 37 (NeurIPS 2024), Datasets and Benchmarks Track. https://doi.org/10.52202/079017-3033

**Matches:** the evaluation protocol; the project's single-instrument, 182-session test set.

**Idea.** Introduces an open evaluation benchmark with 36 datasets spanning 24 financial tasks across information extraction, textual analysis, QA, generation, risk management, forecasting and decision-making.

**Relevance.** A reminder of how narrow the project's evaluation is. A single SPY series and one 182-session hold-out cannot establish generalisation, regardless of the model. The benchmark is a useful template for broadening the evaluation rather than adding complexity to the model.

---

### D. Reinforcement learning for trading

#### D1. FinRL-Meta: dynamic datasets and Gym-style market environments · **Direct**
**Liu, X.-Y., Xia, Z., Yang, H., Gao, J., Zha, D., Zhu, M., Wang, C. D., et al. (2024).** *Dynamic datasets and market environments for financial reinforcement learning.* Machine Learning. https://doi.org/10.1007/s10994-023-06511-w

**Matches:** `trading/gym_env.py`; historical replay; the custom Gymnasium environment.

**Idea.** Provides dynamic financial datasets and gym-style market environments for RL, with an automated data-curation pipeline, and benchmarks DRL algorithms on them.

**Relevance.** The closest infrastructure analogue to the project's environment. It offers standardised environments and baselines that would make the project's PPO results comparable to other work, instead of being a one-off 50,000-step run.

#### D2. TradeMaster: a reproducible RL trading platform · **Direct**
**Sun, S., Qin, M., Zhang, W., Xia, H., Zong, C., et al. (2023).** *TradeMaster: A holistic quantitative trading platform empowered by reinforcement learning.* Advances in Neural Information Processing Systems 36 (NeurIPS 2023), Datasets and Benchmarks Track. https://doi.org/10.52202/075280-2576

**Matches:** the simulator + training + evaluation pipeline; reproducibility of saved artifacts.

**Idea.** A holistic quantitative-trading platform with 15 popular RL algorithms and systematic evaluation tools, demonstrated on reproducible portfolio-management experiments.

**Relevance.** The project trains three PPO seeds for 50,000 steps and evaluates once. TradeMaster's design shows the evaluation scale the field expects: multiple algorithms, multiple seeds, standard datasets and reproducible experiment tracking. It supports the project's own observation that the PPO result is seed-sensitive.

#### D3. DRL in portfolio management: taxonomy and experiments · **Strong**
**Rezaei, M., & Nezamabadi-Pour, H. (2025).** *A taxonomy of literature reviews and experimental study of deep reinforcement learning in portfolio management.* Artificial Intelligence Review. https://doi.org/10.1007/s10462-024-11066-w

**Matches:** PPO agent; reward design; portfolio/position sizing; evaluation.

**Idea.** Reviews DRL applications in portfolio management through a literature taxonomy and adds an experimental study comparing methods.

**Relevance.** Useful for situating PPO among DQN/DDPG/SAC and for identifying which design choices (state, reward, rebalancing) matter more than the algorithm label.

#### D4. Review of RL in finance: robustness is the open problem · **Direct**
**Bai, Y., Gao, Y., Wan, R., Zhang, S., & Song, R. (2025).** *A review of reinforcement learning in financial applications.* Annual Review of Statistics and Its Application. https://doi.org/10.1146/annurev-statistics-112723-034423

**Matches:** the project's RL conclusion; seed sensitivity; the gap between simulated and reliable performance.

**Idea.** Reviews RL in finance and conducts meta-analyses of the factors that most affect performance relative to traditional methods. It identifies explainability, Markov-decision-process modelling and robustness as challenges that hinder broader use.

**Relevance.** Directly supports the project's honest conclusion. A PPO agent that averages −4.94% with a 5.02-point seed standard deviation is not an anomaly; robustness is a known, unsolved issue in financial RL.

> Challenges identified include "explainability, Markov decision process modeling, and robustness." — abstract

#### D5. Sentiment-augmented PPO (SAPPO) · **Direct**
**Kirtac, K., & Germano, G. (2025).** *Leveraging LLM-based sentiment analysis for portfolio optimization with proximal policy optimization.* Proceedings of the 1st Workshop for Research on Agent Language Models (REALM 2025), ACL. https://doi.org/10.18653/v1/2025.realm-1.12

**Matches:** PPO + sentiment features + transaction costs; exactly the project's Phase 4 sentiment features feeding the Phase 6 agent.

**Idea.** Introduces sentiment-augmented PPO (SAPPO), which extracts daily sentiment from Refinitiv financial news with LLaMA 3.3 and injects a sentiment-weighted term into the PPO advantage function, alongside realistic transaction costs.

**Relevance.** The most direct architectural alternative to the project's design. The project puts news features into the observation vector and lets PPO discover their value; SAPPO puts sentiment into the *advantage function*, making the signal structurally salient. If the project were extended, this is the cleanest experiment to run.

#### D6. RL agents with OHLC, technical indicators and transaction costs · **Direct**
**Espiga-Fernández, F., García-Sánchez, Á., & Ordieres-Meré, J. (2024).** *A systematic approach to portfolio optimization: A comparative study of reinforcement learning agents, market signals, and investment horizons.* Algorithms, 17(12), 570. https://doi.org/10.3390/a17120570

**Matches:** PPO; OHLC + technical indicators; transaction costs; the project's simulator assumptions.

**Idea.** Compares DQN, DDPG, PPO and SAC across market signals (OHLC and technical indicators), rebalancing frequencies and historical window lengths on six major indices plus a risk-free asset, with transaction costs.

**Relevance.** Shows that the feature extractor, lookback window and rebalancing horizon can matter more than the RL algorithm. A single PPO configuration on SPY is therefore not a fair test of "can RL trade this market?"

---

### E. Evaluation, overfitting and negative results

#### E1. Look-ahead bias can manufacture AI outperformance · **Direct**
**Levy, B. (2026).** *Caution ahead: Numerical reasoning and look-ahead bias in AI models.* Journal of Accounting Research. https://doi.org/10.1111/1475-679X.70058

**Matches:** the project's no-look-ahead invariant; `available_from = published_at + 1 day`; the refusal to impute missing news.

**Idea.** Opens the black box of AI performance on accounting and finance tasks and shows that much of the apparent superiority can be attributed to artefacts of the modelling itself, including look-ahead bias.

**Relevance.** Strong support for the project's strict cutoff design, and a warning for any future LLM extension: a model trained on text that includes post-cutoff information can look far better than it is. The project's negative result is more credible *because* it enforces the cutoff.

> "… much of the superior performance of AI models can be attributed to artifacts of the modeling itself." — abstract

#### E2. Statistical significance is not economic relevance · **Direct**
**Pagliaro, A. (2025).** *Artificial intelligence vs. efficient markets: A critical reassessment of predictive models in the big data era.* Electronics, 14(9), 1721. https://doi.org/10.3390/electronics14091721

**Matches:** the +0.008 balanced-accuracy change; the gap between a metric improvement and exploitable skill.

**Idea.** Critically reassesses AI stock-market forecasting, arguing that the literature often fails to reconcile statistical significance with economic relevance and to evaluate models across market regimes. It reports that ensemble methods can outperform single classifiers in specific conditions (up to 86% directional accuracy), yet many models with statistical significance fail to generate economic value after transaction costs and market impact.

**Relevance.** This is the correct frame for the project's Phase 4 result. A 0.008 balanced-accuracy lift on 182 sessions is not economically meaningful, and the paper explains why reporting it as "news helps" would be a mistake.

#### E3. Headline sentiment is mostly neutral · **Direct**
**Davidovic, M., & McCleary, J. (2025).** *News sentiment and stock market dynamics: A machine learning investigation.* Journal of Risk and Financial Management, 18(8), 412. https://doi.org/10.3390/jrfm18080412

**Matches:** headline-only sentiment; neutral dominance; the 7-day news aggregation.

**Idea.** Uses about 1.86 million news headlines to compare explicit sentiment (TextBlob, VADER, FinBERT) with implied sentiment (VIX). The authors find that news content is predominantly objective or neutral, that only a small portion carries subjective weight, and that market behaviour appears anticipatory rather than reactive.

**Relevance.** A direct explanation for the project's result: if most headlines are neutral, a lexicon's positive/negative counts are sparse and noisy, and a 7-day sum will mostly measure coverage volume rather than directional sentiment. It also suggests the market may already price the information before the day-level publication timestamp the project can use.

> "… news content predominantly consists of objective or neutral information, with only a small portion carrying subjective or emotive weight." — abstract

#### E4. An objective function designed against data snooping · **Direct**
**Sheppert, A. P. (2026).** *The GT-Score: A robust objective function for reducing overfitting in data-driven trading strategies.* Journal of Risk and Financial Management, 19(1), 60. https://doi.org/10.3390/jrfm19010060

**Matches:** validation-only model selection; the PPO seed spread; the momentum strategy's collapse after costs.

**Idea.** Introduces a composite objective that integrates performance, statistical significance, consistency and downside risk to reduce overfitting and data snooping in trading-strategy optimisation.

**Relevance.** A concrete alternative to selecting models on balanced accuracy or raw return alone. The project's PPO seed range (+0.84% to −8.14%) is exactly the kind of instability that a robustness-aware objective is meant to expose.

---

## 5. Synthesis

### 5.1 Where the literature supports the project's design

1. **Structured news features can carry signal.** A1, A2, A4, A5, A6, A7 and C1 all report that news-derived features improve prediction in at least one setting. The project's premise is not fringe.
2. **Chronological evaluation and no-look-ahead are essential.** E1 makes the case directly; A9's time-aligned dataset exists because misalignment is a known failure mode. The project's `available_from` rule and chronological splits are consistent with the strongest methodological advice.
3. **Transaction costs can destroy a strategy.** C1 uses the same 10 bps assumption and still reports a strong long–short result, but D5, D6 and E4 all show that cost assumptions materially change conclusions. The project's momentum result (−33.13% after 31,227.96 in costs) is a textbook illustration.
4. **RL robustness is a known problem.** D3 and D4 both identify robustness and seed sensitivity as open issues. The project's PPO seed spread is consistent with the literature, not evidence of a unique implementation bug.
5. **Event taxonomies need careful design.** B2 (16 event types, third-party role), B3 (bias and hallucination risks) and B4 (expert-validated labels) support the project's decision to publish a transparent taxonomy and a human evaluation, even though its six categories are coarse.

### 5.2 Where the literature raises the bar

| Project choice | What the literature does instead | Consequence |
|---|---|---|
| Lexicon sentiment (`sentiment.py`) | FinBERT (A2, A3, A4), GPT-4 (A5, C2), OPT/LLaMA (C1, D5) | The project's sentiment signal is the weakest link; its null result may be a sentiment-measurement result, not a news-information result. |
| Simple feature concatenation (10 market + 13 news) | Deep fusion (A7), sequence models (A1, A2, A6), graph structure (A10, C3) | A linear model may fail to exploit interactions between market state and news. |
| Six fixed categories | 16-type ontology with third-party role (B2); LLM-extracted factors (A8) | Rare categories are collapsed into `other_or_uncertain`, which is exactly what the classifier's 0.423 balanced accuracy shows. |
| One instrument (SPY) | Multi-stock / multi-asset (A9, A10, B7, C1, D6) | Cross-sectional and cross-asset effects are averaged away; a single index has low signal-to-noise for event studies. |
| 5,930 headlines, day precision | 15.7M time-aligned items (A9); 965,375 articles (C1); 1.86M headlines (E3) | The corpus is small, and day-level timestamps force a conservative one-day lag that may discard the most informative window. |
| 182-session test set | 36 datasets / 24 tasks (C5); multiple seeds and algorithms (D2, D6) | The evaluation cannot distinguish a real 0.008 effect from noise. |
| PPO with 3 seeds, 50k steps | 15 algorithms and systematic evaluation (D2); multiple architectures/horizons (D6); sentiment in the advantage function (D5) | The RL experiment is a pilot, not a benchmark. |

### 5.3 What this means for the project's negative results

The literature does **not** show that the project's negative result is wrong. It shows that the project tested a *particular, low-complexity version* of the hypothesis:

* a lexicon instead of a financial transformer;
* a linear model instead of a sequence or fusion model;
* a fixed six-way taxonomy instead of a richer event ontology;
* one index instead of a cross-section;
* 5,930 day-precision headlines instead of millions of time-aligned articles;
* 182 test sessions instead of a multi-dataset benchmark.

Those choices make the project a legitimate **baseline study**, and its result — "this simple pipeline does not demonstrate skill" — is exactly what a baseline study should be able to report. Papers such as E2, E3 and E4 explain *why* a small metric lift should not be over-interpreted. Papers such as C1, C2 and D5 show what a stronger version of the same idea looks like.

The honest synthesis is therefore:

> The project's null result is consistent with the critical literature and does not generalise to "news is useless." It is evidence that a lexicon + linear model + six categories + one index + 5,930 headlines is not enough to extract a reliable signal. The positive papers mostly change at least one of those five things.

### 5.4 Gaps the project could fill (without abandoning its principles)

These are natural extensions, not requirements:

1. **Swap the sentiment encoder, keep everything else fixed.** Compare lexicon vs FinBERT vs an LLM scorer on the *same* 13 news features and the *same* split. This isolates the measurement effect (A2–A5, C1).
2. **Test a richer event schema.** Add a third-party role and split `other_or_uncertain` into finer categories, following B2; re-evaluate balanced accuracy and per-class recall (B2, B3).
3. **Test fusion, not just concatenation.** Compare the current logistic model with a small fusion model that learns interactions between market regime and news features (A7).
4. **Move from one index to a small cross-section.** Even 10–20 ETFs or sector indices would let the project test whether geopolitical effects are heterogeneous (A10, B7, B9).
5. **Put sentiment into the RL objective.** Re-run PPO with a sentiment-weighted advantage term, as in D5, and report the same seed spread. This directly tests whether the negative RL result is due to the observation design.
6. **Evaluate robustness, not just return.** Report the GT-Score or a similar composite (E4), plus multiple seeds and a cost-sensitivity sweep (D2, D6).

---

## 6. At-a-glance index

| # | Year | Short title | Theme | Overlap |
|---|---|---|---|---|
| A1 | 2023 | Transformer-GRU with news sentiment + technical indicators | News + market | Direct |
| A2 | 2023 | FinBERT + LSTM for S&P 500 | News + market | Direct |
| A3 | 2023 | FinBERT + ensemble SVM on SPY | News + market | Direct |
| A4 | 2023 | FinBERT sentiment vs BERT/LSTM/ARIMA | News + market | Direct |
| A5 | 2024 | FinBERT, GPT-4 and logistic regression | News + market | Direct |
| A6 | 2024 | FinBERT-LSTM with price history | News + market | Direct |
| A7 | 2024 | Deep fusion of headlines and time series | News + market | Direct |
| A8 | 2024 | LLMFactor: LLM-extracted factors | Event taxonomy | Strong |
| A9 | 2024 | FNSPID: 15.7M time-aligned news items | Data | Strong |
| A10 | 2024 | CausalStock: causal multi-stock news prediction | Causal / multi-stock | Strong |
| B1 | 2026 | LLM4Geopolitics: LLM + RAG event prediction | Geopolitics | Strong |
| B2 | 2026 | GENOME: 16-type geopolitical event ontology | Event taxonomy | Strong |
| B3 | 2025 | Socio-political event extraction with LLMs | Event taxonomy | Direct |
| B4 | 2024 | Forecasting international events: validated dataset | Event labels | Strong |
| B5 | 2025 | Structured event representation and return predictability | Core hypothesis | Direct |
| B6 | 2023 | Asymmetric geopolitical risk in E7/G7 | Geopolitical risk | Direct |
| B7 | 2023 | GPR spillovers to stocks, oil, gold | Geopolitical risk | Strong |
| B8 | 2024 | Sentiment + RSI/MACD + VIX in geopolitical tensions | Geopolitical risk | Direct |
| B9 | 2025 | Media coverage of Israel–Palestine conflict | Geopolitical risk | Strong |
| B10 | 2023 | Sanctions and global stock market reaction | Geopolitical risk | Direct |
| C1 | 2024 | LLM sentiment trading with 10 bps costs | LLM finance | Direct |
| C2 | 2024 | MarketSenseAI: GPT-4 multi-source analyst | LLM finance | Strong |
| C3 | 2023 | ChatGPT-informed graph neural network | LLM finance | Strong |
| C4 | 2024 | Survey of LLMs in finance | LLM finance | Context |
| C5 | 2024 | FinBen: 36 datasets, 24 tasks | Evaluation | Strong |
| D1 | 2024 | FinRL-Meta: Gym-style market environments | RL trading | Direct |
| D2 | 2023 | TradeMaster: 15 RL algorithms, reproducible | RL trading | Direct |
| D3 | 2025 | DRL in portfolio management: review + experiments | RL trading | Strong |
| D4 | 2025 | Review of RL in finance | RL trading | Direct |
| D5 | 2025 | SAPPO: sentiment-augmented PPO | RL trading | Direct |
| D6 | 2024 | RL agents with OHLC, indicators, costs | RL trading | Direct |
| E1 | 2026 | Look-ahead bias in AI models | Evaluation | Direct |
| E2 | 2025 | AI vs efficient markets: critical reassessment | Evaluation | Direct |
| E3 | 2025 | News sentiment is mostly neutral | Evaluation | Direct |
| E4 | 2026 | GT-Score: robust objective against overfitting | Evaluation | Direct |

---

## 7. Verification notes

* **Crossref** was used for DOI-level metadata: title, authors, venue, year, article type. Every journal/conference DOI above resolves through Crossref.
* **OpenAlex** was used to retrieve abstracts and confirm publication years. Where an abstract was unavailable, the paper's finding is described only at the level supported by its title and venue; no result is invented.
* **arXiv** records were independently checked through the arXiv API for A4, B5, C3 and C4.
* **Preprints** are explicitly labelled: A4, B5, C3 and C4. They are included because they are directly relevant, not because they are peer-reviewed. If the review is used in a formal report, these should be cited as preprints and given less weight than the journal/conference entries.
* **Year window:** all entries are 2023–2026. No 2022 paper is included, including the original HuffPost `News Category Dataset` paper, which is the source of the project's news corpus but falls outside the requested window.
* **Quotations** are short excerpts from published abstracts, reproduced for identification and comment. They are not claims that the authors endorse this project.

---

*End of review — 35 papers.*
