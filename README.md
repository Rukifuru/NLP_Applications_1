# Social Media Sentiment and Emotion Analysis Using LLMs

**Course:** NLP Applications, M.Tech. in AIML, S1-26_AIMLCZG519  
**Assignment:** Assignment 1 – PS-2

**Group No.:** 183

| Name | ID |
| --- | --- |
| RUSHIKESH KAILASH INAME | 2025aa05264 |
| SACHIDANANDA C | 2025aa05391 |
| RUDRESH DUTTA | 2025aa05420 |
| S PRANEEL | 2025aa05486 |

This Python application analyzes authentic public Twitter posts about United Airlines from a publicly available, openly licensed dataset. It uses a Groq-hosted large language model through an OpenAI-compatible API to classify sentiment, detect dominant emotion, extract themes and evidence, and assign confidence. It produces per-post JSON, an aggregate report, visualizations, and a log of prompts and raw model responses.

## Open dataset and attribution

The input is a sample from the [Twitter US Airline Sentiment dataset on Hugging Face](https://huggingface.co/datasets/osanseviero/twitter-airline-sentiment). The dataset card says the tweets were collected in February 2015 for CrowdFlower's Data for Everyone library, and includes 14,640 posts about six U.S. airlines. It is licensed **CC BY-NC-SA 4.0**. The exact source, attribution, license, and sample method are documented in [`data/source.md`](data/source.md).

`data/airline_posts.csv` contains 120 real United Airlines posts selected from that source: 40 source-labeled Negative, 40 Neutral, and 40 Positive posts. The post text was not invented or paraphrased. This is a balanced coursework sample, not a representative estimate of public opinion or of United customer sentiment. The dataset's original crowd sentiment labels are kept only for comparison; the LLM receives each post's cleaned text without the original label.

## Assignment requirements covered

- At least 100 social posts related to one selected brand/service: 120 posts about United Airlines.
- Preprocessing for missing entries, duplicates, URLs, mentions, hashtags, emojis, and unnecessary characters. URLs and @mentions are stripped; control characters and extra whitespace are removed. Hashtags and emojis are retained because they can carry meaning.
- Per-post Positive, Negative, or Neutral sentiment; dominant emotion; topic/theme; evidence; and confidence from 0 to 1.
- Aggregate sentiment and emotion percentages, dominant emotions, recurring themes, emerging topics, key observations, and visualizations.
- Machine-readable JSON, actual model prompts/responses, five representative examples below, and analysis of the complete supplied challenge post.
- Python implementation using a real LLM API. API keys are loaded from environment configuration and are not hardcoded in source files.

## Requirements and setup

- Python 3.9 or newer
- `curl` (used for API requests when available; Python's standard-library HTTP client is the fallback)
- `matplotlib` for charts
- A Groq API key, or a compatible OpenAI-style local LLM endpoint

Create a virtual environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The project loads `GROQ_API_KEY` from the local `.env` file. Keep this file private: it is ignored by Git and must not be submitted or included in a source archive. Alternatively, set `GROQ_API_KEY` in your shell. Never place a key in Python source code.

## Run the analysis

From the project directory:

```bash
python3 analyze.py
```

The completed run used Groq model `openai/gpt-oss-20b`. Set `GROQ_MODEL` to another model available to your account if needed. Posts are sent in batches of five; the application waits and retries when Groq returns a rate-limit response.

For a compatible local endpoint, set `OPENAI_BASE_URL`, `OPENAI_MODEL`, and `OPENAI_API_KEY` in the environment. For example:

```bash
export OPENAI_BASE_URL="http://localhost:11434/v1/chat/completions"
export OPENAI_MODEL="your-json-capable-model"
export OPENAI_API_KEY="local"
python3 analyze.py
```

The model must support JSON-object response formatting. The program checks that the model returns each requested post ID and a valid sentiment class. It asks the model to use context for sarcasm, slang, abbreviations, and emoji, and to lower confidence when the text is ambiguous. Confidence is the model's estimate, not a calibrated probability.

## Generated analysis outputs

`analyze.py` reads `data/airline_posts.csv` and writes:

- `output/post_analysis.json` — one record per post with `post_id`, original and cleaned post text, sentiment, emotion, topic, evidence, confidence, airline, source sentiment, and timestamp.
- `output/aggregate_report.json` — sentiment/emotion counts and percentages, recurring themes with sentiment breakdown, emerging topics, preprocessing counts, mean confidence, agreement with source sentiment labels, and the challenge-task analysis.
- `output/analysis_charts.png` — sentiment distribution, emotion distribution, and frequently discussed themes.
- `output/llm_prompts_and_responses.jsonl` — request prompts and raw responses for every post batch and the challenge task.

## Representative post results

The table below highlights five representative tweets from `data/airline_posts.csv` alongside their structured LLM outputs from `output/post_analysis.json`:

| Post ID | Sentiment | Emotion | Topic | Evidence | Confidence |
| --- | --- | --- | --- | --- | ---: |
| `567756838529208320` | Positive | gratitude | flight assistance | “holding flight for a few for 11 peeps on Late Flight” | 0.85 |
| `567772765756080128` | Negative | frustration | flight delay | “6 hours waiting for a ferry flight from Nashville” | 0.90 |
| `567788423352950784` | Neutral | uncertainty | baggage policy | “Could you tell me if this bag would be accepted as a personal item” | 0.90 |
| `567789435795861504` | Negative | frustration | customer service | “customer service 👎” | 0.85 |
| `569246786440830977` | Negative | frustration | lost baggage | “great job losing one of my six bags” | 0.90 |

Core output fields from a sample record in `output/post_analysis.json`:

```json
{
  "post_id": "569246786440830977",
  "sentiment": "Negative",
  "emotion": "frustration",
  "topic": "lost baggage",
  "evidence": "great job losing one of my six bags",
  "confidence": 0.9
}
```

## Aggregate findings from the completed run

Of 120 posts, the LLM classified 53 as Negative (44.2%), 34 as Neutral (28.3%), and 33 as Positive (27.5%). Frustration was the most common emotion (43 posts, 35.8%), followed by gratitude (19, 15.8%), uncertainty (16, 13.3%), joy (14, 11.7%), and anger (8, 6.7%). Six posts were labeled `Other/Not identifiable` (5.0%), five `neutral` (4.2%), four `concern` (3.3%), three `excitement` (2.5%), one `relief` (0.8%), and one `sadness` (0.8%). Recurring themes included `flight delay` (5), `customer service` (3), `lost baggage` (3), `flight experience` (3), and `flight assistance` (2). The mean model confidence was 0.855 (median 0.90, range 0.40–1.00). LLM sentiment matched the dataset's original crowd-sourced sentiment label on 93 posts (77.5%); this is a simple agreement measure, not a calibrated model evaluation. Unnormalized model labels (`Flight delays`/`flight delays` separate from `flight delay`, and `neutral`/`relief` outside the core nine-emotion prompt list) are retained verbatim, and raw HTML entities (`&amp;`, `&lt;`) plus CrowdFlower replacement strings (`Late Flight`, `Cancelled Flight`) appear in a small subset of source tweets. See `output/aggregate_report.json` and `output/analysis_charts.png` for the full breakdown.

![United Airlines social post analysis charts](output/analysis_charts.png)

## Challenge task

**Challenge Post:** `"I was excited about the new update because the interface looks much cleaner. But the app keeps crashing whenever I try to make a payment. The support team has not responded, and I am honestly furious."`

The full prompt and model response are logged in `output/llm_prompts_and_responses.jsonl` and stored in `output/aggregate_report.json`:

```json
{
  "overall_sentiment": "Negative",
  "emotions": [
    "frustration",
    "anger",
    "disappointment",
    "excitement"
  ],
  "aspects": [
    {
      "aspect": "interface",
      "sentiment": "Positive",
      "evidence": "I was excited about the new update because the interface looks much cleaner."
    },
    {
      "aspect": "crashes",
      "sentiment": "Negative",
      "evidence": "the app keeps crashing whenever I try to make a payment."
    },
    {
      "aspect": "payment",
      "sentiment": "Negative",
      "evidence": "the app keeps crashing whenever I try to make a payment."
    },
    {
      "aspect": "support",
      "sentiment": "Negative",
      "evidence": "The support team has not responded, and I am honestly furious."
    }
  ],
  "overall_confidence": 0.9,
  "justification": "The user expresses excitement about the interface but is dominated by frustration, anger, and practical issues (crashes, failed payments, unresponsive support), leading to a net negative sentiment."
}
```

**Why overall sentiment is Negative despite the positive interface remark:** Although the user initially praised the cleaner interface, three severe functional failures follow—app crashes during payment, failed payment transactions, and unresponsive support—culminating in explicit anger (`"honestly furious"`). Because core utility failure and unresolved anger outweigh cosmetic praise, the net polarity is Negative (`0.9` confidence).

## How sarcasm, slang, abbreviations, emojis, and context affect classification

- **Sarcasm:** Surface-positive wording inverts polarity when paired with negative outcomes or skeptical hashtags. The LLM correctly flagged `"great job losing one of my six bags"` (`569246786440830977`), `"good. Maybe that will make up for losing my medallion. #ProbablyNot"` (`568356065428918272`), `"Love my snowy drive home with no useful substitutes"` (`569238938042421249`), and `"your customers are just loving you for it. Outsource. Outsource. Outsource."` (`569924201559293952`, overriding a noisy source-Positive label). By contrast, deadpan sarcasm without explicit negative markers (`"it's cool. I didn't need to go to work today. Or get home to make sure my house is ok in the -30 wind chill."`, `568503887113498625`) was labeled `Neutral` / `relief` at lowered confidence (`0.60`), showing that subtle sarcasm remains a failure mode.
- **Slang:** Informal phrasing carries strong polarity missed by basic lexicons—for example, `"big up the pilot"` (`567893808022568961`, Positive/gratitude), `"massive fail"` (`568755688442191872`, Negative/frustration), `"its ridic"` (`568094839063089153`, Negative/anger), and `"11 peeps"` (`567756838529208320`).
- **Abbreviations:** Domain shorthand such as `"tix"` (tickets, `568962468766212097`), `"abt"` (about, `568797413529538562`), `"Conf #"` (confirmation number), `"DM"`, `"SOP"`, and IATA airport codes (`IAD`, `ORD`, `EWR`, `HNL`, `PHL`, `CMH`) must be resolved in aviation context to assign accurate topics.
- **Emojis and emoticons:** Visual tokens often carry the primary sentiment in minimal posts. In `"customer service 👎"` (`567789435795861504`), the thumbs-down emoji determines the Negative label; `:(` (`570189291990728704`) reinforces disappointment/sadness, while `;)` (`569936640669581313`) and `:-)` (`568972562819997696`) reinforce positive sentiment.
- **Context:** Multi-clause posts frequently contrast a minor positive event with a severe failure (such as `"Luckily I made my flights this time but was so disappointed with the lack of communication :("`, `570189291990728704`, or the challenge post balancing UI praise against payment crashes and unresponsive support). Weighting final emotional state and practical severity avoids misclassifying mixed-polarity posts as Positive or Neutral.

## Prayogshala Virtual Lab and submission checklist

The analysis was executed inside the Prayogshala Virtual Lab Rocky Linux environment (student account `s2025aa05420`) calling the Groq API (`openai/gpt-oss-20b`). The portal screenshot below confirms lab access and usage:

![Prayogshala Virtual Lab access and run screenshot](prayogshala_lab_run.png)

- [x] Python source code and open-source input dataset with attribution
- [x] At least 100 posts analyzed with structured per-post JSON
- [x] Actual LLM prompts/responses, aggregate analysis, and charts
- [x] Five representative posts and the full assignment challenge analyzed
- [x] Conduct/document the experiment through Prayogshala Virtual Lab
- [x] Attach the genuine portal screenshot showing student credentials and access/usage
