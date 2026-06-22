# Intelligent Customer Support Chatbot

A beginner-friendly, fully working implementation of the 5-step assignment:
define intents, preprocess text, use a transformer-based language model for
responses, handle context and fallback, and evaluate accuracy.

This uses **pre-trained models only** - nothing is trained from scratch, so
there's no need for a GPU, a large dataset, or hours of training time.

## How it works (architecture)

There are two transformer models doing two different jobs:

1. **Understanding the user** - a small pre-trained sentence-embedding model
   (`all-MiniLM-L6-v2`) converts whatever the user types into a vector of
   numbers that captures its *meaning*. We compare that vector against
   vectors of example phrases for each intent (greeting, order status,
   refund, etc.) and pick whichever intent is the closest match. This is
   far more robust than keyword matching - "where's my package" and "track
   my order" land close together even though they share no words.

2. **Generating a reply when nothing matches well** - if the user says
   something unrelated to any known intent (general chit-chat, an
   unexpected question), a small pre-trained conversational model
   (`microsoft/DialoGPT-small`) generates a free-form reply instead of just
   saying "I don't understand."

Known support topics get a reliable, pre-written response (so the bot never
invents a wrong return policy or shipping fee). Anything else falls back to
the generative model. This mirrors how real support bots are usually built.

## Project structure

```
chatbot-project/
├── intents.json      # Step 1: training data (intents, example phrases, responses)
├── chatbot.py         # Steps 2-4: preprocessing, intent matching, generation, context
├── evaluate.py         # Step 5: accuracy testing
├── app.py             # optional: simple web chat UI (Streamlit)
├── requirements.txt
└── README.md           # this file
```

## Setup

**Prerequisites:** Python 3.9 or newer installed on your computer.
Check with `python3 --version` in a terminal. If you don't have Python
installed, download it from [python.org](https://www.python.org/downloads/).

1. Open a terminal and move into the project folder:
   ```
   cd chatbot-project
   ```

2. (Recommended) create a virtual environment, so these packages don't
   clash with anything else on your machine:
   ```
   python3 -m venv venv
   source venv/bin/activate        # on Windows: venv\Scripts\activate
   ```

3. Install the dependencies:
   ```
   pip install -r requirements.txt
   ```
   This downloads PyTorch and the Hugging Face libraries - it can take a
   few minutes and a couple of GB of disk space the first time.

4. Run the chatbot:
   ```
   python3 chatbot.py
   ```
   The very first run will also download the two pre-trained models
   (~80MB and ~350MB) from Hugging Face, which requires an internet
   connection. After that they're cached locally and load instantly.

**No local Python?** You can run all of this in a free
[Google Colab](https://colab.research.google.com/) notebook instead: create
a new notebook, upload these files (or just paste each file's content into
its own cell with `%%writefile filename.py` on the first line), then run
`!pip install -r requirements.txt` followed by `!python chatbot.py`.

## Walking through the 5 steps

**Step 1 - Define intents and collect data**
`intents.json` holds 10 sample customer-support intents (greeting, order
status, returns, refunds, shipping, payment issues, complaints, talking to
a human, thanks, goodbye), each with several example phrases and one or
more template responses. This is your training data. Real projects often
start with a spreadsheet of real customer questions and group them into
intents like this.

**Step 2 - Preprocess text and "train" a model**
`clean_text()` in `chatbot.py` lowercases input and strips stray
punctuation before anything else happens. Then, instead of training a
neural network from scratch (which needs thousands of labelled examples
and a GPU), we encode every example phrase in `intents.json` once using the
pre-trained embedding model. That set of vectors *is* effectively our
trained intent classifier - matching new input is just finding the closest
vector (cosine similarity), which is what `predict_intent()` does.

**Step 3 - Use transformer-based language models for responses**
Two transformer models are used, as described in the architecture section
above: `SentenceTransformer` for understanding intent, and `DialoGPT-small`
for generating open-ended replies when nothing matches well.

**Step 4 - Implement context handling and fallback logic**
`SupportChatbot` keeps a rolling `history` of the last 5 turns and remembers
`last_intent`. In `get_response()`:
- A confident match (similarity ≥ 0.55) returns the matching template reply.
- A short, vague reply right after a known topic (e.g. the user just types
  an order number after being asked for one) is treated as a continuation
  of that topic rather than confusing the bot.
- Anything else falls back to the generative model so the conversation
  doesn't dead-end.

**Step 5 - Evaluate responses and improve accuracy**
Run:
```
python3 evaluate.py
```
This sends 10 test queries (worded differently from the training patterns
on purpose) through `predict_intent()` and reports accuracy plus a
per-intent precision/recall breakdown using `scikit-learn`. If a query is
misclassified, add a phrase similar to it into that intent's `patterns`
list in `intents.json` and re-run to confirm the fix.

## Optional: a nicer demo UI

If you want something more visual than a terminal to show your trainer:
```
pip install streamlit
streamlit run app.py
```
This opens a chat-style web page in your browser, using the exact same
chatbot logic underneath.

## Ideas to extend this (good for bonus marks)

- Add more intents and more example phrases per intent (15-20 phrases per
  intent meaningfully improves accuracy).
- Lower or raise `confidence_threshold` in `SupportChatbot.__init__` and
  re-run `evaluate.py` to see the accuracy/fallback-rate trade-off.
- Add slot-filling: extract an order ID with a regex (e.g. `ORD\\d+`) so the
  bot can actually look something up instead of just asking for it.
- Swap in a small knowledge-base/FAQ retrieval step for questions that
  aren't covered by any intent, instead of (or in addition to) the
  generative fallback.
- Log every conversation to a CSV file and review it weekly to find new
  intents you should add - this is what real support teams do.

## Troubleshooting

- **"No module named 'sentence_transformers'"** - you forgot to run
  `pip install -r requirements.txt`, or you're not in the virtual
  environment you created (`source venv/bin/activate`).
- **Model download is slow or fails** - you need an internet connection
  the first time you run `chatbot.py`; after that the models are cached in
  `~/.cache/huggingface` and load offline.
- **Responses from the fallback model feel a bit odd** -
  `DialoGPT-small` is a lightweight model meant for short casual chat, not
  for facts. That's expected and fine for general chit-chat; it's why
  every *real* support topic is handled by the intent/template path
  instead, not the generative one.
- **Streamlit can't find `chatbot.py`** - run `streamlit run app.py` from
  inside the `chatbot-project` folder, not from somewhere else.
