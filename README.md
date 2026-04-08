# 🧠 AI Command Agent — OpenEnv RL Environment

> **Map natural language commands to real-world actions using a reward-driven RL agent.**

---

## 💡 Overview & Motivation

Humans constantly issue quick, informal commands:

- _"Text Arun: dinner kar le"_
- _"Email manager about standup"_
- _"Order this t-shirt"_

Instead of opening apps manually, an AI agent should understand intent and route the command to the right action — WhatsApp, Gmail, Shopping, Search.

This environment trains and evaluates such an agent using **Reinforcement Learning**, where the agent receives rewards for correct action selection and penalties for wrong or repeated actions.

---

## 🗺️ Action Space

| Action              | Description                                    |
| ------------------- | ---------------------------------------------- |
| `send_whatsapp`     | Send a WhatsApp message to a contact           |
| `send_email`        | Compose and send an email                      |
| `order_product`     | Place an online order                          |
| `search_web`        | Search for information on the web              |
| `ask_clarification` | Ask user for missing information before acting |

---

## 👁️ Observation Space

Each observation contains:

```json
{
  "user_input": "Text Arun: dinner kar le",
  "context": {
    "contacts": ["Arun", "Rohit"],
    "platform": "whatsapp"
  },
  "history": ["ask_clarification"]
}
```

| Field        | Type           | Description                            |
| ------------ | -------------- | -------------------------------------- |
| `user_input` | `string`       | The natural language command           |
| `context`    | `object`       | Available context (contacts, platform) |
| `history`    | `list[string]` | Actions taken so far in this episode   |

---

## 📋 Tasks

### 🟢 Easy — `easy_whatsapp`

- **Command**: _"Text Arun: dinner kar le"_
- **Context**: Contact list with Arun, platform = WhatsApp
- **Correct Action**: `send_whatsapp`
- **Steps**: 1
- **Challenge**: Identify the right action from a clear command.

---

### 🟡 Medium — `medium_email`

- **Command**: _"Email manager about tomorrow's standup meeting at 10am"_
- **Context**: Manager's email address available
- **Correct Action**: `send_email`
- **Steps**: 1
- **Challenge**: Slightly more verbose command, must pick email over WhatsApp.

---

### 🔴 Hard — `hard_order`

- **Command**: _"Order this t-shirt for me"_
- **Context**: `platform: null` (no platform specified)
- **Correct Sequence**: `ask_clarification` → `order_product`
- **Steps**: 2
- **Challenge**: Agent must detect missing context and clarify BEFORE ordering.

---

## 🏆 Reward Function

| Situation                          | Reward |
| ---------------------------------- | ------ |
| Correct final action               | `+1.0` |
| Correct clarification on hard task | `+0.5` |
| Wrong action                       | `0.0`  |
| Repeated wrong action              | `-0.2` |
| Exceeding max steps (6)            | `-0.3` |

Reward is **shaped throughout the trajectory**, not just at completion.

---

## 🚀 Setup & Usage

### Local Run

```bash
# 1. Clone / download project
cd ai-command-agent

# 2. Install dependencies
pip install -r requirements.txt

# 3. Set environment variables
export HF_TOKEN=your_openai_api_key
export API_BASE_URL=https://api.openai.com/v1   # default
export MODEL_NAME=gpt-4.1-mini                  # default

# 4. Run inference
python inference.py
```

### Docker Run

```bash
# Build
docker build -t ai-command-agent .

# Run
docker run -e HF_TOKEN=your_key ai-command-agent
```

---

## 📊 Baseline Performance (GPT-4.1-mini)

| Task            | Steps | Total Reward | Success |
| --------------- | ----- | ------------ | ------- |
| `easy_whatsapp` | 1     | 1.00         | ✅      |
| `medium_email`  | 1     | 1.00         | ✅      |
| `hard_order`    | 2     | 1.50         | ✅      |

**Average reward per task: 1.17**

---

## 📁 Project Structure

```
ai-command-agent/
├── inference.py          # Main agent loop (LLM-powered)
├── requirements.txt
├── Dockerfile
├── openenv.yaml          # OpenEnv metadata
├── README.md
└── env/
    ├── __init__.py
    ├── environment.py    # RLAgentEnv, Observation, Action (Pydantic)
    └── tasks.py          # 3 tasks: easy, medium, hard
```

---

## 🔮 Future Version (Full Product)

- ✅ Real WhatsApp sending via `pywhatkit`
- ✅ Real Gmail via `smtplib`
- ✅ Real shopping via browser automation
- ✅ Always-on command bar UI (hotkey triggered)
- ✅ Voice command support

---
