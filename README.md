# 🚀 Smart Object Fact Finder

An interactive, production-ready web application that combines local deep learning computer vision with high-speed cloud LLMs. Upload any image, and the pipeline will automatically identify the object using casual, human-friendly terms and instantly generate a fascinating, structured fun fact.

Built to bridge the gap between rigid, technical machine learning classifications and intuitive, everyday user experiences.

---

## 🧠 Architecture Overview

This project uses a hybrid split-compute architecture to maximize local privacy/speed while leveraging advanced linguistic intelligence in the cloud:

1. **Local Vision Layer:** Uses a pre-trained Vision Transformer (`google/vit-base-patch16-224`) via Hugging Face pipelines to analyze image tensors locally on your machine.
2. **Translation & Context Layer (Groq API):** Passes the raw vision string to `llama-3.3-70b-versatile` hosted on Groq. A carefully engineered system prompt normalizes robotic machine jargon (e.g., converting "desktop computer" or "computer case" into a user-friendly term like **"CPU"**).
3. **Data Contract Enforcement:** Utilizes **Pydantic** (`BaseModel`) to validate incoming JSON strings into structured, schema-compliant payloads.
4. **Frontend Dashboard:** A reactive, browser-based web application powered by **Streamlit**.

---

## 📦 Features

* 🖼️ **Multi-format File Support:** Accepts `.jpg`, `.jpeg`, `.png`, and `.webp` uploads.
* 🤖 **Smart Normalization:** Automatically rewrites rigid algorithmic labels into casual human terminology without losing historical accuracy (e.g., keeps old rotary phones distinct from smartphones).
* ⚡ **Ultra-Fast Inference:** Powered by Groq's low-latency LPU infrastructure.
* 💾 **Resource Caching:** Built with Streamlit's `@st.cache_resource` memory layer to ensure local model weights are only loaded once.

---

## 🚀 Getting Started

### 1. Prerequisites
Make sure you have Python installed. It is highly recommended to use the blazing-fast package manager `uv`.

### 2. Installation & Setup

Clone the repository and navigate into the project directory:
```bash
git clone [https://github.com/lord-Abhiroop/object-fact-finder.git](https://github.com/lord-Abhiroop/object-fact-finder.git)
cd object-fact-finder