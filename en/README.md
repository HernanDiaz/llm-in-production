<div align="center">
  <h1>AI in Production</h1>
  <h3><em>Serving, measuring and monitoring language model applications in Python</em></h3>
  <p>by <strong>Hernán Díaz Rodríguez, PhD</strong> · Professor at the University of Oviedo</p>
  <p>
    <a href="https://creativecommons.org/licenses/by-nc/4.0/"><img src="https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey.svg" alt="License: CC BY-NC 4.0"></a>
    <img src="https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white" alt="Python">
    <img src="https://img.shields.io/badge/Colab-free%20T4%20GPU-orange?logo=googlecolab" alt="Colab">
  </p>
  <p>
    <a href="https://www.amazon.com/dp/B0HXVKTZNQ"><img src="https://img.shields.io/badge/Amazon-Paperback-FF9900?logo=amazon&logoColor=white" alt="Paperback on Amazon"></a>
    <a href="https://www.amazon.com/dp/B0HXTFFST6"><img src="https://img.shields.io/badge/Amazon-Kindle-FF9900?logo=amazon&logoColor=white" alt="Kindle on Amazon"></a>
  </p>
</div>

Notebooks, code and data of the book **AI in Production**. An application with a language model works in the notebook. Then the customers arrive: many at once, in a hurry and at any time of day. The book teaches you to take it to production and answers with measurements the questions that come up then: how long it takes, how much it costs, how many customers it can handle and how you know that it has started giving bad answers.

The example is always the same: the assistant of North Cycles, a fictional bicycle store. On the same day of 450 messages, the server of the first chapter answers 62 on time; the one of the last chapter, 448. The main model is the same.

It belongs to the **AI in Practice** series: hands-on books on artificial intelligence, with original experiments, a notebook and a video in every chapter.

> *¿Prefieres español?* La edición española, **IA en producción**, está en la [raíz del repositorio](../).

---

## Chapters

Each chapter has its notebook on Google Colab and its video, with Robotín and the author. All the videos are in the [YouTube playlist](https://www.youtube.com/playlist?list=PLIqCEqAE2rtc).

| Ch. | Title | Notebook | Video |
|-----|-------|----------|-------|
| 1 | From notebook to service | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HernanDiaz/llm-in-production/blob/main/en/notebooks/1_From_notebook_to_service.ipynb) | [![Watch on YouTube](https://img.shields.io/badge/YouTube-Watch-red?logo=youtube)](https://www.youtube.com/watch?v=B28YT_J6fz8&list=PLIqCEqAE2rtc) |
| 2 | The economics of inference | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HernanDiaz/llm-in-production/blob/main/en/notebooks/2_The_economics_of_inference.ipynb) | [![Watch on YouTube](https://img.shields.io/badge/YouTube-Watch-red?logo=youtube)](https://www.youtube.com/watch?v=Vss293V-7zE&list=PLIqCEqAE2rtc) |
| 3 | Inside an inference server | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HernanDiaz/llm-in-production/blob/main/en/notebooks/3_Inside_an_inference_server.ipynb) | [![Watch on YouTube](https://img.shields.io/badge/YouTube-Watch-red?logo=youtube)](https://www.youtube.com/watch?v=8Pwobd642r0&list=PLIqCEqAE2rtc) |
| 4 | Quantization | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HernanDiaz/llm-in-production/blob/main/en/notebooks/4_Quantization.ipynb) | [![Watch on YouTube](https://img.shields.io/badge/YouTube-Watch-red?logo=youtube)](https://www.youtube.com/watch?v=41s0KZEpFX8&list=PLIqCEqAE2rtc) |
| 5 | Caches | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HernanDiaz/llm-in-production/blob/main/en/notebooks/5_Caches.ipynb) | [![Watch on YouTube](https://img.shields.io/badge/YouTube-Watch-red?logo=youtube)](https://www.youtube.com/watch?v=S1VdvqXINhU&list=PLIqCEqAE2rtc) |
| 6 | Routing between models | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HernanDiaz/llm-in-production/blob/main/en/notebooks/6_Routing_between_models.ipynb) | [![Watch on YouTube](https://img.shields.io/badge/YouTube-Watch-red?logo=youtube)](https://www.youtube.com/watch?v=t0PFhddVczw&list=PLIqCEqAE2rtc) |
| 7 | Traffic peaks: queues, limits and degradation | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HernanDiaz/llm-in-production/blob/main/en/notebooks/7_Traffic_peaks.ipynb) | [![Watch on YouTube](https://img.shields.io/badge/YouTube-Watch-red?logo=youtube)](https://www.youtube.com/watch?v=xNdCjIBU42s&list=PLIqCEqAE2rtc) |
| 8 | Observability: traces, metrics and alerts | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HernanDiaz/llm-in-production/blob/main/en/notebooks/8_Observability.ipynb) | [![Watch on YouTube](https://img.shields.io/badge/YouTube-Watch-red?logo=youtube)](https://www.youtube.com/watch?v=ksv25oh5t2I&list=PLIqCEqAE2rtc) |
| 9 | Quality in production: drift and regressions | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HernanDiaz/llm-in-production/blob/main/en/notebooks/9_Quality_in_production.ipynb) | [![Watch on YouTube](https://img.shields.io/badge/YouTube-Watch-red?logo=youtube)](https://www.youtube.com/watch?v=I141eWT1iBs&list=PLIqCEqAE2rtc) |
| 10 | Deploying without fear: canaries and A/B tests | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HernanDiaz/llm-in-production/blob/main/en/notebooks/10_Deploying_without_fear.ipynb) | [![Watch on YouTube](https://img.shields.io/badge/YouTube-Watch-red?logo=youtube)](https://www.youtube.com/watch?v=-8KC4nMpXIg&list=PLIqCEqAE2rtc) |
| 11 | Reliability, chaos and compliance | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HernanDiaz/llm-in-production/blob/main/en/notebooks/11_Reliability_chaos_and_compliance.ipynb) | [![Watch on YouTube](https://img.shields.io/badge/YouTube-Watch-red?logo=youtube)](https://www.youtube.com/watch?v=MMfT2zRWSks&list=PLIqCEqAE2rtc) |
| 12 | Project: the assistant in production with its dashboard | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HernanDiaz/llm-in-production/blob/main/en/notebooks/12_The_assistant_in_production.ipynb) | [![Watch on YouTube](https://img.shields.io/badge/YouTube-Watch-red?logo=youtube)](https://www.youtube.com/watch?v=9pHoeRYQeKc&list=PLIqCEqAE2rtc) |

---

## How to use the notebooks

- Click **Open in Colab** and run the cells in order. The first code cell installs the libraries.
- Turn on the free GPU: *Runtime → Change runtime type → T4 GPU*. The model takes about 8 GB, and the first time it takes a few minutes to download.
- The notebooks download the `en/data/` and `en/shared/` folders of this repository by themselves the first time. There is nothing else to open or run.
- The full experiments take longer than the notebooks, which bring short versions. The full results the book cites are saved in `data/results/chapter_N/`. Times change from one GPU to another; what should hold are the comparisons.
- Chapters 1, 6 and 12 can also use a larger model on [Groq](https://console.groq.com/), which has a free tier. It is optional: without a key, the notebooks go on. If you have one, save it in Colab's *Secrets* with the name `API_KEY`, never written in a cell.

---

## Folder structure

```
en/
├── notebooks/         ← One notebook per chapter
├── shared/            ← The common pieces: engine, server, client, assistant, caches, traces…
├── data/              ← The store, Saturday's messages, the prices and the saved results
├── notebook/N/        ← The book's links to each notebook on Colab
└── video/N/           ← The book's links to each video
```

North Cycles, its customers and all its data are fictional, including the emails, phone numbers and SSNs that appear in some messages.

---

<!-- serie:inicio -->
## The series

This book belongs to the **AI in Practice** series and opens its **Production** track. It can be read on its own. The others, from the **LLM Applications** track, teach how to build what is put into production here.

| No. | Book | Code | Amazon |
|---|---|---|---|
| 5 | Building Applications with Language Models | [llm-engineering](https://github.com/HernanDiaz/llm-engineering/tree/main/en) | [Paperback](https://www.amazon.com/dp/B0HMX9N1KQ) · [Kindle](https://www.amazon.com/dp/B0HMX44VJ4) |
| 6 | Tools, MCP and Skills | [ai-tools-mcp-skills](https://github.com/HernanDiaz/ai-tools-mcp-skills/tree/main/en) | [Paperback](https://www.amazon.com/dp/B0HPDSVBL3) · [Kindle](https://www.amazon.com/dp/B0GX32NW6F) |
| 7 | Agents I: Foundations | [ai-agents-foundations](https://github.com/HernanDiaz/ai-agents-foundations/tree/main/en) | [Paperback](https://www.amazon.com/dp/B0HNHQY37X) · [Kindle](https://www.amazon.com/dp/B0HNHGF8PV) |
| 8 | Agents II: Working with Agents on Real Projects | [ai-agents-real-projects](https://github.com/HernanDiaz/ai-agents-real-projects/tree/main/en) | [Paperback](https://www.amazon.com/dp/B0HR182MD5) · [Kindle](https://www.amazon.com/dp/B0HR1BF9CG) |
| 9 | Multi-Agent Systems | [multi-agent-systems](https://github.com/HernanDiaz/multi-agent-systems/tree/main/en) | [Paperback](https://www.amazon.com/dp/B0HVR6QFXN) · [Kindle](https://www.amazon.com/dp/B0HVQZ46SJ) |
| 15 | **AI in Production** (this book) | [llm-in-production](https://github.com/HernanDiaz/llm-in-production/tree/main/en) | [Paperback](https://www.amazon.com/dp/B0HXVKTZNQ) · [Kindle](https://www.amazon.com/dp/B0HXTFFST6) |

Did the book help you? An honest review on Amazon, even a two-line one, goes a long way in helping other readers find it: [write a review](https://www.amazon.com/review/create-review/?asin=B0HXTFFST6).

---

<!-- serie:fin -->

## License

This material is distributed under the [Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)](https://creativecommons.org/licenses/by-nc/4.0/) license: it can be used and adapted for teaching and study, crediting the author, but not for commercial purposes. The model used by the notebooks, Qwen3-4B-Instruct-2507, is distributed under the Apache 2.0 license.
