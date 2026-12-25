<div align="center">
  <h1>AI in Production</h1>
  <h3><em>Serving, measuring and monitoring language model applications in Python</em></h3>
  <p>by <strong>Hernán Díaz Rodríguez, PhD</strong> · Professor at the University of Oviedo</p>
  <p>
    <a href="https://creativecommons.org/licenses/by-nc/4.0/"><img src="https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey.svg" alt="License: CC BY-NC 4.0"></a>
    <img src="https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white" alt="Python">
    <img src="https://img.shields.io/badge/Colab-free%20T4%20GPU-orange?logo=googlecolab" alt="Colab">
  </p>
</div>

Notebooks, code and data of the book **AI in Production**. An application with a language model works in the notebook. Then the customers arrive: many at once, in a hurry and at any time of day. The book teaches you to take it to production and answers with measurements the questions that come up then: how long it takes, how much it costs, how many customers it can handle and how you know that it has started giving bad answers.

The example is always the same: the assistant of North Cycles, a fictional bicycle store. On the same day of 450 messages, the server of the first chapter answers 62 on time; the one of the last chapter, 448. The main model is the same.

It belongs to the **AI in Practice** series: hands-on books on artificial intelligence, with original experiments, a notebook and a video in every chapter.

> *¿Prefieres español?* La edición española, **IA en producción**, está en la [raíz del repositorio](../).

---

## Chapters

Each chapter has its notebook on Google Colab and its video, with Robotín and the author.

| Ch. | Title | Notebook | Video |
|-----|-------|----------|-------|
| 1 | From notebook to service | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HernanDiaz/llm-in-production/blob/main/en/notebooks/1_From_notebook_to_service.ipynb) | coming soon |
| 2 | The economics of inference | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HernanDiaz/llm-in-production/blob/main/en/notebooks/2_The_economics_of_inference.ipynb) | coming soon |
| 3 | Inside an inference server | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HernanDiaz/llm-in-production/blob/main/en/notebooks/3_Inside_an_inference_server.ipynb) | coming soon |
| 4 | Quantization | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HernanDiaz/llm-in-production/blob/main/en/notebooks/4_Quantization.ipynb) | coming soon |
| 5 | Caches | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HernanDiaz/llm-in-production/blob/main/en/notebooks/5_Caches.ipynb) | coming soon |
| 6 | Routing between models | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HernanDiaz/llm-in-production/blob/main/en/notebooks/6_Routing_between_models.ipynb) | coming soon |
| 7 | Traffic peaks: queues, limits and degradation | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HernanDiaz/llm-in-production/blob/main/en/notebooks/7_Traffic_peaks.ipynb) | coming soon |
| 8 | Observability: traces, metrics and alerts | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HernanDiaz/llm-in-production/blob/main/en/notebooks/8_Observability.ipynb) | coming soon |
| 9 | Quality in production: drift and regressions | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HernanDiaz/llm-in-production/blob/main/en/notebooks/9_Quality_in_production.ipynb) | coming soon |
| 10 | Deploying without fear: canaries and A/B tests | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HernanDiaz/llm-in-production/blob/main/en/notebooks/10_Deploying_without_fear.ipynb) | coming soon |
| 11 | Reliability, chaos and compliance | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HernanDiaz/llm-in-production/blob/main/en/notebooks/11_Reliability_chaos_and_compliance.ipynb) | coming soon |
| 12 | Project: the assistant in production with its dashboard | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HernanDiaz/llm-in-production/blob/main/en/notebooks/12_The_assistant_in_production.ipynb) | coming soon |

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

## License

This material is distributed under the [Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)](https://creativecommons.org/licenses/by-nc/4.0/) license: it can be used and adapted for teaching and study, crediting the author, but not for commercial purposes. The model used by the notebooks, Qwen3-4B-Instruct-2507, is distributed under the Apache 2.0 license.
