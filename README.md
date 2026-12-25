<!-- Encabezado en HTML: GitHub Pages no interpreta Markdown dentro de un <div>, y así se ve igual en los dos sitios. -->
<div align="center">
  <h1>IA en producción</h1>
  <h3><em>Servir, medir y vigilar aplicaciones con modelos de lenguaje en Python</em></h3>
  <p>por <strong>Hernán Díaz Rodríguez, PhD</strong> · Profesor en la Universidad de Oviedo</p>
  <p>
    <a href="https://creativecommons.org/licenses/by-nc/4.0/deed.es"><img src="https://img.shields.io/badge/Licencia-CC%20BY--NC%204.0-lightgrey.svg" alt="Licencia: CC BY-NC 4.0"></a>
    <img src="https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white" alt="Python">
    <img src="https://img.shields.io/badge/Colab-GPU%20T4%20gratuita-orange?logo=googlecolab" alt="Colab">
  </p>
  <p>
    <a href="https://www.amazon.es/dp/B0HXQ4W7Q4"><img src="https://img.shields.io/badge/Amazon-Tapa%20blanda-FF9900?logo=amazon&logoColor=white" alt="Tapa blanda en Amazon"></a>
    <a href="https://www.amazon.es/dp/B0HXN3JYLL"><img src="https://img.shields.io/badge/Amazon-Kindle-FF9900?logo=amazon&logoColor=white" alt="Kindle en Amazon"></a>
  </p>
</div>

Cuadernos, código y datos del libro **IA en producción**. Una aplicación con un modelo de lenguaje funciona en el cuaderno. Después llegan los clientes: muchos a la vez, con prisa y a cualquier hora. El libro enseña a llevarla a producción y responde con medidas a las preguntas que aparecen entonces: cuánto tarda, cuánto cuesta, cuántos clientes aguanta y cómo se sabe que ha empezado a contestar mal.

El ejemplo es siempre el mismo: el asistente de Ciclos Norte, una tienda de bicicletas inventada. En el mismo día de 450 mensajes, el servidor del primer capítulo contesta a tiempo 45; el del último, 448. El modelo principal es el mismo.

> *Prefer English?* The English edition, **AI in Production**, is in the [`en/` folder](./en/).

---

## Capítulos

Cada capítulo tiene su cuaderno en Google Colab y su vídeo, con Robotín y el autor. Todos los vídeos están en la [lista de reproducción de YouTube](https://www.youtube.com/playlist?list=PLKspL-ltSf4M).

| Cap. | Título | Cuaderno | Vídeo |
|------|--------|----------|-------|
| 1 | Del cuaderno al servicio | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HernanDiaz/llm-in-production/blob/main/cuadernos/1_Del_cuaderno_al_servicio.ipynb) | [![Ver en YouTube](https://img.shields.io/badge/YouTube-Ver%20v%C3%ADdeo-red?logo=youtube)](https://www.youtube.com/watch?v=HgtnS5SjtZA&list=PLKspL-ltSf4M) |
| 2 | Economía de la inferencia | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HernanDiaz/llm-in-production/blob/main/cuadernos/2_Economia_de_la_inferencia.ipynb) | [![Ver en YouTube](https://img.shields.io/badge/YouTube-Ver%20v%C3%ADdeo-red?logo=youtube)](https://www.youtube.com/watch?v=NtIcw-y-_60&list=PLKspL-ltSf4M) |
| 3 | Un servidor de inferencia por dentro | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HernanDiaz/llm-in-production/blob/main/cuadernos/3_Un_servidor_de_inferencia_por_dentro.ipynb) | [![Ver en YouTube](https://img.shields.io/badge/YouTube-Ver%20v%C3%ADdeo-red?logo=youtube)](https://www.youtube.com/watch?v=KQN-F8S-Duk&list=PLKspL-ltSf4M) |
| 4 | Cuantización | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HernanDiaz/llm-in-production/blob/main/cuadernos/4_Cuantizacion.ipynb) | [![Ver en YouTube](https://img.shields.io/badge/YouTube-Ver%20v%C3%ADdeo-red?logo=youtube)](https://www.youtube.com/watch?v=GOV_wdj1d-I&list=PLKspL-ltSf4M) |
| 5 | Cachés | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HernanDiaz/llm-in-production/blob/main/cuadernos/5_Caches.ipynb) | [![Ver en YouTube](https://img.shields.io/badge/YouTube-Ver%20v%C3%ADdeo-red?logo=youtube)](https://www.youtube.com/watch?v=iwzP9i4CtuM&list=PLKspL-ltSf4M) |
| 6 | Enrutar entre modelos | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HernanDiaz/llm-in-production/blob/main/cuadernos/6_Enrutar_entre_modelos.ipynb) | [![Ver en YouTube](https://img.shields.io/badge/YouTube-Ver%20v%C3%ADdeo-red?logo=youtube)](https://www.youtube.com/watch?v=C25wJhOspMs&list=PLKspL-ltSf4M) |
| 7 | Picos de tráfico: colas, límites y degradación | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HernanDiaz/llm-in-production/blob/main/cuadernos/7_Picos_de_trafico.ipynb) | [![Ver en YouTube](https://img.shields.io/badge/YouTube-Ver%20v%C3%ADdeo-red?logo=youtube)](https://www.youtube.com/watch?v=3YH57A09uoQ&list=PLKspL-ltSf4M) |
| 8 | Observabilidad: trazas, métricas y alertas | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HernanDiaz/llm-in-production/blob/main/cuadernos/8_Observabilidad.ipynb) | [![Ver en YouTube](https://img.shields.io/badge/YouTube-Ver%20v%C3%ADdeo-red?logo=youtube)](https://www.youtube.com/watch?v=cIbhbJQxZjs&list=PLKspL-ltSf4M) |
| 9 | Calidad en producción: deriva y regresiones | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HernanDiaz/llm-in-production/blob/main/cuadernos/9_Calidad_en_produccion.ipynb) | [![Ver en YouTube](https://img.shields.io/badge/YouTube-Ver%20v%C3%ADdeo-red?logo=youtube)](https://www.youtube.com/watch?v=z_FCiMBXeHA&list=PLKspL-ltSf4M) |
| 10 | Desplegar sin miedo: canarios y pruebas A/B | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HernanDiaz/llm-in-production/blob/main/cuadernos/10_Desplegar_sin_miedo.ipynb) | [![Ver en YouTube](https://img.shields.io/badge/YouTube-Ver%20v%C3%ADdeo-red?logo=youtube)](https://www.youtube.com/watch?v=TvxpK3TkLkI&list=PLKspL-ltSf4M) |
| 11 | Fiabilidad, caos y cumplimiento | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HernanDiaz/llm-in-production/blob/main/cuadernos/11_Fiabilidad_caos_y_cumplimiento.ipynb) | [![Ver en YouTube](https://img.shields.io/badge/YouTube-Ver%20v%C3%ADdeo-red?logo=youtube)](https://www.youtube.com/watch?v=6NXl40xH_Pg&list=PLKspL-ltSf4M) |
| 12 | Proyecto: el asistente en producción con su panel | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HernanDiaz/llm-in-production/blob/main/cuadernos/12_El_asistente_en_produccion.ipynb) | [![Ver en YouTube](https://img.shields.io/badge/YouTube-Ver%20v%C3%ADdeo-red?logo=youtube)](https://www.youtube.com/watch?v=GBwYHHaiadk&list=PLKspL-ltSf4M) |

---

## Cómo usar los cuadernos

- Pulsa **Abrir en Colab** y ejecuta las celdas en orden. La primera celda de código instala las bibliotecas.
- Activa la GPU gratuita: *Entorno de ejecución → Cambiar tipo de entorno de ejecución → GPU T4*. El modelo ocupa unos 8 GB y la primera vez tarda unos minutos en descargarse.
- Los cuadernos descargan solos, la primera vez, las carpetas `datos/` y `comun_libro/` de este repositorio. No hay que abrir ni ejecutar nada más.
- Los experimentos completos llevan más tiempo que los cuadernos, que traen versiones cortas. Los resultados completos que cita el libro están guardados en `datos/resultados/capitulo_N/`. Los tiempos cambian de una GPU a otra; lo que debería mantenerse son las comparaciones.
- Los capítulos 1, 6 y 12 pueden usar además un modelo más grande en [Groq](https://console.groq.com/), que tiene una capa gratuita. Es opcional: sin clave, los cuadernos siguen adelante. Si tienes una, guárdala en los *Secretos* de Colab con el nombre `CLAVE_API`, nunca escrita en una celda.

---

## Estructura del repositorio

```
llm-in-production/
├── cuadernos/         ← Un cuaderno por capítulo
├── comun_libro/       ← Las piezas comunes: motor, servidor, cliente, asistente, cachés, trazas…
├── datos/
│   ├── tienda/            ← Catálogo, existencias, pedidos, condiciones y preguntas de prueba
│   ├── trafico/           ← Los 240 mensajes de un sábado
│   ├── precios.json       ← Los precios que usan las cuentas del coste, con su fecha
│   └── resultados/        ← Los resultados de los experimentos del libro
├── cuaderno/N/        ← Los enlaces del libro a cada cuaderno en Colab
└── video/N/           ← Los enlaces del libro a cada vídeo
```

Ciclos Norte, sus clientes y todos sus datos son inventados, también los correos, teléfonos y DNI que aparecen en algunos mensajes.

---

<!-- serie:inicio -->
## La serie

Este libro forma parte de la colección **IA en práctica** y abre su itinerario **Producción**. Se puede leer por separado. Los demás, del itinerario **Aplicaciones con LLM**, enseñan a construir lo que aquí se pone en producción.

| N.º | Libro | Código | Amazon |
|---|---|---|---|
| 5 | Ingeniería de aplicaciones con modelos de lenguaje | [llm-engineering](https://github.com/HernanDiaz/llm-engineering) | [Tapa blanda](https://www.amazon.es/dp/B0HMXCBCTN) · [Kindle](https://www.amazon.es/dp/B0HMXG3NXM) |
| 6 | Herramientas, MCP y skills | [ai-tools-mcp-skills](https://github.com/HernanDiaz/ai-tools-mcp-skills) | [Tapa blanda](https://www.amazon.es/dp/B0HPDMVMHN) · [Kindle](https://www.amazon.es/dp/B0HPB8LGLC) |
| 7 | Agentes I: fundamentos | [ai-agents-foundations](https://github.com/HernanDiaz/ai-agents-foundations) | [Tapa blanda](https://www.amazon.es/dp/B0HNJPT51T) · [Kindle](https://www.amazon.es/dp/B0HNHBBPXW) |
| 8 | Agentes II: trabajar con agentes en proyectos reales | [ai-agents-real-projects](https://github.com/HernanDiaz/ai-agents-real-projects) | [Tapa blanda](https://www.amazon.es/dp/B0HR1DYMHW) · [Kindle](https://www.amazon.es/dp/B0HQZQT9XL) |
| 9 | Sistemas multiagente | [multi-agent-systems](https://github.com/HernanDiaz/multi-agent-systems) | [Tapa blanda](https://www.amazon.es/dp/B0HVR3KJ9Q) · [Kindle](https://www.amazon.es/dp/B0HVR7HGFK) |
| 15 | **IA en producción** (este libro) | [llm-in-production](https://github.com/HernanDiaz/llm-in-production) | [Tapa blanda](https://www.amazon.es/dp/B0HXQ4W7Q4) · [Kindle](https://www.amazon.es/dp/B0HXN3JYLL) |

¿Te ha servido el libro? Una reseña sincera en Amazon, aunque sea de dos líneas, ayuda mucho a que lo encuentren otros lectores: [escribir una reseña](https://www.amazon.es/review/create-review/?asin=B0HXN3JYLL).

---

<!-- serie:fin -->

## El autor

**Hernán Díaz Rodríguez** es profesor del Departamento de Ciencias de la Computación e Inteligencia Artificial de la **Universidad de Oviedo**, donde se doctoró en Informática. Trabajó cinco años como ingeniero de software en el **CERN**.

[LinkedIn](https://www.linkedin.com/in/hernandiazrodriguez) · [Correo](mailto:hernan.diaz.rodriguez@gmail.com) · [Página de autor en Amazon](https://www.amazon.es/Hernan-Diaz-Rodriguez/e/B0GD8JQ9JB)

---

## Licencia

Este material se distribuye bajo la licencia [Creative Commons Reconocimiento-NoComercial 4.0 Internacional (CC BY-NC 4.0)](https://creativecommons.org/licenses/by-nc/4.0/deed.es): se puede usar y adaptar para docencia y estudio citando al autor, pero no con fines comerciales.

El modelo que usan los cuadernos, Qwen3-4B-Instruct-2507, se distribuye con licencia Apache 2.0.

## Cómo citar

```bibtex
@book{diazrodriguez2027produccion,
  author    = {Hern{\'a}n D{\'\i}az Rodr{\'\i}guez},
  title     = {IA en producci{\'o}n. Servir, medir y vigilar aplicaciones con modelos de lenguaje en Python},
  year      = {2027},
  publisher = {Publicaci{\'o}n independiente},
  url       = {https://github.com/HernanDiaz/llm-in-production}
}
```
